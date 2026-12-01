"""Viewer v1 session stream, viewport scheduling, and control panel."""

import asyncio
import json
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from decimal import InvalidOperation
from ipaddress import ip_address
from itertools import islice
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4

import numpy as np
from aiohttp import web

from .cache import Json, digest, json_text
from .domains import AXIS_MAX, Lattice, Position, Value
from .engine import Engine, Workflow
from .pca import PCAFrame
from .surrogate import Observation, Surrogate
from .trajectories import SeedBinding, TrajectoryStore, Waypoint, replay_positions

LOG = logging.getLogger(__name__)
CAPABILITIES = (
    "session_viewport",
    "rootless",
    "point_keys",
    "delta_stream",
    "activity_events",
    "gpu_yield_ack",
    "trajectories",
)
VIEW_OPTIONS = ("Explore", "Trajectory View", "Unrolled Validation Grid")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SESSION_IDLE_SECONDS = 1800
SESSION_LIMIT = 64


def cube(values) -> Position:
    x, y, z = values
    result = float(x), float(y), float(z)
    if not all(math.isfinite(v) and abs(v) <= 3.4e38 for v in result):
        raise ValueError("Expected a finite cube position")
    return result


def load_frame(data: Json) -> PCAFrame:
    payload = dict(data)
    for key in ("mean", "components", "singular_values", "explained_variance_ratio"):
        payload[key] = np.asarray(payload[key], dtype=np.float64)
    return PCAFrame(**payload)


class Session:
    def __init__(
        self,
        session_id: str,
        engine: Engine,
        active: Json,
        schemas: Json,
        config: Json,
        store: TrajectoryStore | None,
        *,
        saved: Json | None = None,
    ):
        self.id = session_id
        self.engine = engine
        self.active = active
        self.config = config
        self.workflow = Workflow(active, schemas, config)
        self.store = store
        self.stream: asyncio.Queue[Json | None] | None = None
        self.epoch = 0
        self.revision = 0
        self.frame_id = 0
        self.legacy_frame_revision = 0
        self.legacy_frame_id = 0
        self.last_access = monotonic()
        self.sequence = 0
        self.ack_seq = 0
        self.yielded = False
        self.busy_local_gpu = False
        self.evict_to_mib: int | None = None
        self.budget: int | None = None
        self.ack = asyncio.Event()
        self.points: dict[str, Json] = {}
        self.values: dict[str, tuple[Value, ...]] = {}
        self.identities: dict[str, int] = {}
        self.step = 0
        self.task: asyncio.Task[None] | None = None
        self.view = VIEW_OPTIONS[0]
        self.panel_revision = 1
        self.show_paths = True
        self.error: str | None = None
        self.score_label = engine.calibration
        self.inactive_seeds: SeedBinding = {}
        self.sample_seeds: dict[str, SeedBinding] = {}
        self.branch_start = 0
        self.capabilities: set[str] = set()
        self.lattice_prefix = "lattice:"
        self.lattice = None
        self.surrogate = None
        count = len(self.workflow.domains)
        if 1 <= count <= 3:
            self.lattice = Lattice(
                self.workflow.domains,
                self.workflow.origin,
                config.get("frontier_radius", 2),
            )
        elif count > 3:
            self.surrogate = Surrogate(
                self.workflow.domains,
                self.workflow.origin,
                config.get("sobol_seed", 42),
                config.get("bootstrap", 16),
            )
        if store is not None:
            if saved is None and store.metadata.exists():
                saved = store.load_session()
            store.save_schemas(schemas)
        if saved is not None:
            self.restore(saved)
        else:
            self.frontier((0, 0, 0))
            self.save()

    @property
    def replay_file(self) -> Path | None:
        if self.store is None:
            return None
        report = self.store.directory / "replay.json"
        return report if report.is_file() else None

    def save(self) -> None:
        if self.store is None:
            return
        payload: Json = {
            "session_id": self.id,
            "view": self.view,
            "show_paths": self.show_paths,
            "seed_binding": self.inactive_seeds,
            "sample_seeds": self.sample_seeds,
            "branch_start": self.branch_start,
            "workflow": self.active,
            "config": self.config,
            "stream_epoch": self.epoch,
            "coord_revision": self.revision,
            "lattice_prefix": self.lattice_prefix,
            "frame_id": self.frame_id,
            "legacy_frame_revision": self.legacy_frame_revision,
            "legacy_frame_id": self.legacy_frame_id,
            "step": self.step,
            "points": self.points,
            "values": self.values,
            "identities": self.identities,
        }
        if self.surrogate:
            frame = self.surrogate.frame
            payload["surrogate"] = {
                "batch": self.surrogate.batch,
                "layout_space_id": self.surrogate.layout_space_id,
                "observed": [asdict(o) for o in self.surrogate.observed],
                "history": [asdict(o) for o in self.surrogate.history],
                "prior": [asdict(o) for o in self.surrogate.prior],
                "coord_revision": self.surrogate.coord_revision,
                "warning": self.surrogate.warning,
                "origin": self.surrogate.origin,
                "frame": None
                if frame is None
                else {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in asdict(frame).items()
                },
            }
        self.store.save_session(payload)

    def restore(self, payload: Json) -> None:
        self.epoch, self.revision, self.step = (
            payload["stream_epoch"],
            payload["coord_revision"],
            payload["step"],
        )
        self.frame_id = payload.get(
            "frame_id", payload.get("surrogate", {}).get("coord_revision", 0)
        )
        self.legacy_frame_revision = payload.get("legacy_frame_revision", self.revision)
        self.legacy_frame_id = payload.get("legacy_frame_id", self.frame_id)
        self.view, self.show_paths = (
            payload.get("view", VIEW_OPTIONS[0]),
            payload.get("show_paths", True),
        )
        self.inactive_seeds = payload.get("seed_binding", {})
        self.sample_seeds = payload.get("sample_seeds", {})
        self.branch_start = payload.get("branch_start", 0)
        self.points = payload["points"]
        self.identities = payload["identities"]
        self.values = {key: tuple(values) for key, values in payload["values"].items()}
        self.lattice_prefix = payload.get("lattice_prefix", "lattice:")
        if (
            "lattice_prefix" not in payload
            and self.lattice
            and not self.lattice.matches_legacy_frame()
        ):
            self.migrate_lattice()
        for point in self.points.values():
            if point["status"] in {"queued", "generating"}:
                point["status"] = "unexplored"
        if self.surrogate and (data := payload.get("surrogate")):
            frame = data["frame"]
            self.surrogate.frame = None if frame is None else load_frame(frame)
            self.surrogate.coord_revision = data["coord_revision"]
            self.surrogate.warning = data.get("warning")
            self.surrogate.layout_space_id = data["layout_space_id"]
            self.surrogate.batch = data["batch"]
            self.surrogate.origin = tuple(data["origin"])
            self.surrogate.observed = [
                Observation(o["key"], tuple(o["theta"]), o["vector"])
                for o in data["observed"]
            ]
            self.surrogate.history = [
                Observation(o["key"], tuple(o["theta"]), o["vector"])
                for o in data.get("history", ())
            ]
            self.surrogate.prior = [
                Observation(o["key"], tuple(o["theta"]), o["vector"])
                for o in data.get("prior", ())
            ]
            self.surrogate._project()

    def migrate_lattice(self) -> None:
        assert self.lattice is not None
        self.lattice_prefix = "lattice:v2:"
        self.frame_id += 1
        self.revision += 1
        # Keep ready samples and waypoint keys at their corresponding new coordinates.
        self.points = {
            key: point
            | {
                "position": self.lattice.remap_position(
                    self.values[key], cube(point["position"])
                )
            }
            for key, point in self.points.items()
            if point["status"] == "ready"
        }
        self.values = {key: self.values[key] for key in self.points}
        self.frontier((0, 0, 0))

    def point(
        self, key: str, position: Position, status: str, *, path: str = "", **metadata
    ) -> Json:
        if key not in self.identities:
            self.identities[key] = len(self.identities) + 1
        return {
            "image_id": self.identities[key],
            "point_key": key,
            "position": position,
            "status": status,
            "path": path,
            "media_type": "image",
            "width": None,
            "height": None,
            "duration_seconds": None,
            "coordinate_labels": [None, None, None],
            "mutable_position": True,
            **metadata,
        }

    def frontier(self, position: Position) -> None:
        if self.lattice:
            indices = list(
                islice(
                    self.lattice.frontier(position),
                    self.config.get("frontier_limit", 512),
                )
            )
            rows = [
                (
                    f"{self.lattice_prefix}{','.join(map(str, idx))}",
                    self.lattice.values(idx),
                    cube((*idx, *((0,) * (3 - len(idx))))),
                )
                for idx in indices
            ]
        elif self.surrogate and not self.values:
            rows = [
                (f"sample:{i}", theta, Surrogate.grid(i))
                for i, theta in enumerate(self.surrogate.bootstrap())
            ]
        elif not self.surrogate and not self.values:
            rows = [("origin", self.workflow.origin, (0.0, 0.0, 0.0))]
        else:
            rows = []
        wanted = {key for key, _, _ in rows}
        removals = [
            key
            for key, p in self.points.items()
            if self.lattice and p["status"] == "unexplored" and key not in wanted
        ]
        for key in removals:
            self.points.pop(key)
            self.values.pop(key)
        changed = []
        for key, theta, pos in rows:
            if key not in self.points:
                self.values[key] = theta
                labels = [str(v) for v in theta[:3]] if self.lattice else [None] * 3
                self.points[key] = self.point(
                    key,
                    pos,
                    "unexplored",
                    coordinate_labels=labels + [None] * (3 - len(labels)),
                )
                changed.append(self.points[key])
        if changed or removals:
            self.delta(changed, removals)

    def fence(self) -> Json:
        return {
            "session_id": self.id,
            "stream_epoch": self.epoch,
            "coord_revision": self.revision,
        }

    def panel(self, error: str | None = None) -> Json:
        float_axes = [
            p.key for p in self.workflow.parameters if p.domain.kind == "FLOAT"
        ]
        refine = (
            [
                {
                    "kind": "select",
                    "id": "refine_axis",
                    "label": "Refine parameter",
                    "value": float_axes[0],
                    "options": [{"value": axis, "label": axis} for axis in float_axes],
                    "submits": False,
                },
                {
                    "kind": "text",
                    "id": "refine_offset",
                    "label": "Offset in tenths of a step",
                    "value": "1",
                    "submits": False,
                },
                {
                    "kind": "button",
                    "id": "refine",
                    "label": "Refine nearest lattice sample",
                },
            ]
            if self.lattice and float_axes
            else []
        )
        return {
            "revision": self.panel_revision,
            "title": "Workflow Explorer",
            "summary": self.surrogate.warning
            if self.surrogate and self.surrogate.warning
            else f"{len(self.points)} samples",
            "stats": [],
            "error": error or self.error,
            "widgets": [
                {
                    "kind": "select",
                    "id": "view",
                    "label": "View",
                    "value": self.view,
                    "options": [
                        {"value": choice, "label": choice} for choice in VIEW_OPTIONS
                    ],
                },
                {
                    "kind": "toggle",
                    "id": "show_paths",
                    "label": "Show paths",
                    "value": self.show_paths,
                },
                {"kind": "button", "id": "record_waypoint", "label": "Record waypoint"},
                *refine,
                {
                    "kind": "button",
                    "id": "refit",
                    "label": "Refit PCA",
                    "disabled": self.surrogate is None,
                },
                {
                    "kind": "text",
                    "id": "seed_binding",
                    "label": "Branch seed binding",
                    "value": "",
                    "submits": False,
                },
                {
                    "kind": "toggle",
                    "id": "warm_start",
                    "label": "Warm start",
                    "value": False,
                    "submits": False,
                },
                {
                    "kind": "button",
                    "id": "branch",
                    "label": "Branch seeds",
                    "disabled": self.surrogate is None,
                },
            ],
        }

    def waypoints(self) -> list[Waypoint]:
        if self.store is None:
            return []
        positions = {
            key: cube(point["position"])
            for key, point in self.points.items()
            if point["status"] == "ready"
        }
        return self.store.projected(positions, self.revision)

    def paths(self, capabilities: set[str] | None = None) -> list[Json]:
        if (
            not self.show_paths
            or self.view == VIEW_OPTIONS[2]
            or "trajectories"
            not in (self.capabilities if capabilities is None else capabilities)
        ):
            return []
        waypoints = self.waypoints()
        # Camera poses stay tagged with their original coordinate frame.
        points = [
            wp.position
            for wp in waypoints
            if wp.sample_key is not None
            or wp.frame_id == self.frame_id
            or (
                wp.frame_id is None
                and self.frame_id == self.legacy_frame_id
                and (
                    self.surrogate is None
                    or wp.coord_revision == self.legacy_frame_revision
                )
            )
        ]
        return (
            [
                {
                    "id": "trajectory",
                    "label": "Trajectory",
                    "points": points,
                    "active": True,
                }
            ]
            if points
            else []
        )

    def snapshot(
        self,
        *,
        error: str | None = None,
        complete: bool = False,
        offset: int = 0,
        limit: int = 0,
        capabilities: set[str] | None = None,
    ) -> Json:
        capabilities = self.capabilities if capabilities is None else capabilities
        axes: list[str | None] = ["X", "Y", "Z"]
        points = list(self.points.values())
        if self.view != VIEW_OPTIONS[0]:
            if (report := self.replay_file) is not None:
                saved = json.loads(report.read_text())
                waypoints = {wp.id: wp for wp in self.waypoints()}
                ordered = [waypoints[key] for key in saved["waypoint_ids"]]
                rows = replay_positions(
                    ordered, saved["eval"], grid=self.view == VIEW_OPTIONS[2]
                )
                points = [
                    self.point(
                        row["point_key"],
                        cube(row["position"]),
                        row.get("status", "ready"),
                        path=row["path"],
                        score=row["score"]
                        if row["score"] is not None and 0 <= row["score"] <= 1
                        else None,
                    )
                    for row in rows
                ]
            if self.view == VIEW_OPTIONS[2]:
                axes = ["Waypoint", "Seed", "Score / PC1"]
        elif self.lattice:
            axes = [p.key for p in self.workflow.parameters] + [None] * (
                3 - len(self.workflow.parameters)
            )
        elif self.surrogate:
            axes = (
                ["PC1", "PC2", "PC3"]
                if self.surrogate.frame
                else ["Sample", None, "Row"]
            )
        if "point_keys" not in capabilities:
            points = [{k: v for k, v in p.items() if k != "point_key"} for p in points]
        if not limit:
            limit = len(points)
        return {
            "kind": "snapshot",
            "complete": complete,
            "roots": [],
            **self.fence(),
            "panel": self.panel(error),
            "trajectories": self.paths(capabilities),
            "projection": {
                "axis_labels": axes,
                "offset": offset,
                "limit": limit,
                "total": len(points),
                "points": points[offset : offset + limit],
                "score_label": self.score_label,
            },
        }

    def emit(self, event: Json) -> None:
        if self.stream is not None:
            if self.stream.full():
                # Resynchronize slow consumers without holding back GPU or disk work.
                while not self.stream.empty():
                    self.stream.get_nowait()
                self.stream.put_nowait(self.snapshot())
                if event["kind"] != "activity":
                    return
            self.stream.put_nowait(event)

    def delta(
        self,
        upserts: list[Json] | None = None,
        removals: list[str] | None = None,
        **updates,
    ) -> None:
        if "score_label" in updates:
            self.score_label = updates["score_label"]
        if self.view != VIEW_OPTIONS[0] and (upserts or removals):
            return
        if {"delta_stream", "point_keys"} <= self.capabilities:
            self.emit(
                {
                    "kind": "delta",
                    **self.fence(),
                    "upserts": upserts or [],
                    "removals": removals or [],
                    **updates,
                }
            )
        else:
            self.emit(self.snapshot())

    def refit(self) -> bool:
        if self.surrogate is None:
            return False
        previous = self.surrogate.frame
        if not self.surrogate.refit():
            self.delta(panel=self.panel())
            return False
        frame = self.surrogate.frame
        assert frame is not None
        if (
            previous is None
            or previous.rank != frame.rank
            or previous.scale != frame.scale
            or not np.array_equal(previous.mean, frame.mean)
            or not np.array_equal(previous.components, frame.components)
        ):
            self.frame_id += 1
        self.revision += 1
        self.reproject()
        self.emit(self.snapshot())
        self.save()
        return True

    def reproject(self) -> None:
        if self.surrogate:
            for key, pos in self.surrogate.projected().items():
                self.points[key] = self.points[key] | {"position": cube(pos)}

    @property
    def attached(self) -> bool:
        return (
            self.stream is not None
            and {"activity_events", "gpu_yield_ack"} <= self.capabilities
        )

    def emit_activity(self) -> int:
        self.sequence += 1
        if "activity_events" in self.capabilities:
            payload = {
                "kind": "activity",
                "session_id": self.id,
                "stream_epoch": self.epoch,
                "seq": self.sequence,
                "busy_local_gpu": self.busy_local_gpu,
                "local_gpu_shared": True,
                "active_jobs": int(self.busy_local_gpu),
                "message": (
                    "Running diffusion on the local GPU"
                    if self.busy_local_gpu
                    else "Local GPU released"
                ),
            }
            if self.evict_to_mib is not None:
                payload["evict_to_mib"] = self.evict_to_mib
            self.emit(payload)
        return self.sequence

    async def yield_gpu(self, evict_to_mib: int | None) -> None:
        self.busy_local_gpu = True
        self.evict_to_mib = evict_to_mib
        epoch = self.epoch
        seq = self.emit_activity()
        async with asyncio.timeout(10):
            while self.attached:
                if self.epoch != epoch:
                    # The replacement stream queued its current Activity with seq 1.
                    epoch, seq = self.epoch, 1
                if (
                    self.ack_seq >= seq
                    and self.yielded
                    and (
                        evict_to_mib is None
                        or self.budget is not None
                        and self.budget <= evict_to_mib * 1024**2
                    )
                ):
                    return
                self.ack.clear()
                await self.ack.wait()

    def release_gpu(self) -> None:
        self.busy_local_gpu = False
        self.evict_to_mib = None
        self.emit_activity()

    def viewport(self, report: Json) -> None:
        position = cube(report["position_cube"])
        forward = cube(report["forward"])
        seq = report.get("yield_ack_seq", 0)
        budget = report.get("effective_budget_bytes")
        if type(seq) is not int or not 0 <= seq <= self.sequence:
            raise ValueError("Invalid GPU yield acknowledgement")
        if budget is not None and (type(budget) is not int or budget < 0):
            raise ValueError("Invalid viewer texture budget")
        if seq >= self.ack_seq:
            self.ack_seq = seq
            self.yielded = report.get("yielded") is True
            self.budget = budget
            self.ack.set()
        self.last_camera = (position, forward, report.get("nearest_point_key"))
        self.last_camera_frame = self.frame_id if self.view != VIEW_OPTIONS[2] else -1
        if (
            report.get("request_around_camera") is True
            and report.get("active") is True
            and self.view == VIEW_OPTIONS[0]
        ):
            self.schedule(position)
        elif (
            self.lattice
            and report.get("active") is True
            and self.view == VIEW_OPTIONS[0]
        ):
            if self.task is None or self.task.done():
                self.frontier(position)

    def schedule(self, position: Position) -> None:
        if self.task is not None and not self.task.done():
            return
        self.frontier(position)
        keys = [
            key for key, point in self.points.items() if point["status"] == "unexplored"
        ]
        if self.surrogate:
            if not keys:
                for theta in self.surrogate.propose(
                    position,
                    5,
                    [
                        row
                        for key, row in self.values.items()
                        if self.identities[key] > self.branch_start
                    ],
                ):
                    key = f"sample:{len(self.identities)}"
                    self.values[key] = theta
                    self.points[key] = self.point(
                        key,
                        position
                        if self.surrogate.frame
                        else Surrogate.grid(len(self.points)),
                        "unexplored",
                    )
                    keys.append(key)
        elif keys:
            keys = [
                min(
                    keys,
                    key=lambda key: math.dist(self.points[key]["position"], position),
                )
            ]
        if keys:
            self.task = asyncio.create_task(self.generate(keys))

    async def generate(self, keys: list[str]) -> None:
        def update(key: str, **fields) -> None:
            self.points[key] = self.points[key] | fields
            self.delta([self.points[key]], panel=self.panel())

        for key in keys:
            update(key, status="queued")
        self.save()
        try:
            for key in keys:
                update(key, status="generating")
                self.step += 1
                try:
                    generated = await self.engine.generate(
                        self.workflow,
                        self.values[key],
                        self.id,
                        self.step,
                        self,
                        seed_binding=self.inactive_seeds,
                    )
                    self.sample_seeds[key] = self.workflow.seeds(
                        self.values[key], self.inactive_seeds
                    )
                    if (
                        self.surrogate
                        and generated.vector is not None
                        and generated.layout_space_id is not None
                    ):
                        self.surrogate.add(
                            Observation(key, self.values[key], generated.vector),
                            generated.layout_space_id,
                        )
                        self.reproject()
                    score = generated.score
                    if score is not None and not 0 <= score <= 1:
                        score = None
                    self.error = None
                    update(key, status="ready", score=score, **generated.image)
                except Exception as exc:
                    LOG.warning("Generation failed for %s", key, exc_info=True)
                    self.error = str(exc)
                    update(key, status="failed")
                self.save()
            if self.surrogate and self.surrogate.frame is None:
                self.refit()
        finally:
            self.save()

    def refine(self, controls: Json) -> None:
        if self.lattice is None or not hasattr(self, "last_camera"):
            raise ValueError("Refinement requires a lattice sample near the camera")
        if self.task and not self.task.done():
            raise ValueError("Wait for the current generation batch before refining")
        _, _, parent = self.last_camera
        if (
            not isinstance(parent, str)
            or parent not in self.values
            or not parent.startswith("lattice:")
        ):
            raise ValueError("Move to a lattice sample before refining")
        key = controls["refine_axis"]
        axis = next(
            (i for i, p in enumerate(self.workflow.parameters) if p.key == key), None
        )
        if axis is None:
            raise ValueError("Unknown refine parameter")
        domain = self.workflow.parameters[axis].domain
        rows = list(self.values[parent])
        try:
            value = domain.refine(rows[axis], controls["refine_offset"])
        except InvalidOperation as exc:
            raise ValueError(
                "Provide a decimal refine offset between -10 and 10 tenths"
            ) from exc
        if value == rows[axis]:
            raise ValueError("Refinement resolves to the original value")
        coords = list(self.points[parent]["position"])
        coords[axis] += domain.refinement_distance(rows[axis], value)
        if abs(coords[axis]) > AXIS_MAX:
            raise ValueError("Refinement exceeds the lattice bounds")
        rows[axis] = value
        identity = f"refine:{parent}:{digest(rows)}"
        if identity in self.points and self.points[identity]["status"] == "ready":
            return
        self.values[identity] = tuple(rows)
        self.points[identity] = self.point(identity, cube(coords), "unexplored")
        self.task = asyncio.create_task(self.generate([identity]))

    def apply_controls(self, payload: Json) -> None:
        values = payload.get("control_values", {})
        action = payload.get("activated")
        view = values.get("view", self.view)
        paths = values.get("show_paths", self.show_paths)
        if view not in VIEW_OPTIONS or type(paths) is not bool:
            raise ValueError("Invalid view or path visibility")
        if view != VIEW_OPTIONS[0] and self.replay_file is None:
            raise ValueError("Run paired replay for this trajectory first")
        if action == "refine":
            self.refine(values)
        if action == "refit":
            if self.surrogate is None:
                raise ValueError(
                    "PCA is available for workflows with more than three parameters"
                )
            if self.task and not self.task.done():
                raise ValueError(
                    "Wait for the current generation batch before refitting"
                )
            self.refit()
        if action == "record_waypoint":
            if self.store is None:
                raise ValueError("Waypoints require a viewport session")
            if not hasattr(self, "last_camera"):
                raise ValueError("Move the camera before recording a waypoint")
            position, forward, key = self.last_camera
            origin = self.surrogate.origin if self.surrogate else self.workflow.origin
            sample = self.points.get(key) if isinstance(key, str) else None
            if (
                isinstance(key, str)
                and sample is not None
                and sample["status"] == "ready"
            ):
                theta, position = self.values[key], cube(sample["position"])
            else:
                key, theta = None, origin
            self.store.append(
                Waypoint(
                    str(uuid4()),
                    position,
                    self.revision,
                    self.workflow.theta(theta),
                    self.sample_seeds.get(
                        key, self.workflow.seeds(theta, self.inactive_seeds)
                    )
                    if key is not None
                    else self.workflow.seeds(theta, self.inactive_seeds),
                    key,
                    forward,
                    self.frame_id if key is not None else self.last_camera_frame,
                )
            )
        if action == "branch":
            if self.surrogate is None or self.surrogate.frame is None:
                raise ValueError("Fit a PCA frame before branching seeds")
            if self.task and not self.task.done():
                raise ValueError(
                    "Wait for the current generation batch before branching"
                )
            binding = json.loads(values.get("seed_binding", "{}"))
            indices = {p.key: i for i, p in enumerate(self.workflow.parameters)}
            if (
                not isinstance(binding, dict)
                or not binding
                or binding.keys() - self.workflow.seed_parameters.keys()
            ):
                raise ValueError("Provide a JSON object keyed by parameter id")
            seeds = self.workflow.canonical_binding(binding)
            self.surrogate = self.surrogate.branch(
                {indices[key]: value for key, value in seeds.items() if key in indices},
                values.get("warm_start") is True,
            )
            self.inactive_seeds.update(
                {key: value for key, value in seeds.items() if key not in indices}
            )
            self.branch_start = len(self.identities)
            self.points = {
                key: point
                for key, point in self.points.items()
                if point["status"] == "ready"
            }
            self.values = {key: self.values[key] for key in self.points}
            self.save()
        self.error = None
        self.show_paths = paths
        if self.view != view:
            self.view = view
            self.revision += 1
            self.emit(self.snapshot())
        elif action == "branch":
            self.emit(self.snapshot())
        else:
            self.delta(panel=self.panel(), trajectories=self.paths())
        self.save()


class ViewerServer:
    def __init__(
        self,
        engine: Engine,
        directory: Path,
        config: Json,
        *,
        heartbeat: float = 8,
        host: str = "127.0.0.1",
        port: int | None = None,
    ):
        self.engine = engine
        self.directory = directory
        self.config = config
        self.heartbeat = min(10, heartbeat)
        self.sessions: dict[str, Session] = {}
        self.stateless: Session | None = None
        self.port = port
        bound_host = host.casefold().removeprefix("[").removesuffix("]")
        try:
            loopback = ip_address(bound_host).is_loopback
        except ValueError:
            loopback = bound_host == "localhost"
        hosts = LOOPBACK_HOSTS | {bound_host} if loopback else {bound_host}
        self.hosts = {f"[{name}]" if ":" in name else name for name in hosts}
        self.loading = asyncio.Lock()

    @web.middleware
    async def local_request(
        self,
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        socket_address = (
            request.transport.get_extra_info("sockname") if request.transport else None
        )
        port = self.port or (
            socket_address[1] if isinstance(socket_address, tuple) else None
        )
        hosts = request.headers.getall("Host", [])
        if (
            port is None
            or len(hosts) != 1
            or hosts[0].casefold() not in {f"{host}:{port}" for host in self.hosts}
        ):
            return self.error("Host does not match the Explorer listener", 403)
        origins = request.headers.getall("Origin", [])
        if origins and (
            len(origins) != 1
            or origins[0].casefold() != f"{request.scheme}://{hosts[0].casefold()}"
        ):
            return self.error("Origin does not match the Explorer listener", 403)
        if request.method == "POST":
            types = request.headers.getall("Content-Type", [])
            if (
                len(types) != 1
                or types[0].partition(";")[0].strip().casefold() != "application/json"
            ):
                return self.error("POST requires application/json", 403)
        return await handler(request)

    def app(self) -> web.Application:
        app = web.Application(middlewares=[self.local_request])
        app.add_routes(
            [
                web.get("/health", self.health),
                web.post("/catalog/stream", self.stream),
                web.post("/projection", self.projection),
                web.post("/viewport", self.viewport),
            ]
        )
        app.on_shutdown.append(self.shutdown)
        return app

    async def shutdown(self, app: web.Application) -> None:
        tasks = []
        sessions = list(self.sessions.values())
        if self.stateless is not None:
            sessions.append(self.stateless)
        for session in sessions:
            if session.stream is not None:
                self.close_stream(session.stream)
                session.stream = None
                session.ack.set()
            if session.task and not session.task.done():
                session.task.cancel()
                tasks.append(session.task)
        await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def close_stream(queue: asyncio.Queue[Json | None]) -> None:
        while not queue.empty():
            queue.get_nowait()
        queue.put_nowait(None)

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "capabilities": CAPABILITIES})

    def evict_idle_sessions(self, now: float, *, make_room: bool = False) -> None:
        idle = sorted(
            (
                session
                for session in self.sessions.values()
                if session.stream is None
                and (session.task is None or session.task.done())
                and not session.busy_local_gpu
            ),
            key=lambda session: session.last_access,
        )
        for session in idle:
            if now - session.last_access < SESSION_IDLE_SECONDS and (
                not make_room or len(self.sessions) < SESSION_LIMIT
            ):
                break
            del self.sessions[session.id]

    async def get(
        self, session_id: str | None, *, durable: bool = False
    ) -> Session | None:
        async with self.loading:
            now = monotonic()
            self.evict_idle_sessions(now)
            if session_id is None and not durable:
                active = await self.engine.comfy.workflow()
                if self.stateless is None or self.stateless.active != active:
                    schemas = await self.engine.comfy.schemas()
                    self.stateless = Session(
                        "stateless", self.engine, active, schemas, self.config, None
                    )
                return self.stateless

            saved = None
            if session_id is not None:
                if not isinstance(session_id, str):
                    return None
                if session_id in self.sessions:
                    session = self.sessions[session_id]
                    session.last_access = now
                    return session
                try:
                    if str(UUID(session_id)) != session_id:
                        return None
                except ValueError:
                    return None
                path = self.directory / session_id
                if not (path / "session.json").is_file():
                    return None

            self.evict_idle_sessions(now, make_room=True)
            if len(self.sessions) >= SESSION_LIMIT:
                raise web.HTTPServiceUnavailable(
                    text="All Explorer viewport sessions are active"
                )

            if session_id is None:
                active, schemas = await asyncio.gather(
                    self.engine.comfy.workflow(), self.engine.comfy.schemas()
                )
                session_id = str(uuid4())
                store = TrajectoryStore(self.directory / session_id)
                config = self.config
            else:
                store = TrajectoryStore(self.directory / session_id)
                saved = store.load_session()
                active, schemas, config = (
                    saved["workflow"],
                    saved["schemas"],
                    saved["config"],
                )

            session = Session(
                session_id, self.engine, active, schemas, config, store, saved=saved
            )
            self.sessions[session_id] = session
            return session

    @staticmethod
    def error(message: str, status: int) -> web.Response:
        return web.json_response({"error": message}, status=status)

    async def stream(self, request: web.Request) -> web.StreamResponse:
        try:
            payload = await request.json()
            sid = payload.get("session_id")
            capabilities = set(payload.get("client_capabilities", []))
            epoch = payload.get("stream_epoch", 0)
            if type(epoch) is not int or epoch < 0 or (sid is None and epoch):
                return self.error("Invalid stream epoch", 400)
            if (
                sid is None
                and "rootless" not in capabilities
                and not (payload.get("roots") or payload.get("url_catalogs"))
            ):
                return self.error(
                    "An empty catalog requires the rootless capability", 400
                )
        except (ValueError, TypeError, AttributeError):
            return self.error("Invalid catalog request", 400)
        response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        try:
            session = await self.get(sid, durable="session_viewport" in capabilities)
        except web.HTTPException:
            raise
        except Exception as exc:
            await response.prepare(request)
            await response.write(
                (json_text({"kind": "error", "message": str(exc)}) + "\n").encode()
            )
            return response
        if session is None or (sid is not None and epoch != session.epoch):
            await response.prepare(request)
            await response.write(
                (
                    json_text(
                        {
                            "kind": "session_expired",
                            "session_id": sid,
                            "reason": "Session or stream epoch is unavailable",
                        }
                    )
                    + "\n"
                ).encode()
            )
            return response
        if "session_viewport" not in capabilities:
            snapshot = session.snapshot(complete=True, capabilities=capabilities)
            await response.prepare(request)
            await response.write((json_text(snapshot) + "\n").encode())
            return response
        if session.stream is not None:
            self.close_stream(session.stream)
        queue: asyncio.Queue[Json | None] = asyncio.Queue(maxsize=256)
        session.stream = queue
        session.capabilities = capabilities
        session.epoch += 1
        session.sequence = session.ack_seq = 0
        session.yielded = False
        session.budget = None
        session.ack.set()
        session.save()
        first = session.snapshot()
        if session.busy_local_gpu or session.evict_to_mib is not None:
            session.emit_activity()
        try:
            await response.prepare(request)
            await response.write((json_text(first) + "\n").encode())
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), self.heartbeat)
                except TimeoutError:
                    event = {"kind": "heartbeat"}
                if event is None:
                    break
                await response.write((json_text(event) + "\n").encode())
        except ConnectionError:
            pass
        finally:
            if session.stream is queue:
                session.stream = None
                session.last_access = monotonic()
                session.ack.set()
        return response

    async def projection(self, request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            sid = payload.get("session_id")
            session = await self.get(sid)
            if session is None or (
                sid is not None and payload.get("stream_epoch") != session.epoch
            ):
                return self.error("Session or stream epoch is unavailable", 409)
            capabilities = (
                set(payload.get("client_capabilities", [])) if sid is None else None
            )
            error = None
            try:
                session.apply_controls(payload)
            except (
                ValueError,
                KeyError,
                RuntimeError,
                TypeError,
                AttributeError,
            ) as exc:
                error = str(exc)
            offset, limit = payload.get("offset", 0), payload.get("limit", 0)
            if (
                type(offset) is not int
                or type(limit) is not int
                or min(offset, limit) < 0
            ):
                return self.error("Invalid projection page", 400)
            return web.json_response(
                session.snapshot(
                    error=error,
                    complete=sid is None,
                    offset=offset,
                    limit=limit,
                    capabilities=capabilities,
                )
            )
        except (ValueError, TypeError, AttributeError):
            return self.error("Invalid projection request", 400)

    async def viewport(self, request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            session = self.sessions.get(payload.get("session_id"))
            if session is None or session.stream is None:
                return self.error("Session is expired or mismatched", 409)
            epoch, revision = payload["stream_epoch"], payload["coord_revision"]
            if (
                type(epoch) is not int
                or type(revision) is not int
                or min(epoch, revision) < 0
            ):
                raise ValueError("Invalid viewport fence")
            if epoch > session.epoch or revision > session.revision:
                return self.error("Viewport fence does not match the session", 409)
            if epoch == session.epoch and revision == session.revision:
                session.viewport(payload)
            return web.Response(status=204)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return self.error(f"Invalid viewport report: {exc}", 400)
