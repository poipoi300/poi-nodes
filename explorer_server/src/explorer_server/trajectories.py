"""Durable trajectories, paired evaluation, and ungrouped replay projections."""

import json
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from .cache import Json, atomic_write, json_text
from .domains import Position, Value, exact_int
from .pca import fit, normalized, quantile_type7

type SeedBinding = dict[str, str]


def seed_strings(values: Json) -> SeedBinding:
    return {key: str(exact_int(value)) for key, value in values.items()}


@dataclass(frozen=True)
class Waypoint:
    id: str
    position: Position
    coord_revision: int
    theta: dict[str, Value]
    seed_values: SeedBinding
    sample_key: str | None = None
    forward: Position | None = None
    frame_id: int | None = None


class TrajectoryStore:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.metadata = directory / "session.json"
        self.object_info = directory / "object_info.json"
        self.log = directory / "trajectory.jsonl"

    def save_session(self, metadata: Json) -> None:
        atomic_write(self.metadata, (json_text(metadata) + "\n").encode())

    def save_schemas(self, schemas: Json) -> None:
        content = (json_text(schemas) + "\n").encode()
        if (
            not self.object_info.exists()
            or sha256(self.object_info.read_bytes()).digest()
            != sha256(content).digest()
        ):
            atomic_write(self.object_info, content)

    def load_session(self) -> Json:
        metadata: Json = json.loads(self.metadata.read_text())
        if "schemas" not in metadata and self.object_info.is_file():
            metadata["schemas"] = json.loads(self.object_info.read_text())
        return metadata

    def append(self, waypoint: Waypoint) -> None:
        row = asdict(waypoint)
        row["seed_values"] = seed_strings(row["seed_values"])
        with self.log.open("a+b") as stream:
            # A process can stop during the last append. Preserve complete records.
            stream.seek(0)
            previous = stream.read()
            if previous and not previous.endswith(b"\n"):
                stream.truncate(previous.rfind(b"\n") + 1)
            stream.write(json_text(row).encode() + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(self.directory, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def waypoints(self) -> list[Waypoint]:
        if not self.log.exists():
            return []
        result = []
        for line in self.log.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            row["position"] = tuple(row["position"])
            if row.get("forward") is not None:
                row["forward"] = tuple(row["forward"])
            row["seed_values"] = seed_strings(row["seed_values"])
            result.append(Waypoint(**row))
        return result

    def projected(
        self, sample_positions: dict[str, Position], coord_revision: int
    ) -> list[Waypoint]:
        return [
            replace(
                wp,
                position=sample_positions[wp.sample_key],
                coord_revision=coord_revision,
            )
            if wp.sample_key in sample_positions
            else wp
            for wp in self.waypoints()
        ]


@dataclass(frozen=True)
class ReplaySample:
    path: str
    score: float | None = None
    embedding: Sequence[float] | None = None
    pc: float | None = None
    layout_space_id: str | None = None


def consistency(samples: Sequence[ReplaySample | None]) -> float | None:
    vectors = [
        sample.embedding
        for sample in samples
        if sample is not None
        and sample.embedding is not None
        and np.isfinite(sample.embedding).all()
        and np.any(np.asarray(sample.embedding) != 0)
    ]
    if len(vectors) < 2:
        return None
    spaces = {
        sample.layout_space_id
        for sample in samples
        if sample is not None and sample.embedding is not None
    }
    if len(spaces) != 1 or len({len(vector) for vector in vectors}) != 1:
        return None
    directions = normalized(vectors)
    return float(
        np.mean([np.clip(a @ b, -1, 1) for a, b in combinations(directions, 2)])
    )


def stats(values: list[float]) -> Json:
    if not values:
        return {"mean": None, "iqr": None}
    return {
        "mean": sum(values) / len(values),
        "iqr": quantile_type7(values, 0.75) - quantile_type7(values, 0.25),
    }


async def paired_replay(
    waypoints: Sequence[Waypoint],
    seeds: Sequence[SeedBinding],
    evaluate: Callable[[Waypoint, SeedBinding], Awaitable[ReplaySample]],
    *,
    confirm: Sequence[SeedBinding] = (),
    calibration: str = "raw",
) -> Json:
    evaluation = [seed_strings(seed) for seed in seeds]
    confirmation = [seed_strings(seed) for seed in confirm]
    keys = [json_text(seed) for seed in evaluation + confirmation]
    used = {json_text(seed_strings(wp.seed_values)) for wp in waypoints}
    seed_names = set(evaluation[0]) if evaluation else set()
    if (
        not evaluation
        or not seed_names
        or any(set(seed) != seed_names for seed in evaluation + confirmation)
        or len(set(keys)) != len(keys)
        or used.intersection(keys)
    ):
        raise ValueError(
            "Replay requires distinct held-out bindings with the same seed keys"
        )
    report: Json = {"calibration": calibration}
    for label, cohort in (("eval", evaluation), ("confirm", confirmation)):
        if not cohort:
            continue
        results: list[list[ReplaySample | None]] = []
        errors = []
        summaries = []
        for wp in waypoints:
            samples: list[ReplaySample | None] = []
            for index, seed in enumerate(cohort):
                try:
                    sample = await evaluate(wp, seed.copy())
                    if not sample.path or (
                        sample.score is not None and not np.isfinite(sample.score)
                    ):
                        raise ValueError("Missing replay output or non-finite score")
                    samples.append(sample)
                except Exception as exc:
                    samples.append(None)
                    errors.append(
                        {"waypoint_id": wp.id, "seed_idx": index, "error": str(exc)}
                    )
            results.append(samples)
            scores = [s.score for s in samples if s is not None and s.score is not None]
            summaries.append(
                {
                    "waypoint_id": wp.id,
                    "coverage": sum(s is not None for s in samples) / len(cohort),
                    "score_coverage": len(scores) / len(cohort),
                    "cosine_consistency": consistency(samples),
                    **stats(scores),
                }
            )
        pairs = []
        for a, b in combinations(range(len(waypoints)), 2):
            deltas = []
            failed = []
            for i, (left, right) in enumerate(zip(results[a], results[b], strict=True)):
                if (
                    left is None
                    or right is None
                    or left.score is None
                    or right.score is None
                ):
                    failed.append(i)
                else:
                    deltas.append(right.score - left.score)
            pairs.append(
                {
                    "left": waypoints[a].id,
                    "right": waypoints[b].id,
                    "failed_seed_indices": failed,
                    "coverage": len(deltas) / len(cohort),
                    "paired_deltas": deltas,
                    **stats(deltas),
                }
            )
        report[label] = {
            "seeds": cohort,
            "waypoints": summaries,
            "errors": errors,
            "pairs": pairs,
            "samples": [
                [None if s is None else asdict(s) for s in row] for row in results
            ],
        }
    add_replay_pcs(report)
    return report


def add_replay_pcs(report: Json) -> None:
    """Fit a replay-only frame when exploration used the parameter lattice."""
    cohort = [
        sample
        for row in report["eval"]["samples"]
        for sample in row
        if sample is not None and sample["embedding"] is not None
    ]
    spaces = {sample["layout_space_id"] for sample in cohort}
    if len(spaces) != 1 or len({len(sample["embedding"]) for sample in cohort}) != 1:
        return
    if any(sample["pc"] is not None for sample in cohort):
        return
    space = spaces.pop()
    frame = fit([sample["embedding"] for sample in cohort], space or "")
    for split in ("eval", "confirm"):
        for row in report.get(split, {}).get("samples", []):
            for sample in row:
                if (
                    sample is not None
                    and sample["embedding"] is not None
                    and sample["layout_space_id"] == space
                ):
                    sample["pc"] = float(
                        frame.transform([sample["embedding"]], space or "")[0, 0]
                    )


def replay_positions(
    waypoints: Sequence[Waypoint], results: Json, *, grid: bool
) -> list[Json]:
    points = []
    for i, (wp, samples) in enumerate(zip(waypoints, results["samples"], strict=True)):
        for j, sample in enumerate(samples):
            default = (
                {"path": "", "status": "failed"}
                if sample is None
                else {"path": sample["path"]}
            )
            score = None if sample is None else sample["score"]
            pc = 0 if sample is None else sample["pc"] or 0
            dx, dz = ((j % 4) - 1.5) * 0.25, ((j // 4) % 4 - 1.5) * 0.25
            dy = ((j // 16) % 4 - 1.5) * 0.25
            layer = j // 64
            if layer:
                shrink = 0.5**layer
                dx, dy, dz = dx * shrink, dy * shrink, dz * shrink
            position = (
                (float(i), float(j), pc if score is None else score)
                if grid
                else (wp.position[0] + dx, wp.position[1] + dy, wp.position[2] + dz)
            )
            points.append(
                default
                | {
                    "point_key": f"replay:{wp.id}:{j}",
                    "position": position,
                    "mutable_position": True,
                    "score": score,
                }
            )
    return points
