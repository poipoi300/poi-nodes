"""Per-output prompt signatures, execution provenance and content storage."""

import asyncio
import hashlib
import io
import json
import math
import os
import sqlite3
import struct
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

type Json = dict[str, Any]
PASSTHROUGH = {
    "PoiExploreFloat",
    "PoiExploreInt",
    "PoiExploreString",
    "PoiExploreCombo",
    "PoiExploreSeed",
}
PASSTHROUGH_CONTROLS = {
    "value",
    "label",
    "enabled",
    "min_value",
    "max_value",
    "step",
    "scale",
    "choices_json",
}
SINKS = {"SaveImage", "PreviewImage"}


def json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def input_spec(schema: Json, name: str) -> list[Any]:
    inputs = schema.get("input", {})
    return (
        inputs.get("required", {}).get(name)
        or inputs.get("optional", {}).get(name)
        or []
    )


def stripped_schema(schema: Json) -> Json:
    inputs = {
        group: {
            name: [
                "COMBO",
                {
                    k: v
                    for k, v in (spec[1] if len(spec) > 1 else {}).items()
                    if k not in {"options", "choices", "default"}
                },
            ]
            if isinstance(spec[0], list) or spec[0] == "COMBO"
            else spec
            for name, spec in specs.items()
        }
        for group, specs in schema.get("input", {}).items()
    }
    return {
        k: schema[k]
        for k in (
            "output",
            "output_is_list",
            "output_name",
            "output_node",
            "python_module",
            "version",
            "node_version",
        )
        if k in schema
    } | {"input": inputs}


def coerce(value: Any, kind: Any) -> Any:
    if kind == "INT":
        return int(value)
    if kind == "FLOAT":
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Invalid FLOAT literal")
        return number
    if kind == "STRING":
        return str(value)
    if kind == "BOOLEAN":
        return bool(value)
    return value


def scalar(value: Any) -> Any:
    if type(value) is float:
        return ["float", value.hex()]
    if isinstance(value, list):
        return ["list", [scalar(item) for item in value]]
    if isinstance(value, dict):
        return ["object", {k: scalar(v) for k, v in value.items()}]
    return ["literal", value]


def unwrap(value: Any) -> Any:
    if isinstance(value, dict) and "__value__" in value:
        return value["__value__"]
    return value


def is_link(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], (int, float))
    )


@dataclass(frozen=True)
class Signature:
    output_hash: str
    env_pin: str
    cacheable: bool


def canonicalize(verdict: Json, object_info: Json, target: str) -> Signature:
    prompt = verdict["replaced_prompt"]
    nodes = verdict["nodes"]
    ancestry: list[Any] = []
    indices: dict[str, int] = {}
    visiting: set[str] = set()
    classes: set[str] = set()
    cacheable = True

    def check(node_id: str) -> bool:
        nonlocal cacheable
        flags = nodes.get(node_id, {})
        if not flags.get("cacheable", False):
            cacheable = False
        return bool(flags.get("id_sensitive", False))

    def visit(node_id: str) -> int:
        nonlocal cacheable
        if node_id in visiting:
            raise ValueError("Cycle in prompt ancestry")
        if node_id in indices:
            return indices[node_id]
        visiting.add(node_id)
        node = prompt[node_id]
        kind = node["class_type"]
        sensitive = check(node_id)
        classes.add(kind)
        if kind not in object_info or node.get("enable_expand"):
            cacheable = False
        inputs = {}
        for key, raw in sorted(node["inputs"].items()):
            if key == "enable_expand" and raw:
                cacheable = False
            if key == "filename_prefix" and kind in SINKS:
                if is_link(raw):
                    visit(raw[0])
                continue
            spec = input_spec(object_info.get(kind, {}), key)
            inputs[key] = value_key(raw, spec[0] if spec else None)
        visiting.remove(node_id)
        index = indices[node_id] = len(ancestry)
        ancestry.append([kind, node_id if sensitive else None, inputs])
        return index

    def value_key(raw: Any, kind: Any) -> Any:
        nonlocal cacheable
        if is_link(raw):
            parent_id, socket = raw
            if type(socket) is not int:
                cacheable = False
            parent = prompt.get(parent_id)
            if parent is None:
                cacheable = False
                return ["unresolved", raw]
            if socket == 0 and parent["class_type"] in PASSTHROUGH:
                parent_kind = parent["class_type"]
                classes.add(parent_kind)
                inputs = parent["inputs"]
                inner = inputs.get("value")
                if (
                    "value" in inputs
                    and inputs.keys() <= PASSTHROUGH_CONTROLS
                    and not any(is_link(item) for item in inputs.values())
                    and not parent.get("enable_expand")
                ):
                    sensitive = check(parent_id)
                    if (
                        not sensitive
                        and nodes.get(parent_id, {}).get("cacheable")
                        and parent_kind in object_info
                    ):
                        output_type = {
                            "PoiExploreSeed": "INT",
                            "PoiExploreInt": "INT",
                            "PoiExploreFloat": "FLOAT",
                        }.get(parent_kind)
                        value = unwrap(inner)
                        if parent_kind == "PoiExploreSeed":
                            seed = str(value)
                            if not seed.isascii() or not seed.isdecimal():
                                cacheable = False
                        if output_type is not None:
                            try:
                                value = coerce(value, output_type)
                            except (ValueError, TypeError, OverflowError):
                                cacheable = False
                        elif isinstance(value, str):
                            return scalar(value)
                        else:
                            cacheable = False
                        return literal(value, kind)
            return ["link", visit(parent_id), socket]
        return literal(unwrap(raw), kind)

    def literal(value: Any, kind: Any) -> Any:
        nonlocal cacheable
        try:
            return scalar(coerce(value, kind))
        except (ValueError, TypeError, OverflowError):
            cacheable = False
            return scalar(value)

    visit(target)
    pin = dict(verdict["env_pin_parts"])
    pins = pin.get("node_schemas", {})
    pin["node_schemas"] = {kind: pins.get(kind) for kind in classes}
    if any(kind not in pins for kind in classes):
        cacheable = False
    if "custom_node_versions" in pin:
        pin["custom_node_versions"] = {
            name: value
            for name, value in pin["custom_node_versions"].items()
            if name in classes
        }
    pin["object_info"] = {
        kind: stripped_schema(object_info.get(kind, {})) for kind in classes
    }
    env = digest(pin)
    return Signature(digest([1, env, ancestry, verdict["assets"]]), env, cacheable)


def atomic_write(path: Path, data: bytes) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


class Cache:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.pixels = self.directory / "pixels"
        self.pixels.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "explorer.sqlite3"
        self.flights: dict[str, asyncio.Future[None]] = {}
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS executions(
                    execution_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, step_idx INTEGER NOT NULL,
                    prompt_id TEXT NOT NULL, output_canonical_hash TEXT NOT NULL, cacheable INTEGER NOT NULL,
                    executed_prompt_json TEXT NOT NULL, seed_binding_json TEXT NOT NULL,
                    theta_json TEXT NOT NULL, outputs_json TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS cache_index(
                    output_canonical_hash TEXT PRIMARY KEY, execution_id TEXT NOT NULL REFERENCES executions(execution_id),
                    env_pin TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS layout_vectors(
                    pixel_sha256 TEXT NOT NULL, layout_space_id TEXT NOT NULL, dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(pixel_sha256, layout_space_id)
                );
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA synchronous = FULL")
            with db:
                yield db

    @asynccontextmanager
    async def reserve(self, signature: Signature) -> AsyncIterator[None]:
        if not signature.cacheable:
            yield
            return
        key = signature.output_hash
        while key in self.flights:
            await asyncio.shield(self.flights[key])
        future = self.flights[key] = asyncio.get_running_loop().create_future()
        try:
            yield
        finally:
            del self.flights[key]
            future.set_result(None)

    def record(
        self,
        signature: Signature,
        execution_id: str,
        session_id: str,
        step_idx: int,
        prompt_id: str,
        prompt: Json,
        seeds: Json,
        theta: Json,
        outputs: Json,
        *,
        verified: bool,
    ) -> None:
        eligible = verified and signature.cacheable and self._valid_outputs(outputs)
        with self.connect() as db:
            db.execute(
                "INSERT INTO executions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                (
                    execution_id,
                    session_id,
                    step_idx,
                    prompt_id,
                    signature.output_hash,
                    int(eligible),
                    json_text(prompt),
                    json_text(seeds),
                    json_text(theta),
                    json_text(outputs),
                ),
            )
            if eligible:
                db.execute(
                    "INSERT INTO cache_index VALUES (?, ?, ?, CURRENT_TIMESTAMP) ON CONFLICT(output_canonical_hash) "
                    "DO UPDATE SET execution_id=excluded.execution_id, env_pin=excluded.env_pin, created_at=excluded.created_at",
                    (signature.output_hash, execution_id, signature.env_pin),
                )

    def _valid_outputs(self, outputs: Json) -> bool:
        images = outputs.get("images", [])
        return bool(images) and all(Path(image["path"]).is_file() for image in images)

    def lookup(self, signature: Signature) -> Json | None:
        if not signature.cacheable:
            return None
        with self.connect() as db:
            row = db.execute(
                "SELECT outputs_json FROM cache_index JOIN executions USING(execution_id) "
                "WHERE cache_index.output_canonical_hash=? AND env_pin=?",
                (signature.output_hash, signature.env_pin),
            ).fetchone()
        if row is None:
            return None
        outputs: Json = json.loads(row[0])
        return outputs if self._valid_outputs(outputs) else None

    def store_pixels(self, image: Image.Image) -> Json:
        if image.mode not in {"L", "LA", "RGB", "RGBA", "1", "I;16"}:
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        pixel_hash = hashlib.sha256(
            struct.pack(">II", *image.size) + image.mode.encode() + image.tobytes()
        ).hexdigest()
        path = self.pixels / f"{pixel_hash}.png"
        if not path.exists():
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            atomic_write(path, buffer.getvalue())
        return {
            "pixel_sha256": pixel_hash,
            "path": str(path),
            "width": image.width,
            "height": image.height,
        }

    def put_vector(self, pixels: str, layout_space: str, vector: list[float]) -> None:
        if not vector or not all(math.isfinite(value) for value in vector):
            raise ValueError("Expected a finite layout vector")
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO layout_vectors VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
                (
                    pixels,
                    layout_space,
                    len(vector),
                    struct.pack(f"<{len(vector)}f", *vector),
                ),
            )

    def get_vector(self, pixels: str, layout_space: str) -> list[float] | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT dim, vector_blob FROM layout_vectors WHERE pixel_sha256=? AND layout_space_id=?",
                (pixels, layout_space),
            ).fetchone()
        return None if row is None else list(struct.unpack(f"<{row[0]}f", row[1]))
