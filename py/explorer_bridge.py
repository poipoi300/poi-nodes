"""Revision-fenced Explorer sync and ComfyUI runtime inspection."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import platform
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from contextlib import nullcontext, suppress
from dataclasses import dataclass

from .explorer_assets import AssetHashCache, FileStamp, embedding_segments, file_stamp, resolve_assets

PROTOCOL_VERSION = 1
WORKFLOW_FILENAME = "poi_explorer_active.json"
BOOT_ID = str(uuid.uuid4())
EXPLORER_CLIENT_PREFIX = "poi-explorer-"
WORKFLOW_UPDATED = "poi.explorer.workflow_updated"
_PURE_FILE_NODES = {"LoadImage", "LoadImageMask", "LoadLatent"}
_IMAGE_OUTPUT_NODES = {"SaveImage", "PreviewImage"}
_PROMPT_METADATA = {"PROMPT", "EXTRA_PNGINFO"}
_LOG = logging.getLogger(__name__)


def _digest(data) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _empty_workflow() -> dict:
    return {
        "workflow_id": None,
        "revision": 0,
        "api_prompt": {},
        "ui_metadata": {},
        "updated_at": None,
    }


def _read_workflow(path: str) -> dict:
    with open(path, encoding="utf-8") as file:
        state = json.load(file)
    if not (
        isinstance(state, dict)
        and state.keys() == _empty_workflow().keys()
        and _valid_revision(state["revision"])
        and (state["workflow_id"] is None or isinstance(state["workflow_id"], str))
        and (state["updated_at"] is None or type(state["updated_at"]) in (int, float))
        and _valid_api_prompt(state["api_prompt"])
        and isinstance(state["ui_metadata"], dict)
    ):
        raise ValueError("Invalid saved workflow")
    return state


def _write_workflow(path: str, state: dict) -> None:
    directory = os.path.dirname(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=".poi-explorer-", delete=False
        ) as file:
            temporary = file.name
            json.dump(state, file, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            with suppress(FileNotFoundError):
                os.unlink(temporary)


class WorkflowStore:
    def __init__(self, default_path: str | None):
        self._states: dict[str, tuple[FileStamp | None, dict]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        if default_path is not None:
            try:
                self.get(default_path)
            except OSError:
                _LOG.exception("Could not load default Explorer workflow")

    def _user_lock(self, path: str):
        with self._lock:
            return self._locks.setdefault(path, threading.Lock())

    def _get(self, path: str) -> dict:
        previous_stamp, state = self._states.get(path, (None, _empty_workflow()))
        try:
            stamp = file_stamp(os.stat(path))
            if stamp != previous_stamp:
                try:
                    state = _read_workflow(path)
                except (ValueError, RecursionError) as error:
                    _LOG.warning("Ignoring invalid Explorer workflow at %s: %s", path, error)
        except FileNotFoundError:
            stamp, state = None, _empty_workflow()
        self._states[path] = (stamp, state)
        return state

    def get(self, path: str) -> dict:
        path = os.path.realpath(path)
        with self._user_lock(path):
            return self._get(path)

    def update(self, path: str, payload: dict, notify: Callable[[dict], None]) -> tuple[bool, dict]:
        path = os.path.realpath(path)
        with self._user_lock(path):
            current = self._get(path)
            if not payload.get("force") and payload["base_revision"] != current["revision"]:
                return False, current
            state = {
                "workflow_id": payload.get("workflow_id") or current["workflow_id"] or str(uuid.uuid4()),
                "revision": current["revision"] + 1,
                "api_prompt": payload["api_prompt"],
                "ui_metadata": payload.get("ui_metadata", {}),
                "updated_at": time.time(),
            }
            _write_workflow(path, state)
            # Re-read on the next access in case an external writer superseded our replace.
            self._states[path] = (None, state)
            notify(state)
            return True, state


@dataclass(frozen=True)
class Runtime:
    server: object
    folders: object
    node_classes: dict[str, type]
    interrupt_processing: Callable[[], None]
    active_models_count: Callable[[], int] = lambda: 0
    reserved_free_bytes: Callable[[], int] = lambda: 0
    embedding_segments: Callable[[str], Iterable[str]] = embedding_segments
    comfy_version: str | None = None
    comfy_commit: str | None = None


def _node_schema(cls: type | None):
    get_schema = getattr(cls, "GET_SCHEMA", None)
    return get_schema() if callable(get_schema) else None


def _hidden_types(input_types: dict, schema) -> set[str]:
    entries = list(input_types.get("hidden", {}).values())
    entries.extend(getattr(schema, "hidden", ()) or ())
    return {
        str(getattr(kind, "value", kind)).upper()
        for entry in entries
        if (kind := entry[0] if isinstance(entry, (tuple, list)) and entry else entry)
    }


def _has_custom_fingerprint(cls: type) -> bool:
    if hasattr(cls, "IS_CHANGED"):
        return True
    base = getattr(cls, "GET_BASE_CLASS", None)
    if callable(base):
        base = base()
    for parent in cls.__mro__:
        if parent is base or parent.__name__ in {"ComfyNode", "_ComfyNodeInternal"}:
            break
        if "fingerprint_inputs" in parent.__dict__:
            return callable(getattr(parent, "fingerprint_inputs"))
    return False


def _classification(cacheable: bool, id_sensitive: bool, reason: str) -> dict:
    return {"cacheable": cacheable, "id_sensitive": id_sensitive, "reason": reason}


def _classify(class_type: str, cls: type | None, input_types: dict, schema) -> dict:
    if cls is None:
        return _classification(False, False, "unknown_node_class")
    if getattr(schema, "not_idempotent", False) or getattr(cls, "NOT_IDEMPOTENT", False):
        return _classification(False, True, "not_idempotent")

    hidden = _hidden_types(input_types, schema)
    if any(
        kind in {"DYNPROMPT", "EXECUTION_LIST", "COMFY_USAGE_SOURCE"}
        or kind.startswith(("AUTH_", "AUTHORIZATION", "API_KEY"))
        for kind in hidden
    ):
        return _classification(False, True, "hidden_runtime_input")

    has_prompt_metadata = bool(hidden & _PROMPT_METADATA) and class_type not in _IMAGE_OUTPUT_NODES
    id_sensitive = "UNIQUE_ID" in hidden or has_prompt_metadata
    # V1 nodes can return an expansion at runtime without declaring it in their schema.
    if getattr(schema, "enable_expand", False):
        return _classification(False, id_sensitive, "dynamic_subgraph")
    if class_type not in _PURE_FILE_NODES and _has_custom_fingerprint(cls):
        return _classification(False, id_sensitive, "custom_is_changed")
    return _classification(True, id_sensitive, "hidden_prompt_metadata" if has_prompt_metadata else "ok")


def _inspect_node(class_type: str, cls: type | None) -> tuple[dict, object, dict]:
    schema = _node_schema(cls)
    input_types = cls.INPUT_TYPES() if hasattr(cls, "INPUT_TYPES") else {}
    return input_types, schema, _classify(class_type, cls, input_types, schema)


def classify_node(class_type: str, classes: dict[str, type]) -> dict:
    return _inspect_node(class_type, classes.get(class_type))[2]


def _stable_inputs(input_types: dict) -> dict:
    stable = {}
    for group, declarations in input_types.items():
        stable[group] = {}
        for name, spec in declarations.items():
            if isinstance(spec, (tuple, list)) and spec:
                kind, *config = spec
                if isinstance(kind, list) or kind == "COMBO":
                    config = [
                        {key: value for key, value in options.items() if key != "options"}
                        if isinstance(options, dict) else options
                        for options in config
                    ]
                    spec = ("COMBO", *(config or [{}]))
            stable[group][name] = spec
    return stable


def _node_pin(cls: type, input_types: dict, schema, classification: dict) -> str:
    return _digest({
        "inputs": _stable_inputs(input_types),
        "outputs": getattr(cls, "RETURN_TYPES", ()),
        "output_names": getattr(cls, "RETURN_NAMES", ()),
        "output_is_list": getattr(cls, "OUTPUT_IS_LIST", ()),
        "input_is_list": getattr(cls, "INPUT_IS_LIST", False),
        "output_node": _is_output_node(cls, schema),
        "classification": classification,
    })


def _is_output_node(cls: type | None, schema=None) -> bool:
    is_output = getattr(cls, "OUTPUT_NODE", None)
    if is_output is not None:
        return bool(is_output)
    if schema is None:
        schema = _node_schema(cls)
    return bool(getattr(schema, "is_output_node", False))


def _link_target(value) -> str | None:
    if (
        isinstance(value, list) and len(value) == 2
        and isinstance(value[0], str) and isinstance(value[1], (int, float))
    ):
        return value[0]
    return None


def _reachable_nodes(prompt: dict, targets: list[str] | None, classes: dict[str, type]) -> list[str]:
    if targets is None:
        targets = [
            node_id for node_id, node in prompt.items()
            if _is_output_node(classes.get(node["class_type"]))
        ] or list(prompt)
    reached: set[str] = set()
    to_visit = targets.copy()
    while to_visit:
        node_id = to_visit.pop()
        if node_id in reached or node_id not in prompt:
            continue
        reached.add(node_id)
        to_visit.extend(
            link for value in prompt[node_id]["inputs"].values()
            if (link := _link_target(value)) is not None
        )
    return sorted(reached)


def _strings(value) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _explorer_client(item) -> str | None:
    extra = item[3]
    client = extra.get("client_id")
    if isinstance(client, str) and client and (
        client.startswith(EXPLORER_CLIENT_PREFIX) or extra.get("poi_explorer") is True
    ):
        return client
    return None


class ExplorerBridge:
    def __init__(
        self,
        runtime: Runtime,
        database: str,
        *,
        boot_id: str = BOOT_ID,
        deadman_timeout: float = 15.0,
        monotonic: Callable[[], float] = time.monotonic,
        wall_time_ns: Callable[[], int] = time.time_ns,
    ):
        self.runtime = runtime
        self.boot_id = boot_id
        self.deadman_timeout = deadman_timeout
        self.monotonic = monotonic
        self.wall_time_ns = wall_time_ns
        default_dir = runtime.folders.get_public_user_directory("default")
        self.workflows = WorkflowStore(os.path.join(default_dir, WORKFLOW_FILENAME) if default_dir else None)
        self.asset_cache = AssetHashCache(database)
        self.last_flush_wall_time_ns = wall_time_ns()
        self.loaded_asset_digests: dict[str, str] = {}
        self._asset_lock = threading.Lock()
        self._fingerprint_lock = asyncio.Lock()
        self._sessions: dict[str, float | None] = {}

    def _response(self, **data) -> dict:
        return {"protocol_version": PROTOCOL_VERSION, "boot_id": self.boot_id, **data}

    def request_workflow_path(self, request) -> str | None:
        return self.runtime.server.user_manager.get_request_user_filepath(request, WORKFLOW_FILENAME)

    def read_workflow(self, path: str) -> dict:
        return self._response(**self.workflows.get(path))

    def sync_workflow(self, path: str, payload: dict) -> tuple[int, dict]:
        def notify(state: dict) -> None:
            self.runtime.server.send_sync(WORKFLOW_UPDATED, {
                "workflow_id": state["workflow_id"],
                "revision": state["revision"],
                "updated_at": state["updated_at"],
                "boot_id": self.boot_id,
            })

        updated, state = self.workflows.update(path, payload, notify)
        if updated:
            return 200, self._response(**state)
        return 409, self._response(
            error="revision_conflict", current_revision=state["revision"],
            workflow_id=state["workflow_id"], api_prompt=state["api_prompt"], ui_metadata=state["ui_metadata"],
        )

    def mark_flushed(self, assets: dict[str, str] | None = None) -> None:
        with self._asset_lock:
            self.last_flush_wall_time_ns = self.wall_time_ns()
            # A barrier can run before a changed file has been probed. Start a new baseline.
            self.loaded_asset_digests = dict(assets) if assets is not None else {}

    def _fingerprint_prompt(self, prompt: dict, targets: list[str] | None):
        runtime = self.runtime
        replaced = copy.deepcopy(prompt)
        replacements = runtime.server.node_replace_manager
        replacements.apply_replacements(replaced)
        reachable = _reachable_nodes(replaced, targets, runtime.node_classes)
        nodes = {}
        pins = {}
        classifications = {}
        strings_by_class: dict[str, set[str]] = {}
        for node_id in reachable:
            node = replaced[node_id]
            class_type = node["class_type"]
            if class_type not in classifications:
                cls = runtime.node_classes.get(class_type)
                input_types, schema, classification = _inspect_node(class_type, cls)
                classifications[class_type] = classification
                if cls is not None:
                    pins[class_type] = _node_pin(cls, input_types, schema, classification)
            nodes[node_id] = classifications[class_type]
            strings = strings_by_class.setdefault(class_type, set())
            for value in node["inputs"].values():
                if _link_target(value) is None:
                    strings.update(_strings(value))

        env = {
            "python_version": platform.python_version(),
            "comfyui_version": runtime.comfy_version,
            "comfyui_commit": runtime.comfy_commit,
            "replacement_rules_sha256": _digest(replacements.as_dict()),
            "node_schemas": pins,
        }
        asset_classes: dict[str, set[str]] = {}
        for class_type, strings in strings_by_class.items():
            for path in resolve_assets(strings, runtime.folders, runtime.embedding_segments):
                asset_classes.setdefault(path, set()).add(class_type)
        files = self.asset_cache.fingerprint(asset_classes)
        # These loaders already hash their file inputs through ComfyUI's IS_CHANGED hook.
        comfy_files = {
            path: fingerprint for path, fingerprint in files.items()
            if asset_classes[path] - _PURE_FILE_NODES
        }
        return replaced, nodes, env, files, comfy_files

    async def fingerprint(self, prompt: dict, targets: list[str] | None, mark_flushed: bool) -> dict:
        async with self._fingerprint_lock:
            loop = asyncio.get_running_loop()
            replaced, nodes, env, files, comfy_files = await loop.run_in_executor(
                None, self._fingerprint_prompt, prompt, targets
            )
            assets = {path: digest for path, (digest, _) in files.items()}
            if mark_flushed:
                self.mark_flushed({path: assets[path] for path in comfy_files})
            stale = self._record_asset_observations(comfy_files)

            return self._response(
                env_pin_parts=env, replaced_prompt=replaced, nodes=nodes, assets=assets,
                comfy_cache_stale=stale,
            )

    def _record_asset_observations(self, files: dict[str, tuple[str, int]]) -> bool:
        with self._asset_lock:
            models_loaded = self.runtime.active_models_count() > 0
            stale = False
            for path, (digest, mtime_ns) in files.items():
                previous_digest = self.loaded_asset_digests.setdefault(path, digest)
                if digest != previous_digest or (models_loaded and mtime_ns > self.last_flush_wall_time_ns):
                    stale = True
            return stale

    def _queue_snapshot(self):
        queue = self.runtime.server.prompt_queue
        snapshot = getattr(queue, "get_current_queue_volatile", None) or queue.get_current_queue
        return snapshot()

    def _session_ids(self, running, pending) -> set[str]:
        return (
            self._sessions.keys()
            | {client for item in (*running, *pending) if (client := _explorer_client(item))}
            | {client for client in self.runtime.server.sockets if client.startswith(EXPLORER_CLIENT_PREFIX)}
        )

    def runtime_state(self) -> dict:
        running, pending = self._queue_snapshot()
        return self._response(
            native_running=any(_explorer_client(item) is None for item in running),
            queue_running_ids=[item[1] for item in sorted(running, key=lambda item: item[:2])],
            queue_pending_ids=[item[1] for item in sorted(pending, key=lambda item: item[:2])],
            active_models_count=self.runtime.active_models_count(),
            torch_reserved_free_bytes=self.runtime.reserved_free_bytes(),
            explorer_clients=sorted(self._session_ids(running, pending)),
        )

    def monitor_once(self) -> None:
        server = self.runtime.server
        queue = server.prompt_queue
        now = self.monotonic()
        # Hold the queue's RLock across detection, deletion, and any fallback interrupt.
        with getattr(queue, "mutex", nullcontext()):
            running, pending = self._queue_snapshot()
            native_running = any(_explorer_client(item) is None for item in running)
            cancelled_work = False
            for client in sorted(self._session_ids(running, pending)):
                if client in server.sockets:
                    self._sessions[client] = None
                    continue
                absent_since = self._sessions.get(client)
                if absent_since is None:
                    self._sessions[client] = now
                    continue
                if now - absent_since <= self.deadman_timeout:
                    continue

                for item in pending:
                    if _explorer_client(item) == client:
                        cancelled_work = queue.delete_queue_item(
                            lambda queued, prompt_id=item[1]: queued[1] == prompt_id
                            and _explorer_client(queued) == client
                        ) or cancelled_work
                interrupt = getattr(queue, "interrupt_if_running", None)
                for item in running:
                    if _explorer_client(item) == client:
                        if interrupt is not None:
                            cancelled_work = interrupt(item[1]) or cancelled_work
                        elif not native_running:
                            self.runtime.interrupt_processing()
                            cancelled_work = True
                del self._sessions[client]

            if cancelled_work and not native_running:
                queue.set_flag("unload_models", True)
                queue.set_flag("free_memory", True)

    async def monitor(self) -> None:
        while True:
            try:
                self.monitor_once()
            except Exception:
                _LOG.exception("Explorer dead-man switch failed")
            await asyncio.sleep(min(1.0, max(0.01, self.deadman_timeout / 4)))


def _valid_revision(revision: object) -> bool:
    return type(revision) is int and revision >= 0


def _valid_api_prompt(prompt: object) -> bool:
    return isinstance(prompt, dict) and all(
        isinstance(node_id, str)
        and isinstance(node, dict)
        and isinstance(node.get("class_type"), str)
        and isinstance(node.get("inputs"), dict)
        for node_id, node in prompt.items()
    )


def _valid_workflow(data: dict) -> bool:
    return (
        _valid_revision(data.get("base_revision"))
        and _valid_api_prompt(data.get("api_prompt"))
        and isinstance(data.get("ui_metadata", {}), dict)
        and isinstance(data.get("force", False), bool)
        and ("workflow_id" not in data or isinstance(data["workflow_id"], str) and bool(data["workflow_id"]))
    )


def _valid_fingerprint(data: dict) -> bool:
    targets = data.get("target_outputs")
    return (
        _valid_api_prompt(data.get("prompt"))
        and (targets is None or isinstance(targets, list) and all(isinstance(node, str) for node in targets))
        and isinstance(data.get("mark_flushed", False), bool)
    )


def register_routes(bridge: ExplorerBridge) -> None:
    from aiohttp import web

    routes = bridge.runtime.server.routes

    def error_response(error, status):
        return web.json_response(bridge._response(error=error), status=status)

    async def read_json(request):
        try:
            data = await request.json()
        except (ValueError, web.HTTPBadRequest):
            return None
        return data if isinstance(data, dict) else None

    def workflow_path(request):
        try:
            return bridge.request_workflow_path(request)
        except KeyError:
            return None

    @routes.get("/poi/explorer/workflow")
    async def get_workflow(request):
        try:
            path = workflow_path(request)
            if path is None:
                return error_response("unknown_user", 403)
            result = await asyncio.to_thread(bridge.read_workflow, path)
        except OSError:
            _LOG.exception("Could not read the Explorer workflow")
            return error_response("workflow_read_failed", 500)
        return web.json_response(result)

    @routes.post("/poi/explorer/workflow")
    async def post_workflow(request):
        data = await read_json(request)
        if data is None or not _valid_workflow(data):
            return error_response("invalid_workflow", 400)
        try:
            path = workflow_path(request)
            if path is None:
                return error_response("unknown_user", 403)
            status, result = await asyncio.to_thread(bridge.sync_workflow, path, data)
        except OSError:
            _LOG.exception("Could not save the Explorer workflow")
            return error_response("workflow_write_failed", 500)
        return web.json_response(result, status=status)

    @routes.post("/poi/explorer/fingerprint")
    async def fingerprint(request):
        data = await read_json(request)
        if data is None or not _valid_fingerprint(data):
            return error_response("invalid_prompt", 400)
        try:
            result = await bridge.fingerprint(
                data["prompt"], data.get("target_outputs"), data.get("mark_flushed", False)
            )
        except Exception:
            # Third-party INPUT_TYPES and GET_SCHEMA hooks can fail with arbitrary exceptions.
            _LOG.exception("Could not fingerprint the Explorer prompt")
            return error_response("fingerprint_failed", 500)
        return web.json_response(result)

    @routes.get("/poi/explorer/runtime_state")
    async def runtime_state(request):
        return web.json_response(bridge.runtime_state())

    async def monitor_context(app):
        task = asyncio.create_task(bridge.monitor(), name="poi-explorer-deadman")
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    bridge.runtime.server.app.cleanup_ctx.append(monitor_context)


_bridge: ExplorerBridge | None = None


def mark_flushed() -> None:
    if _bridge is not None:
        _bridge.mark_flushed()


def register_comfyui() -> ExplorerBridge | None:
    """Register during ComfyUI's custom node loading phase, if present."""
    global _bridge
    prompt_server = getattr(sys.modules.get("server"), "PromptServer", None)
    server = getattr(prompt_server, "instance", None)
    if server is None:
        return None
    if registered := getattr(server, "poi_explorer_bridge", None):
        _bridge = registered
        return registered

    import folder_paths
    import nodes
    import torch
    from comfy import model_management
    from comfy.sd1_clip import escape_important, token_weights, unescape_important

    version = sys.modules.get("comfyui_version")

    def reserved_free_bytes():
        if not torch.cuda.is_initialized():
            return 0
        return max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())

    runtime = Runtime(
        server=server,
        folders=folder_paths,
        node_classes=nodes.NODE_CLASS_MAPPINGS,
        interrupt_processing=nodes.interrupt_processing,
        active_models_count=lambda: len(model_management.current_loaded_models),
        reserved_free_bytes=reserved_free_bytes,
        embedding_segments=lambda text: (
            unescape_important(segment) for segment, _ in token_weights(escape_important(text), 1.0)
        ),
        comfy_version=getattr(version, "__version__", None),
        comfy_commit=getattr(version, "__commit__", None),
    )
    system_directory = getattr(folder_paths, "get_system_user_directory", None)
    cache_dir = system_directory("poi_explorer") if system_directory else os.path.join(
        folder_paths.get_user_directory(), "__poi_explorer"
    )
    _bridge = ExplorerBridge(runtime, os.path.join(cache_dir, "asset_hashes.sqlite3"))
    register_routes(_bridge)
    server.poi_explorer_bridge = _bridge
    return _bridge
