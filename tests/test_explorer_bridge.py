"""Contract tests for the Explorer bridge without importing ComfyUI.

Run from the repository root with `python -m unittest tests.test_explorer_bridge`.
Install aiohttp and jsonschema in the test environment to run all cases.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from enum import Enum
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "explorer_bridge_fixtures" / "v1"
PACKAGE = "_poi_explorer_tests"
spec = importlib.util.spec_from_file_location(PACKAGE, ROOT / "py" / "__init__.py")
package = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE] = package
spec.loader.exec_module(package)
assets = importlib.import_module(f"{PACKAGE}.explorer_assets")
bridge_module = importlib.import_module(f"{PACKAGE}.explorer_bridge")
explore_nodes = importlib.import_module(f"{PACKAGE}.explore_nodes")

try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
except ImportError:
    web = None

try:
    import jsonschema
except ImportError:
    jsonschema = None


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def validate_contract(name, data):
    schema = fixture("schema")
    schema["$ref"] = f"#/$defs/{name}"
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(data)


class Folders:
    def __init__(self, root):
        self.root = root
        for name in ("input", "output", "temp", "checkpoints", "embeddings"):
            (root / name).mkdir(exist_ok=True)
        self.folder_names_and_paths = {
            name: ([str(root / name)], {".safetensors"}) for name in ("checkpoints", "embeddings")
        }

    def get_public_user_directory(self, user):
        return str(self.root / "users" / user)

    def get_input_directory(self):
        return str(self.root / "input")

    def annotated_filepath(self, value):
        for kind in ("input", "output", "temp"):
            suffix = f" [{kind}]"
            if value.endswith(suffix):
                return value[:-len(suffix)], str(self.root / kind)
        return value, None

    def get_annotated_filepath(self, value):
        name, folder = self.annotated_filepath(value)
        return str(Path(folder or self.get_input_directory()) / name)

    def get_folder_paths(self, name):
        return self.folder_names_and_paths[name][0]

    def get_full_path(self, category, name):
        for root in self.get_folder_paths(category):
            # The runtime can resolve unsafe candidates; the bridge must independently fence them.
            path = Path(root) / name
            if os.path.isfile(path):
                return str(path)
        return None


class Queue:
    def __init__(self):
        self.mutex = threading.RLock()
        self.running = []
        self.pending = []
        self.flags = {}
        self.interrupted = []

    def get_current_queue(self):
        with self.mutex:
            return self.running.copy(), self.pending.copy()

    def delete_queue_item(self, predicate):
        with self.mutex:
            for item in self.pending:
                if predicate(item):
                    self.pending.remove(item)
                    return True
        return False

    def interrupt_if_running(self, prompt_id):
        with self.mutex:
            if any(item[1] == prompt_id for item in self.running):
                self.interrupted.append(prompt_id)
                return True
        return False

    def set_flag(self, name, value):
        self.flags[name] = value


class ReplaceManager:
    def __init__(self):
        self.rules = {"OldLoader": "LoadImage"}

    def apply_replacements(self, prompt):
        for node in prompt.values():
            node["class_type"] = self.rules.get(node["class_type"], node["class_type"])

    def as_dict(self):
        return self.rules


class Server:
    def __init__(self, folders):
        self.folders = folders
        self.user_manager = SimpleNamespace(get_request_user_filepath=self._user_path)
        self.node_replace_manager = ReplaceManager()
        self.prompt_queue = Queue()
        self.sockets = {}
        self.events = []

    def _user_path(self, request, filename):
        user = request.headers.get("comfy-user", "default")
        if user not in {"default", "second"}:
            raise KeyError(user)
        directory = Path(self.folders.get_public_user_directory(user))
        directory.mkdir(parents=True, exist_ok=True)
        return str(directory / filename)

    def send_sync(self, event, payload):
        self.events.append((event, payload))


class Plain:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"normal": ("STRING",)}}


class PureLoader(Plain):
    choices = ["existing.png"]

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": (cls.choices, {"image_upload": True})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        raise AssertionError("classification must never execute a fingerprint hook")


class MetadataOutput(Plain):
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"hidden": {"prompt": "PROMPT", "extra": "EXTRA_PNGINFO"}}


class Hidden(str, Enum):
    UNIQUE_ID = "UNIQUE_ID"
    AUTH = "AUTH_TOKEN_COMFY_ORG"
    DYNAMIC = "DYNPROMPT"


class _ComfyNodeInternal:
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        raise AssertionError("base placeholder")


class V3Plain(_ComfyNodeInternal):
    @classmethod
    def GET_SCHEMA(cls):
        return SimpleNamespace(hidden=[])


class V3Fingerprint(V3Plain):
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        raise AssertionError("classification must never execute a fingerprint hook")


def node(class_type, **inputs):
    return {"class_type": class_type, "inputs": inputs}


def queued(prompt_id, client_id, explorer=False, priority=0):
    return (priority, prompt_id, {}, {"client_id": client_id, "poi_explorer": explorer}, [], {})


class BridgeTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folders = Folders(self.root)
        self.server = Server(self.folders)
        self.classes = {
            "Plain": Plain,
            "LoadImage": PureLoader,
            "LoadImageMask": PureLoader,
            "LoadLatent": PureLoader,
            "CustomChange": PureLoader,
            "SaveImage": MetadataOutput,
            "PreviewImage": MetadataOutput,
            "MetadataOutput": MetadataOutput,
            "PoiExploreBarrier": explore_nodes.PoiExploreBarrier,
        }
        self.now = 0.0
        self.wall = 10_000
        self.models = 0
        self.bridge = self.make_bridge()
        self.path = self.server._user_path(SimpleNamespace(headers={}), bridge_module.WORKFLOW_FILENAME)

    def make_bridge(self):
        runtime = bridge_module.Runtime(
            server=self.server,
            folders=self.folders,
            node_classes=self.classes,
            interrupt_processing=lambda: self.server.prompt_queue.interrupted.append("fallback"),
            active_models_count=lambda: self.models,
            reserved_free_bytes=lambda: 123,
            comfy_version="0.45.0",
        )
        return bridge_module.ExplorerBridge(
            runtime, str(self.root / "cache" / "hashes.sqlite3"),
            monotonic=lambda: self.now, wall_time_ns=lambda: self.wall,
        )

    def write_asset(self, name, contents, mtime_ns=10_000):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        os.utime(path, ns=(mtime_ns, mtime_ns))
        return str(path)

    def test_workflow_serializes_competing_cas_and_reloads_default(self):
        self.assertEqual(self.bridge.read_workflow(self.path)["revision"], 0)
        payloads = [{"base_revision": 0, "api_prompt": {"1": node("Plain", index=i)}} for i in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(lambda data: self.bridge.sync_workflow(self.path, data), payloads))

        self.assertEqual(sorted(status for status, _ in responses), [200] + [409] * 7)
        winner = next(state for status, state in responses if status == 200)
        for status, state in responses:
            if status == 409:
                self.assertEqual(state["current_revision"], 1)
                self.assertEqual(state["api_prompt"], winner["api_prompt"])
                self.assertEqual(state["workflow_id"], winner["workflow_id"])
        self.assertEqual(len(self.server.events), 1)
        event, notice = self.server.events[0]
        self.assertEqual(event, "poi.explorer.workflow_updated")
        self.assertEqual(notice, {
            key: winner[key] for key in ("workflow_id", "revision", "updated_at", "boot_id")
        })

        persisted = json.loads(Path(self.path).read_text())
        self.assertEqual(set(persisted), {"workflow_id", "revision", "api_prompt", "ui_metadata", "updated_at"})
        restarted = self.make_bridge()
        self.assertIn(str(Path(self.path).resolve()), restarted.workflows._states)
        self.assertEqual(restarted.read_workflow(self.path)["revision"], 1)
        status, forced = restarted.sync_workflow(self.path, {
            "base_revision": 0, "force": True, "api_prompt": {}, "ui_metadata": {"workflow": {}},
        })
        self.assertEqual((status, forced["revision"], forced["workflow_id"]), (200, 2, winner["workflow_id"]))
        self.assertEqual(self.make_bridge().read_workflow(self.path), forced)
        self.assertCountEqual(Path(self.path).parent.iterdir(), [Path(self.path)])

    def test_failed_atomic_replace_preserves_previous_revision_and_cleans_temporary_file(self):
        status, before = self.bridge.sync_workflow(self.path, {"base_revision": 0, "api_prompt": {}})
        self.assertEqual(status, 200)
        with patch.object(bridge_module.os, "replace", side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(OSError, "disk failure"):
                self.bridge.sync_workflow(self.path, {
                    "base_revision": 1, "api_prompt": {"1": node("Plain", changed=True)},
                })
        self.assertEqual(self.bridge.read_workflow(self.path), before)
        self.assertEqual(self.make_bridge().read_workflow(self.path), before)
        self.assertEqual(len(self.server.events), 1)
        self.assertCountEqual(Path(self.path).parent.iterdir(), [Path(self.path)])

    def test_workflow_reloads_external_edits_before_reads_and_cas(self):
        path = Path(self.path)
        status, first = self.bridge.sync_workflow(self.path, {"base_revision": 0, "api_prompt": {}})
        self.assertEqual(status, 200)
        saved = json.loads(path.read_text())

        for revision in (6, 8):
            external = path.with_suffix(".tmp")
            external.write_text(json.dumps({**saved, "revision": revision}))
            os.utime(external, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
            external.replace(path)
            if revision == 6:
                self.assertEqual(self.bridge.read_workflow(self.path), {**first, "revision": 6})
        status, conflict = self.bridge.sync_workflow(self.path, {"base_revision": 6, "api_prompt": {}})
        self.assertEqual((status, conflict["current_revision"]), (409, 8))
        path.unlink()
        self.assertEqual(self.bridge.read_workflow(self.path)["revision"], 0)

    def test_corrupt_workflow_keeps_last_good_state_or_starts_empty(self):
        path = Path(self.path)
        _, saved = self.bridge.sync_workflow(self.path, {"base_revision": 0, "api_prompt": {}})
        self.assertEqual(self.bridge.read_workflow(self.path), saved)
        for invalid in ("{", "[]", '{"revision": "invalid"}', '{"revision": 1}'):
            with self.subTest(invalid=invalid), self.assertLogs(bridge_module.__name__, level="WARNING"):
                path.write_text(invalid)
                self.assertEqual(self.bridge.read_workflow(self.path), saved)
                self.assertEqual(self.make_bridge().read_workflow(self.path)["revision"], 0)

    async def test_fingerprints_replacement_reachability_and_cache_without_event_loop_io(self):
        old = self.write_asset("input/portrait.png", b"input")
        output = self.write_asset("output/preview.png", b"output")
        temp = self.write_asset("temp/temporary.png", b"temp")
        checkpoint = self.write_asset("checkpoints/model.safetensors", b"model")
        embedding = self.write_asset("embeddings/deep/portrait.safetensors", b"embedding")
        weighted = self.write_asset("embeddings/deep/sub/weighted.pt", b"weighted")
        tagged = self.write_asset("embeddings/deep/tagged.bin", b"tagged")
        trailing = self.write_asset("embeddings/last.safetensors", b"last")
        self.write_asset("embeddings/fake.safetensors", b"no boundary")
        self.write_asset("escape.bin", b"outside")
        unreachable = self.write_asset("input/unreachable.png", b"pruned")
        (self.root / "embeddings" / "deep" / "loop").symlink_to(
            self.root / "embeddings", target_is_directory=True
        )
        prompt = {
            "1": node("OldLoader", image="portrait.png [input]"),
            "2": node("PreviewImage", images=["1", 0], values=[
                "preview.png [output]", "temporary.png [temp]", "model.safetensors",
                "embedding:portrait, with (embedding:sub/weighted:1.2) embedding:tagged[after]",
                "text embedding:last<after>", "xembedding:fake",
                "A long text prompt " + "scene description " * 40,
                "../escape.bin [input]", "../escape.bin [output]", "../escape.bin [temp]",
                "../escape.bin", "embedding:../escape.bin",
                str(self.root / "escape.bin"),
            ]),
            "3": node("Plain", image="unreachable.png [input]"),
        }
        loop_thread = threading.get_ident()
        original = self.bridge.asset_cache._digest
        threads = []

        def track(file):
            threads.append(threading.get_ident())
            return original(file)

        with patch.object(self.bridge.asset_cache, "_digest", side_effect=track) as digest:
            response = await self.bridge.fingerprint(prompt, None, False)
            self.assertEqual(digest.call_count, 8)
            second = await self.bridge.fingerprint(prompt, ["2"], False)
            self.assertEqual(second, response)
            self.assertEqual(digest.call_count, 8)
            self.assertTrue(all(thread != loop_thread for thread in threads))
            self.write_asset("input/portrait.png", b"newer", mtime_ns=20_000)
            edited = await self.bridge.fingerprint(prompt, None, False)
            self.assertEqual(digest.call_count, 9)

        self.assertEqual(prompt["1"]["class_type"], "OldLoader")
        self.assertEqual(response["replaced_prompt"]["1"]["class_type"], "LoadImage")
        self.assertEqual(set(response["nodes"]), {"1", "2"})
        alternate_target = await self.bridge.fingerprint(prompt, ["3"], False)
        self.assertEqual(set(alternate_target["assets"]), {unreachable})
        self.assertEqual(alternate_target["nodes"], {
            "3": {"cacheable": True, "id_sensitive": False, "reason": "ok"}
        })
        self.assertEqual(await self.bridge.fingerprint(prompt, [], False), {
            **response,
            "env_pin_parts": {**response["env_pin_parts"], "node_schemas": {}},
            "nodes": {}, "assets": {},
        })
        self.assertEqual(set(response["assets"]), {old, output, temp, checkpoint, embedding, weighted, tagged, trailing})
        self.assertEqual(response["assets"][old], hashlib.sha256(b"input").hexdigest())
        self.assertEqual(edited["assets"][old], hashlib.sha256(b"newer").hexdigest())
        with closing(sqlite3.connect(self.bridge.asset_cache.database)) as connection:
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone(), ("wal",))
            self.assertEqual(connection.execute("SELECT count(*) FROM asset_hashes").fetchone(), (9,))

    async def test_hashes_symlinked_files_and_rejects_traversal_and_nonregular_files(self):
        model = self.write_asset("shared/model.bin", b"model")
        embedding = self.write_asset("shared/token.bin", b"token")
        self.write_asset("input/hidden.bin", b"input alias")
        checkpoint_link = self.root / "checkpoints" / "model.safetensors"
        embedding_link = self.root / "embeddings" / "token.safetensors"
        checkpoint_link.symlink_to(model)
        embedding_link.symlink_to(embedding)
        (self.root / "input" / "broken.bin").symlink_to(self.root / "missing")
        (self.root / "input" / "directory.bin").mkdir()
        if hasattr(os, "mkfifo"):
            os.mkfifo(self.root / "input" / "pipe.bin")
        prompt = {"1": node("Plain", values=[
            "model.safetensors", "text embedding:token",
            "../shared/model.bin", "embedding:../shared/token.bin",
            "../input/hidden.bin", "broken.bin", "directory.bin", "pipe.bin",
        ])}
        before = await self.bridge.fingerprint(prompt, None, False)
        self.assertEqual(before["assets"], {
            str(checkpoint_link): hashlib.sha256(b"model").hexdigest(),
            str(embedding_link): hashlib.sha256(b"token").hexdigest(),
        })
        self.write_asset("shared/model.bin", b"edited", mtime_ns=20_000)
        self.write_asset("shared/token.bin", b"other!", mtime_ns=20_000)
        changed = await self.bridge.fingerprint(prompt, None, False)
        self.assertTrue(changed["comfy_cache_stale"])
        self.assertEqual(changed["assets"], {
            str(checkpoint_link): hashlib.sha256(b"edited").hexdigest(),
            str(embedding_link): hashlib.sha256(b"other!").hexdigest(),
        })

    async def test_prompt_text_invalid_filename_einval_is_ignored_while_permission_error_surfaces(self):
        import errno as errno_mod

        model = self.write_asset("checkpoints/valid.safetensors", b"weights")
        real_stat = os.stat
        einval_hits = 0

        def _windows_like_stat(path, *args, **kwargs):
            nonlocal einval_hits
            text = os.fspath(path)
            if any(ch in text for ch in '<>"?*|'):
                einval_hits += 1
                raise OSError(errno_mod.EINVAL, "The filename syntax is incorrect", text)
            return real_stat(path, *args, **kwargs)

        prompt = {
            "1": node(
                "Plain",
                ckpt="valid.safetensors",
                text='a cat <lora:foo:0.8> "quoted" | star*',
            )
        }
        with patch.object(assets.os, "stat", side_effect=_windows_like_stat):
            result = await self.bridge.fingerprint(prompt, None, False)
        self.assertGreater(einval_hits, 0)
        self.assertEqual(result["assets"], {model: hashlib.sha256(b"weights").hexdigest()})

        locked = self.write_asset("input/locked.png", b"secret")

        def _denied_stat(path, *args, **kwargs):
            if os.fspath(path) == locked:
                raise PermissionError(errno_mod.EACCES, "Permission denied", path)
            return real_stat(path, *args, **kwargs)

        with patch.object(assets.os, "stat", side_effect=_denied_stat):
            with self.assertRaises(PermissionError):
                await self.bridge.fingerprint({"1": node("Plain", image="locked.png")}, None, False)

    async def test_asset_hash_cache_migrates_and_rehashes_same_size_same_mtime_replacements(self):
        path = Path(self.write_asset("checkpoints/model.safetensors", b"old"))
        database = Path(self.bridge.asset_cache.database)
        database.parent.mkdir()
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("""
                CREATE TABLE asset_hashes (
                    abs_path TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
                    sha256 TEXT NOT NULL, PRIMARY KEY (abs_path, size, mtime_ns)
                )
            """)
            connection.execute("INSERT INTO asset_hashes VALUES (?, ?, ?, ?)", (str(path), 3, 10_000, "legacy"))

        prompt = {"1": node("Plain", path=path.name)}
        before = await self.bridge.fingerprint(prompt, None, False)
        self.assertEqual(before["assets"][str(path)], hashlib.sha256(b"old").hexdigest())
        replacement = Path(self.write_asset("checkpoints/replacement.safetensors", b"new"))
        replacement.replace(path)
        changed = await self.bridge.fingerprint(prompt, None, False)
        self.assertEqual(changed["assets"][str(path)], hashlib.sha256(b"new").hexdigest())
        path.write_bytes(b"NEW")
        os.utime(path, ns=(10_000, 10_000))
        edited = await self.bridge.fingerprint(prompt, None, False)
        self.assertEqual(edited["assets"][str(path)], hashlib.sha256(b"NEW").hexdigest())
        with closing(sqlite3.connect(database)) as connection:
            self.assertEqual(connection.execute("SELECT abs_path FROM asset_hashes").fetchall(), [(str(path),)])

    async def test_environment_pins_ignore_combo_list_changes_but_reflect_schema_and_rules(self):
        class Loader(PureLoader):
            RETURN_TYPES = ("IMAGE",)

        self.classes["LoadImage"] = Loader
        data = {"1": node("LoadImage", image="old.png")}
        before = await self.bridge.fingerprint(data, None, False)
        Loader.choices = ["new_asset.png", "old.png"]
        unrelated = await self.bridge.fingerprint(data, None, False)
        self.assertEqual(before["env_pin_parts"], unrelated["env_pin_parts"])
        Loader.RETURN_TYPES = ("IMAGE", "MASK")
        self.server.node_replace_manager.rules["Deprecated"] = "Plain"
        changed = await self.bridge.fingerprint(data, None, False)
        self.assertNotEqual(before["env_pin_parts"]["node_schemas"], changed["env_pin_parts"]["node_schemas"])
        self.assertNotEqual(before["env_pin_parts"]["replacement_rules_sha256"],
                            changed["env_pin_parts"]["replacement_rules_sha256"])

    async def test_stale_digest_survives_repeated_probes_until_barrier(self):
        path = self.write_asset("input/model.bin", b"old")
        prompt = {"1": node("Plain", asset="model.bin")}
        before = await self.bridge.fingerprint(prompt, None, False)
        self.assertFalse(before["comfy_cache_stale"])
        self.write_asset("input/model.bin", b"new", mtime_ns=20_000)
        for _ in range(2):
            self.assertTrue((await self.bridge.fingerprint(prompt, None, False))["comfy_cache_stale"])

        self.wall = 21_000
        with patch.object(bridge_module, "_bridge", self.bridge):
            explore_nodes.PoiExploreBarrier().flush()
        repaired = await self.bridge.fingerprint(prompt, None, False)
        self.assertFalse(repaired["comfy_cache_stale"])
        self.assertEqual(self.bridge.last_flush_wall_time_ns, 21_000)
        self.assertEqual(self.bridge.loaded_asset_digests[path], repaired["assets"][path])

        self.models = 1
        self.write_asset("input/first-seen.bin", b"first", mtime_ns=24_000)
        prompt["1"]["inputs"]["second_asset"] = "first-seen.bin"
        self.assertTrue((await self.bridge.fingerprint(prompt, None, False))["comfy_cache_stale"])
        self.wall = 25_000
        self.assertFalse((await self.bridge.fingerprint(prompt, None, True))["comfy_cache_stale"])
        self.assertFalse((await self.bridge.fingerprint(prompt, None, False))["comfy_cache_stale"])

    async def test_pure_file_loaders_hash_uploads_without_invalidating_comfy_cache(self):
        checkpoint = self.write_asset("checkpoints/model.safetensors", b"old")
        prompt = {"1": node("Plain", checkpoint="model.safetensors")}
        self.models = 1
        await self.bridge.fingerprint(prompt, None, False)

        image = self.write_asset("input/upload.png", b"upload", mtime_ns=20_000)
        prompt["2"] = node("LoadImage", image="upload.png")
        fresh = await self.bridge.fingerprint(prompt, None, False)
        self.assertEqual(fresh["assets"][image], hashlib.sha256(b"upload").hexdigest())
        self.assertFalse(fresh["comfy_cache_stale"])
        self.write_asset("input/upload.png", b"edited", mtime_ns=20_000)
        edited = await self.bridge.fingerprint(prompt, None, False)
        self.assertNotEqual(edited["assets"][image], fresh["assets"][image])
        self.assertFalse(edited["comfy_cache_stale"])

        prompt["3"] = node("Plain", image="upload.png")
        self.assertTrue((await self.bridge.fingerprint(prompt, None, False))["comfy_cache_stale"])
        del prompt["3"]
        self.write_asset("checkpoints/model.safetensors", b"new", mtime_ns=20_000)
        modified = await self.bridge.fingerprint(prompt, None, False)
        self.assertNotEqual(modified["assets"][checkpoint], fresh["assets"][checkpoint])
        self.assertTrue(modified["comfy_cache_stale"])

    def test_deadman_targets_only_disconnected_explorer_prompts_and_expires_idle_session(self):
        queue = self.server.prompt_queue
        orphan = "poi-explorer-disconnected"
        connected = "legacy-flagged"
        idle = "poi-explorer-idle"
        queue.pending = [
            queued("second", orphan, priority=2),
            queued("native", "native-client", priority=1),
            queued("first", orphan),
            queued("connected", connected, explorer=True, priority=3),
            queued("native-same-client", connected, priority=4),
        ]
        queue.running = [queued("running-native", "native-client")]
        self.server.sockets.update({connected: object(), idle: object()})
        self.bridge.monitor_once()
        self.server.sockets.pop(idle)
        self.bridge.monitor_once()
        self.now = 15.0
        self.bridge.monitor_once()
        self.assertEqual(len(queue.pending), 5)
        self.assertEqual(queue.flags, {})

        self.now = 15.1
        self.bridge.monitor_once()
        self.assertEqual([item[1] for item in queue.pending], ["native", "connected", "native-same-client"])
        self.assertEqual(queue.interrupted, [])
        self.assertEqual(queue.flags, {})
        state = self.bridge.runtime_state()
        self.assertTrue(state["native_running"])
        self.assertEqual(state["queue_running_ids"], ["running-native"])
        self.assertEqual(state["queue_pending_ids"], ["native", "connected", "native-same-client"])
        self.assertEqual(state["explorer_clients"], [connected])
        self.assertEqual(state["torch_reserved_free_bytes"], 123)

        queue.running = [queued("orphan-running", connected, explorer=True)]
        self.server.sockets.pop(connected)
        self.bridge.monitor_once()
        self.now = 29.9
        self.bridge.monitor_once()
        self.assertEqual(queue.interrupted, [])
        self.now = 31
        self.bridge.monitor_once()
        self.assertEqual(queue.interrupted, ["orphan-running"])
        self.assertEqual(queue.flags, {"unload_models": True, "free_memory": True})
        self.assertFalse(self.bridge.runtime_state()["native_running"])
        self.assertEqual([item[1] for item in queue.pending], ["native", "native-same-client"])

    def test_deadman_idle_expiry_has_no_queue_side_effects(self):
        queue = self.server.prompt_queue
        idle = "poi-explorer-idle"
        for running in ([], [queued("native", "native-client")]):
            with self.subTest(running=running):
                queue.running = running
                self.server.sockets[idle] = object()
                self.bridge.monitor_once()
                self.server.sockets.pop(idle)
                self.bridge.monitor_once()
                self.now += 16
                self.bridge.monitor_once()
                self.assertEqual(queue.running, running)
                self.assertEqual(queue.flags, {})
                self.assertEqual(queue.interrupted, [])
                self.assertNotIn(idle, self.bridge.runtime_state()["explorer_clients"])

    def test_deadman_reconnect_resets_grace_period(self):
        client = "poi-explorer-client"
        queue = self.server.prompt_queue
        queue.pending = [queued("pending", client)]
        self.bridge.monitor_once()
        self.now = 10.0
        self.server.sockets[client] = object()
        self.bridge.monitor_once()
        self.now = 14.0
        self.server.sockets.clear()
        self.bridge.monitor_once()
        self.now = 24.0
        self.bridge.monitor_once()
        self.assertEqual(len(queue.pending), 1)
        self.now = 30.0
        self.bridge.monitor_once()
        self.assertEqual(queue.pending, [])

    @unittest.skipUnless(web, "aiohttp is available in the ComfyUI runtime")
    async def test_aiohttp_routes_validation_and_independent_user_cas(self):
        self.server.app = web.Application()
        self.server.routes = web.RouteTableDef()
        bridge_module.register_routes(self.bridge)
        self.server.app.add_routes(self.server.routes)
        workflow = "/poi/explorer/workflow"
        fingerprint = "/poi/explorer/fingerprint"
        async with TestClient(TestServer(self.server.app)) as client:
            invalid = [
                [], {"base_revision": True, "api_prompt": {}}, {"base_revision": 0, "api_prompt": []},
                {"base_revision": 0, "api_prompt": {}, "force": 1},
                *({"base_revision": 0, "api_prompt": {"1": invalid_node}}
                  for invalid_node in ([], {}, {"class_type": 1, "inputs": {}},
                                       {"class_type": "Plain", "inputs": []})),
            ]
            for payload in invalid:
                self.assertEqual((await client.post(workflow, json=payload)).status, 400)

            default = await (await client.get(workflow)).json()
            self.assertEqual(default["revision"], 0)
            forbidden = await client.get(workflow, headers={"comfy-user": "unknown"})
            self.assertEqual(forbidden.status, 403)
            self.assertEqual((await forbidden.json())["error"], "unknown_user")

            data = {"base_revision": 0, "api_prompt": fixture("barrier_prompt")}
            first, second = await asyncio.gather(client.post(workflow, json=data),
                                                 client.post(workflow, json=data))
            by_status = {response.status: await response.json() for response in (first, second)}
            self.assertEqual(set(by_status), {200, 409})
            self.assertEqual(by_status[409]["error"], "revision_conflict")
            self.assertEqual(by_status[200]["api_prompt"], by_status[409]["api_prompt"])

            other = await client.post(workflow, json=data, headers={"comfy-user": "second"})
            self.assertEqual(other.status, 200)
            self.assertNotEqual(by_status[200]["workflow_id"], (await other.json())["workflow_id"])
            force = await client.post(workflow, json={**data, "force": True})
            self.assertEqual((await force.json())["revision"], 2)

            self.assertEqual((await client.post(fingerprint, json={"prompt": {"1": []}})).status, 400)
            result = await client.post(fingerprint, json=fixture("fingerprint_request"))
            self.assertEqual(result.status, 200)
            fingerprint_data = await result.json()
            self.assertEqual(set(fingerprint_data["nodes"]), {"1", "2"})
            runtime = await (await client.get("/poi/explorer/runtime_state")).json()
            self.assertEqual(runtime["boot_id"], self.bridge.boot_id)
            if jsonschema:
                for name, body in (
                    ("workflow_get", default), ("workflow_post_ok", by_status[200]),
                    ("workflow_post_409", by_status[409]), ("fingerprint_response", fingerprint_data),
                    ("runtime_state_response", runtime),
                ):
                    validate_contract(name, body)

    @unittest.skipUnless(web, "aiohttp is available in the ComfyUI runtime")
    async def test_routes_return_json_when_storage_or_node_introspection_fails(self):
        self.server.app = web.Application()
        self.server.routes = web.RouteTableDef()
        bridge_module.register_routes(self.bridge)
        self.server.app.add_routes(self.server.routes)
        workflow = "/poi/explorer/workflow"
        fingerprint = "/poi/explorer/fingerprint"
        path = self.write_asset("checkpoints/model.safetensors", b"model")
        digest_file = self.bridge.asset_cache._digest

        def modify_during_hash(file):
            digest = digest_file(file)
            with open(path, "ab") as changed:
                changed.write(b"!")
            return digest

        async with TestClient(TestServer(self.server.app)) as client:
            async def assert_error(response, error):
                self.assertEqual(response.status, 500)
                self.assertEqual(await response.json(), self.bridge._response(error=error))

            with self.assertLogs(bridge_module.__name__, level="ERROR"):
                with patch.object(bridge_module.os, "replace", side_effect=OSError("disk failure")):
                    await assert_error(
                        await client.post(workflow, json={"base_revision": 0, "api_prompt": {}}),
                        "workflow_write_failed",
                    )

                for cls, hook in ((Plain, "INPUT_TYPES"), (V3Plain, "GET_SCHEMA")):
                    self.classes["Broken"] = cls
                    with self.subTest(hook=hook), patch.object(cls, hook, side_effect=RuntimeError("broken")):
                        await assert_error(
                            await client.post(fingerprint, json={"prompt": {"1": node("Broken")}}),
                            "fingerprint_failed",
                        )

                with patch.object(self.bridge.asset_cache, "_digest", side_effect=modify_during_hash) as digest:
                    await assert_error(
                        await client.post(fingerprint, json={"prompt": {"1": node("Plain", asset="model.safetensors")}}),
                        "fingerprint_failed",
                    )
                    self.assertEqual(digest.call_count, 3)


class ClassificationTests(unittest.TestCase):
    def test_v1_v3_cache_classification(self):
        class Unique(Plain):
            INPUT_TYPES = classmethod(lambda cls: {"hidden": {"id": ("UNIQUE_ID",)}})

        class Execution(Plain):
            INPUT_TYPES = classmethod(lambda cls: {"hidden": {"execution": "EXECUTION_LIST"}})

        class V3Inherited(V3Fingerprint):
            pass

        class V3Flags(V3Plain):
            @classmethod
            def GET_SCHEMA(cls):
                return SimpleNamespace(hidden=[Hidden.UNIQUE_ID], not_idempotent=True)

        class V3Hidden(V3Plain):
            @classmethod
            def GET_SCHEMA(cls):
                return SimpleNamespace(hidden=[Hidden.UNIQUE_ID, Hidden.AUTH, Hidden.DYNAMIC])

        class V3Expander(V3Plain):
            @classmethod
            def GET_SCHEMA(cls):
                return SimpleNamespace(hidden=[], enable_expand=True)

        class V1Expander(Plain):
            HAS_SUBGRAPH = True

        examples = [
            ("Unknown", None, False, False, "unknown_node_class"),
            ("Plain", Plain, True, False, "ok"),
            ("Custom", PureLoader, False, False, "custom_is_changed"),
            ("V3Plain", V3Plain, True, False, "ok"),
            ("V3Fingerprint", V3Fingerprint, False, False, "custom_is_changed"),
            ("V3Inherited", V3Inherited, False, False, "custom_is_changed"),
            ("V3Flags", V3Flags, False, True, "not_idempotent"),
            ("V3Hidden", V3Hidden, False, True, "hidden_runtime_input"),
            ("V3Expander", V3Expander, False, False, "dynamic_subgraph"),
            ("V1Expander", V1Expander, True, False, "ok"),
            ("Unique", Unique, True, True, "ok"),
            ("Execution", Execution, False, True, "hidden_runtime_input"),
            ("Metadata", MetadataOutput, True, True, "hidden_prompt_metadata"),
            ("Barrier", explore_nodes.PoiExploreBarrier, False, True, "not_idempotent"),
        ]
        examples.extend((name, PureLoader, True, False, "ok") for name in ("LoadImage", "LoadImageMask", "LoadLatent"))
        examples.extend((name, MetadataOutput, True, False, "ok") for name in ("SaveImage", "PreviewImage"))
        for name, cls, cacheable, id_sensitive, reason in examples:
            with self.subTest(name=name):
                actual = bridge_module.classify_node(name, {name: cls})
                self.assertEqual(actual, {"cacheable": cacheable, "id_sensitive": id_sensitive, "reason": reason})


class NodesAndFixturesTests(unittest.TestCase):
    def test_explorer_number_widgets_declare_bounds_and_precision(self):
        float_input = explore_nodes.PoiExploreFloat.INPUT_TYPES()["required"]
        int_input = explore_nodes.PoiExploreInt.INPUT_TYPES()["required"]
        for name in ("value", "min_value", "max_value", "step"):
            with self.subTest(name=name):
                float_type, float_options = float_input[name]
                int_type, int_options = int_input[name]
                self.assertEqual((float_type, int_type), ("FLOAT", "INT"))
                self.assertEqual(float_options["min"], 0.0 if name == "step" else -1e9)
                self.assertEqual(float_options["max"], 1e9)
                self.assertEqual(float_options["step"], 0.0001 if name == "step" else 0.001)
                self.assertIs(float_options["round"], False)
                self.assertEqual(int_options["min"], 1 if name == "step" else -(2**53 - 1))
                self.assertEqual(int_options["max"], 2**53 - 1)
                self.assertEqual(int_options["step"], 1)
        self.assertEqual(float_input["step"][1]["default"], 0.01)

    def test_pass_through_nodes(self):
        seed = 9007199254740993
        nodes = [
            (explore_nodes.PoiExploreFloat, {
                "value": 3.25, "label": "scale", "min_value": 0.0, "max_value": 1.0,
                "step": 0.1, "scale": "log", "enabled": False,
            }, 3.25, "FLOAT"),
            (explore_nodes.PoiExploreInt, {
                "value": 20, "label": "steps", "min_value": 0, "max_value": 10,
                "step": 4, "enabled": False,
            }, 20, "INT"),
            (explore_nodes.PoiExploreString, {
                "value": "text", "label": "prompt", "choices_json": "invalid JSON", "enabled": False,
            }, "text", "STRING"),
            (explore_nodes.PoiExploreCombo, {
                "value": "euler", "label": "sampler", "choices_json": "[]", "enabled": True,
            }, "euler", "*"),
            (explore_nodes.PoiExploreSeed, {
                "value": str(seed), "label": "seed", "min_value": "0",
                "max_value": "18446744073709551615", "enabled": True,
            }, seed, "INT"),
        ]
        for cls, inputs, expected, output_type in nodes:
            with self.subTest(node=cls.__name__):
                self.assertEqual(cls.CATEGORY, "poi/explore")
                self.assertEqual(cls.RETURN_TYPES, (output_type,))
                self.assertEqual(set(cls.INPUT_TYPES()["required"]), set(inputs))
                self.assertEqual(getattr(cls(), cls.FUNCTION)(**inputs), (expected,))
        self.assertFalse(explore_nodes.PoiExploreCombo.RETURN_TYPES[0] != ["euler"])

    def test_seed_requires_exact_non_negative_decimal_string(self):
        seed = explore_nodes.PoiExploreSeed()
        for invalid in ("", "-1", "1.0", "1e2", " 8", "+8", "1_000", 9, False):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "decimal integer string"):
                seed.passthrough(invalid, "", "0", "18446744073709551615", True)
        self.assertEqual(seed.passthrough("18446744073709551615", "", "0", "0", True), (2**64 - 1,))

    def test_barrier_marks_flush_each_execution(self):
        cls = explore_nodes.PoiExploreBarrier
        self.assertIs(cls.OUTPUT_NODE, True)
        self.assertIs(cls.NOT_IDEMPOTENT, True)
        self.assertEqual(cls.RETURN_TYPES, ())
        self.assertNotEqual(cls.IS_CHANGED(), cls.IS_CHANGED())
        with patch.object(explore_nodes, "mark_flushed") as flush:
            self.assertEqual(cls().flush(), {"ui": {"flushed": [True]}})
        flush.assert_called_once_with()

    @unittest.skipUnless(jsonschema, "jsonschema is needed to validate the versioned wire fixtures")
    def test_all_versioned_fixtures_match_the_contract_schema(self):
        names = {
            "workflow_get", "workflow_post_ok", "workflow_post_409", "fingerprint_request",
            "fingerprint_response", "runtime_state_response", "barrier_prompt",
        }
        schema = fixture("schema")
        jsonschema.Draft202012Validator.check_schema(schema)
        self.assertEqual({path.stem for path in FIXTURES.glob("*.json")} - {"schema"}, names)
        for name in sorted(names):
            with self.subTest(fixture=name):
                validate_contract(name, fixture(name))


class PackageImportTest(unittest.TestCase):
    def _load_package(self, extra_modules: dict[str, object]):
        pkg_name = f"_poi_pkg_import_test_{id(extra_modules)}"
        stub_torch = SimpleNamespace(
            Tensor=object, nn=SimpleNamespace(functional=SimpleNamespace())
        )
        stub_tv_transforms = SimpleNamespace(ToPILImage=object, ToTensor=object)
        stub_tv = SimpleNamespace(transforms=stub_tv_transforms)
        stub_pil_image = SimpleNamespace(Image=object)
        stub_pil = SimpleNamespace(Image=stub_pil_image)
        injected: dict[str, object] = {
            "torch": stub_torch,
            "torch.nn": stub_torch.nn,
            "torch.nn.functional": stub_torch.nn.functional,
            "torchvision": stub_tv,
            "torchvision.transforms": stub_tv_transforms,
            "PIL": stub_pil,
            "PIL.Image": stub_pil_image,
            **extra_modules,
        }
        spec = importlib.util.spec_from_file_location(
            pkg_name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, injected):
            sys.modules[pkg_name] = module
            try:
                spec.loader.exec_module(module)
            finally:
                for key in list(sys.modules):
                    if key == pkg_name or key.startswith(f"{pkg_name}."):
                        sys.modules.pop(key, None)
        return module

    def test_missing_distmap_skips_paste_without_blocking_explorer_nodes(self):
        with self.assertLogs(level="WARNING") as logs:
            module = self._load_package({"distmap": None})
        self.assertNotIn("Paste", module.NODE_CLASS_MAPPINGS)
        self.assertNotIn("Paste", module.NODE_DISPLAY_NAME_MAPPINGS)
        for expected in (
            "Crop",
            "Resize",
            "PoiExploreFloat",
            "PoiExploreInt",
            "PoiExploreString",
            "PoiExploreCombo",
            "PoiExploreSeed",
            "PoiExploreBarrier",
        ):
            self.assertIn(expected, module.NODE_CLASS_MAPPINGS)
            self.assertIn(expected, module.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertTrue(any("torch-distmap" in msg for msg in logs.output))

    def test_present_distmap_registers_paste(self):
        stub_distmap = SimpleNamespace(euclidean_distance_transform=object())
        module = self._load_package({"distmap": stub_distmap})
        self.assertIn("Paste", module.NODE_CLASS_MAPPINGS)
        self.assertIn("Paste", module.NODE_DISPLAY_NAME_MAPPINGS)


if __name__ == "__main__":
    unittest.main()
