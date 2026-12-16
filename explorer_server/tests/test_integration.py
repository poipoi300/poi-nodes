import asyncio
import io
import json
import os
import sqlite3
import tempfile
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from jsonschema import Draft202012Validator
from PIL import Image

from explorer_server.cache import Cache, Json
from explorer_server.comfy_client import ComfyClient, State
from explorer_server.engine import Engine, Workflow
from explorer_server.gpu_coordinator import MIB, GPUCoordinator, Memory
from explorer_server.media_index_client import MediaIndex
from explorer_server.server import CAPABILITIES, ViewerServer

BRIDGE = Path(__file__).parent / "fixtures" / "bridge"
WIRE = Path(__file__).parent / "fixtures" / "wire"


def bridge(name):
    return json.loads((BRIDGE / f"{name}.json").read_text())


def wire(name):
    return json.loads((WIRE / f"{name}.json").read_text())


def validate(payload, name):
    schema = bridge("schema")
    Draft202012Validator(schema | {"$ref": f"#/$defs/{name}"}).validate(payload)


class ComfyStub:
    def __init__(self, database: Path):
        self.database = database
        self.sockets: dict[str, web.WebSocketResponse] = {}
        self.connections: asyncio.Queue[str] = asyncio.Queue()
        self.calls: list[tuple[str, Json]] = []
        self.jobs: dict[str, Json] = {}
        self.history: dict[str, Json] = {}
        self.behaviors: deque[str] = deque()
        self.prompt_paused = asyncio.Event()
        self.resume_prompt = asyncio.Event()
        self.stale = False
        self.loaded = 0
        self.pending: list[str] = []
        self.on_free: Callable[[Json], None] | None = None
        self.inputs = {
            "image": ["STRING"],
            "size": ["INT", {"min": 1, "max": 64, "step": 1}],
        }
        self.prompt = bridge("fingerprint_request")["prompt"]
        self.prompt["1"]["inputs"]["size"] = 8
        self.schemas = {
            "LoadImage": {"input": {"required": self.inputs}},
            "PreviewImage": {
                "input": {"required": {"images": ["IMAGE"]}},
                "output_node": True,
            },
            "PoiExploreBarrier": {
                "input": {"optional": {"token": ["STRING"]}},
                "output_node": True,
            },
        }

    def app(self):
        app = web.Application()
        app.add_routes(
            [
                web.get("/ws", self.ws),
                web.get("/object_info", self.object_info),
                web.get("/view", self.image),
                web.get("/poi/explorer/workflow", self.workflow),
                web.get("/poi/explorer/runtime_state", self.runtime),
                web.post("/poi/explorer/fingerprint", self.fingerprint),
                web.post("/free", self.free),
                web.post("/prompt", self.prompt_post),
                web.get("/api/jobs/{id}", self.job),
                web.get("/history/{id}", self.get_history),
                web.post("/api/jobs/cancel", self.cancel),
            ]
        )
        return app

    async def ws(self, request):
        ident = request.query["clientId"]
        assert ident.startswith("poi-explorer-") and str(UUID(ident[13:])) == ident[13:]
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        self.sockets[ident] = socket
        self.connections.put_nowait(ident)
        async for _ in socket:
            pass
        return socket

    async def object_info(self, request):
        return web.json_response(self.schemas)

    async def workflow(self, request):
        response = bridge("workflow_get") | {"api_prompt": self.prompt}
        validate(response, "workflow_get")
        return web.json_response(response)

    async def runtime(self, request):
        response = bridge("runtime_state_response") | {
            "active_models_count": self.loaded,
            "queue_pending_ids": self.pending,
            "torch_reserved_free_bytes": 0,
        }
        validate(response, "runtime_state_response")
        return web.json_response(response)

    async def fingerprint(self, request):
        args = await request.json()
        validate(args, "fingerprint_request")
        self.calls.append(("fingerprint", args))
        result = bridge("fingerprint_response") | {
            "replaced_prompt": args["prompt"],
            "comfy_cache_stale": self.stale,
        }
        validate(result, "fingerprint_response")
        return web.json_response(result)

    async def prompt_post(self, request):
        request_data = await request.json()
        prompt_id = request_data["prompt_id"]
        assert str(UUID(prompt_id)) == prompt_id
        assert request_data["client_id"] in self.sockets
        with sqlite3.connect(self.database) as db:
            state = db.execute(
                "SELECT state FROM prompts WHERE prompt_id=?", (prompt_id,)
            ).fetchone()
        assert state == ("SUBMITTING",)
        self.calls.append(("prompt", request_data))
        prompt = request_data["prompt"]
        if prompt["1"]["class_type"] == "PoiExploreBarrier":
            validate(prompt, "barrier_prompt")
            outputs: Json = {"1": {"flushed": [True]}}
            behavior = "success"
            self.loaded = 0
            self.stale = False
        else:
            outputs = {
                "2": {
                    "images": [
                        {
                            "filename": "output.png",
                            "subfolder": "",
                            "type": "temp",
                            "size": prompt["1"]["inputs"].get("size", 8),
                        }
                    ]
                }
            }
            behavior = self.behaviors.popleft() if self.behaviors else "success"
        if behavior == "paused":
            self.prompt_paused.set()
            await self.resume_prompt.wait()
        if behavior == "limbo":
            return web.json_response({"error": "Lost response"}, status=503)
        if behavior == "missing":
            outputs = {}
        self.history[prompt_id] = {
            "status": {"completed": behavior not in {"incomplete", "oom"}},
            "outputs": outputs,
        }
        if behavior == "oom":
            self.history[prompt_id]["status"]["messages"] = [
                [
                    "execution_error",
                    {
                        "exception_type": "OutOfMemoryError",
                        "exception_message": "CUDA out of memory",
                    },
                ]
            ]
        self.jobs[prompt_id] = {"status": "completed"}
        return web.json_response({"prompt_id": prompt_id})

    async def job(self, request):
        job = self.jobs.get(request.match_info["id"])
        return web.json_response(job or {}, status=200 if job else 404)

    async def get_history(self, request):
        prompt_id = request.match_info["id"]
        entry = self.history.get(prompt_id)
        return web.json_response({prompt_id: entry} if entry else {})

    async def cancel(self, request):
        data = await request.json()
        self.calls.append(("cancel", data))
        for prompt_id in data["job_ids"]:
            self.jobs.pop(prompt_id, None)
        return web.json_response({})

    async def free(self, request):
        payload = await request.json()
        self.calls.append(("free", payload))
        if self.on_free is not None:
            self.on_free(payload)
        return web.json_response({})

    async def image(self, request):
        binary = io.BytesIO()
        Image.new("RGB", (5, 7), (22, 33, len(self.history) % 255)).save(
            binary, format="PNG"
        )
        return web.Response(body=binary.getvalue(), content_type="image/png")


class MediaStub:
    def __init__(self):
        self.calls: list[Json] = []
        self.lease: str | None = None
        self.renewed = asyncio.Event()

    async def connection(self, reader, writer):
        try:
            raw = await reader.readline()
            if not raw:
                return
            request = json.loads(raw)
            self.calls.append(request)
            cmd = request["cmd"]
            if cmd == "gpu_evict_if_idle":
                assert self.lease is None
                self.lease = "lease-1"
                result = {
                    "lease_id": self.lease,
                    "gpu_resident": False,
                    "driver_vram_free_bytes": 8192 * MIB,
                    "blocking_rpcs": 0,
                }
            elif cmd == "gpu_release":
                assert request["lease_id"] == self.lease
                self.lease = None
                result = {}
            elif cmd == "gpu_renew":
                assert request["lease_id"] == self.lease
                self.renewed.set()
                result = {}
            elif cmd == "embed_images":
                assert request["persist"] is False and request["pool"] == "mean"
                colors = []
                for path in request["paths"]:
                    with Image.open(path) as image:
                        color = image.getpixel((0, 0))
                    assert isinstance(color, tuple)
                    colors.append(color)
                result = {
                    "layout_space_id": "emb:pooled:v1:mean",
                    "model_id": "emb",
                    "dim": 3,
                    "device_used": request["device"],
                    "vectors": {
                        path: [1.0, color[2] / 10, float(color[2] % 2)]
                        for path, color in zip(request["paths"], colors, strict=True)
                    },
                    "errors": {},
                }
            else:
                assert cmd == "status"
                result = {
                    "gpu": {"peak_vram_mib": 512, "gpu_resident": False},
                    "backend": {
                        "model_id": "emb",
                        "dim": 3,
                        "default_layout_space_id": "emb:pooled:v1:mean",
                    },
                }
            writer.write(
                json.dumps({"protocol_version": 1, "ok": True} | result).encode()
                + b"\n"
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


@asynccontextmanager
async def running(tmp_path, probe=None, *, renew_interval=5.0):
    cache = Cache(tmp_path / "data")
    comfy = ComfyStub(cache.database)
    media = MediaStub()
    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="es-") as sock_dir:
        path = Path(sock_dir) / "m.sock"
        async with await asyncio.start_unix_server(media.connection, path):
            async with TestServer(comfy.app()) as base, aiohttp.ClientSession() as http:
                client = ComfyClient(
                    str(base.make_url("/")),
                    http,
                    cache.database,
                    interval=0.01,
                    timeout=1,
                    missing_grace=0.02,
                )
                gpu = GPUCoordinator(
                    MediaIndex(path),
                    client.runtime,
                    initial_peak=2048 * MIB,
                    unload_models=client.flush,
                    probe=probe or (lambda: Memory(8192 * MIB, 0)),
                    renew_interval=renew_interval,
                    sample_interval=0.01,
                )
                engine = Engine(client, cache, gpu)
                try:
                    yield engine, comfy, media
                finally:
                    await client.close()


async def test_prompt_limbo_uses_new_uuid_and_reconnect_uses_new_client(tmp_path):
    async with running(tmp_path) as (engine, mock, _):
        mock.behaviors.extend(["limbo", "success"])
        result = await engine.comfy.run(mock.prompt, ["2"])
        first, second = [body for path, body in mock.calls if path == "prompt"]
        assert (
            result.succeeded
            and result.prompt_id == second["prompt_id"] != first["prompt_id"]
        )
        assert engine.comfy.read(first["prompt_id"])["cancelled"]
        old = await asyncio.wait_for(mock.connections.get(), 1)
        await mock.sockets[old].close()
        new = await asyncio.wait_for(mock.connections.get(), 1)
        assert new != old
        await mock.sockets[new].send_json(
            {"type": "execution_start", "data": {"prompt_id": first["prompt_id"]}}
        )
        async with asyncio.timeout(1):
            while [path for path, _ in mock.calls].count("cancel") < 2:
                await asyncio.sleep(0.01)
        assert mock.calls[-1] == ("cancel", {"job_ids": [first["prompt_id"]]})


@pytest.mark.parametrize("behavior", ["incomplete", "missing", "oom"])
async def test_terminal_failures_release_diffusion_without_polluting_cache(
    tmp_path, behavior
):
    async with running(tmp_path) as (engine, mock, media):
        workflow = Workflow(await engine.comfy.workflow(), mock.schemas, {})
        mock.behaviors.append(behavior)
        with pytest.raises(RuntimeError, match="no verified images"):
            await engine.generate(workflow, (), "session", 0)
        assert media.lease is None
        cmds = [call["cmd"] for call in media.calls]
        assert cmds[0] == "gpu_evict_if_idle"
        assert cmds[-1] == "gpu_release"
        assert set(cmds[1:-1]) <= {"gpu_renew"}
        with sqlite3.connect(engine.cache.database) as db:
            assert db.execute("SELECT state FROM prompts").fetchall() == [
                (State.TERMINAL,)
            ]
            assert db.execute("SELECT cacheable FROM executions").fetchall() == [(0,)]
            assert db.execute("SELECT count(*) FROM cache_index").fetchone() == (0,)
        assert any(path == "free" for path, _ in mock.calls) == (behavior == "oom")


async def test_attach_and_stale_fingerprint_wait_for_barrier(tmp_path):
    async with running(tmp_path) as (engine, mock, _):
        mock.loaded = 4
        await engine.comfy.fingerprint(mock.prompt, ["2"])
        await engine.comfy.fingerprint(mock.prompt, ["2"])
        mock.stale = True
        await engine.comfy.fingerprint(mock.prompt, ["2"])
        assert [name for name, _ in mock.calls] == [
            "fingerprint",
            "free",
            "prompt",
            "fingerprint",
            "fingerprint",
            "fingerprint",
            "free",
            "prompt",
            "fingerprint",
        ]
        for name, payload in mock.calls:
            if name == "free":
                assert payload == {"unload_models": True, "free_memory": True}
            if name == "prompt":
                assert engine.comfy.result(payload["prompt_id"]).outputs == {
                    "1": {"flushed": [True]}
                }


async def test_viewerless_gpu_lease_renews_releases_and_embedding_falls_back(tmp_path):
    free = 8192
    used = 0

    def probe():
        return Memory(free * MIB, used * MIB)

    async with running(tmp_path, probe, renew_interval=0.02) as (engine, mock, media):
        async with engine.gpu.diffuse("headless"):
            used = 3000
            await asyncio.wait_for(media.renewed.wait(), 1)
        assert engine.gpu.workflows["headless"].cold_peak_bytes >= 3000 * MIB
        assert engine.gpu.workflows["headless"].duration_seconds > 0
        assert media.lease is None
        assert [request["cmd"] for request in media.calls[:3]] == [
            "gpu_evict_if_idle",
            "gpu_renew",
            "gpu_release",
        ]
        assert (await engine.gpu.embed([]))["device_used"] == "gpu"
        mock.pending = ["native"]
        assert (await engine.gpu.embed([]))["device_used"] == "cpu"
        mock.pending = []
        free = 2520
        assert (await engine.gpu.embed([]))["device_used"] == "cpu"
        with pytest.raises(RuntimeError, match="Insufficient"):
            async with engine.gpu.diffuse("headless"):
                pytest.fail("Admission should reject insufficient VRAM")
        assert media.lease is None


async def event(response):
    line = await asyncio.wait_for(response.content.readline(), 2)
    assert line
    return json.loads(line)


async def until(response, condition, *, timeout=15.0):
    async with asyncio.timeout(timeout):
        non_heartbeats = 0
        while non_heartbeats < 200:
            message = await event(response)
            if condition(message):
                return message
            if message.get("kind") != "heartbeat":
                non_heartbeats += 1
    pytest.fail("Expected stream event did not arrive")


async def test_session_v1_stream_ack_placeholder_identity_cache_and_resume(tmp_path):
    free = 3392

    def probe():
        return Memory(free * MIB, 0)

    async with running(tmp_path, probe) as (engine, mock, media):
        config = {"parameters": [{"node": "1", "input": "size"}], "frontier_radius": 2}
        server = ViewerServer(engine, tmp_path / "sessions", config, heartbeat=0.025)
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            url = base.make_url
            async with viewer.get(url("/health")) as response:
                assert await response.json() == wire("health_session")
            request = wire("projection_request_session")
            request.pop("session_id")
            request.pop("stream_epoch")
            async with viewer.post(url("/catalog/stream"), json=request) as response:
                snapshot = await event(response)
                template = wire("snapshot_session")
                assert template.keys() <= snapshot.keys()
                assert snapshot["complete"] is False and snapshot["roots"] == []
                assert await event(response) == {"kind": "heartbeat"}
                first_id = snapshot["session_id"]
                point = next(
                    p
                    for p in snapshot["projection"]["points"]
                    if p["position"] == [0, 0, 0]
                )
                assert point["status"] == "unexplored" and point["path"] == ""
                fence = {
                    key: snapshot[key]
                    for key in ("session_id", "stream_epoch", "coord_revision")
                }
                viewport = (
                    wire("viewport_request")
                    | fence
                    | {
                        "position_cube": [0, 0, 0],
                        "yield_ack_seq": 0,
                        "yielded": False,
                        "nearest_point_key": point["point_key"],
                        "effective_budget_bytes": 512 * MIB,
                    }
                )
                async with viewer.post(url("/viewport"), json=viewport) as received:
                    assert received.status == 204
                activity = await until(
                    response,
                    lambda msg: msg["kind"] == "activity" and msg["busy_local_gpu"],
                )
                assert activity["seq"] == 1 and activity["evict_to_mib"] == 256
                assert not media.calls
                free = 3700
                ack = viewport | {
                    "yield_ack_seq": activity["seq"],
                    "yielded": True,
                    "effective_budget_bytes": 256 * MIB,
                    "request_around_camera": False,
                }
                async with viewer.post(url("/viewport"), json=ack) as received:
                    assert received.status == 204
                ready = await until(
                    response,
                    lambda e: any(
                        p.get("status") == "ready" for p in e.get("upserts", [])
                    ),
                )
                assert all(ready[key] == value for key, value in fence.items())
                actual = ready["upserts"][0]
                assert (
                    actual["image_id"] == point["image_id"]
                    and actual["point_key"] == point["point_key"]
                )
                assert actual["width"] == 5 and Path(actual["path"]).is_file()

                async with viewer.post(
                    url("/projection"),
                    json=request
                    | fence
                    | {
                        "activated": "record_waypoint",
                        "control_values": {"view": "Explore", "show_paths": True},
                    },
                ) as received:
                    saved = await received.json()
                    assert received.status == 200 and saved["panel"]["error"] is None
                    assert saved["trajectories"][0]["points"] == [[0, 0, 0]]
                async with viewer.post(
                    url("/projection"),
                    json=request
                    | fence
                    | {
                        "control_values": {"view": "bogus"},
                    },
                ) as received:
                    rejected = await received.json()
                    assert (
                        rejected["panel"]["error"]
                        and rejected["panel"]["revision"]
                        == snapshot["panel"]["revision"]
                    )
                assert "score_label" not in ready
                server.sessions[first_id].delta(score_label="Similarity")
                label = await until(
                    response, lambda e: e.get("score_label") == "Similarity"
                )
                assert label["kind"] == wire("delta_update")["kind"]
                server.sessions[first_id].delta(score_label=None)
                cleared = await until(
                    response, lambda e: e["kind"] == "delta" and "score_label" in e
                )
                assert cleared["score_label"] is None

                async with viewer.post(
                    url("/catalog/stream"), json=request | fence
                ) as replacement:
                    resumed = await event(replacement)
                    assert resumed["stream_epoch"] == fence["stream_epoch"] + 1
                    assert resumed["session_id"] == first_id
                    assert (
                        next(
                            p
                            for p in resumed["projection"]["points"]
                            if p["point_key"] == point["point_key"]
                        )
                        == actual
                    )
                    async with viewer.post(url("/viewport"), json=viewport) as stale:
                        assert stale.status == 204
                    async with viewer.post(
                        url("/viewport"), json=viewport | {"session_id": "absent"}
                    ) as unknown:
                        assert unknown.status == 409 and (await unknown.json())["error"]

            async with viewer.post(
                url("/catalog/stream"),
                json=request | {"session_id": "expired", "stream_epoch": 1},
            ) as absent:
                assert (await event(absent)).keys() == wire("session_expired").keys()

            # A second session uses the same pixel through a verified hit with no GPU yield.
            async with viewer.post(url("/catalog/stream"), json=request) as response:
                second = await event(response)
                seed_fence = {
                    key: second[key]
                    for key in ("session_id", "stream_epoch", "coord_revision")
                }
                async with viewer.post(
                    url("/viewport"), json=viewport | seed_fence
                ) as received:
                    assert received.status == 204
                hit = await until(
                    response,
                    lambda e: any(
                        p.get("status") == "ready" for p in e.get("upserts", [])
                    ),
                )
                assert hit["upserts"][0]["path"] == actual["path"]
                assert [name for name, _ in mock.calls].count("prompt") == 1
                assert [
                    call["cmd"] for call in media.calls if call["cmd"] != "gpu_renew"
                ] == [
                    "gpu_evict_if_idle",
                    "gpu_release",
                ]


def test_wire_fixture_capability_names():
    assert list(CAPABILITIES) == wire("health_session")["capabilities"]


async def test_surrogate_snapshot_refit_and_headless_cli_replay(
    tmp_path, monkeypatch, capsys
):
    from explorer_server import cli

    async with running(tmp_path) as (engine, mock, media):
        for name in ("extra_a", "extra_b", "extra_c"):
            mock.inputs[name] = ["FLOAT", {"min": 0.0, "max": 1.0, "step": 0.01}]
            mock.prompt["1"]["inputs"][name] = 0.5
        mock.inputs["seed"] = ["INT", {"min": 0, "max": 2**64 - 1}]
        mock.prompt["1"]["inputs"]["seed"] = 2**64 - 1
        config = {
            "parameters": [
                {"node": "1", "input": key}
                for key in ("size", "extra_a", "extra_b", "extra_c")
            ]
        }
        server = ViewerServer(
            engine, engine.cache.directory / "sessions", config, heartbeat=0.03
        )
        capable = list(CAPABILITIES)
        capable.remove("gpu_yield_ack")
        options = {"client_capabilities": capable}
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            uri = base.make_url
            async with viewer.post(uri("/catalog/stream"), json=options) as response:
                initial = await event(response)
                assert initial["coord_revision"] == 0
                assert len(initial["projection"]["points"]) == 16
                fence0 = {
                    key: initial[key]
                    for key in ("session_id", "stream_epoch", "coord_revision")
                }
                viewport = (
                    wire("viewport_request")
                    | fence0
                    | {
                        "position_cube": [0, 0, 0],
                        "yield_ack_seq": 0,
                    }
                )
                async with viewer.post(uri("/viewport"), json=viewport) as accepted:
                    assert accepted.status == 204
                fitted = await until(
                    response,
                    lambda msg: (
                        msg["kind"] == "snapshot" and msg["coord_revision"] == 1
                    ),
                )
                assert fitted["projection"]["axis_labels"] == ["PC1", "PC2", "PC3"]
                assert all(
                    p["status"] == "ready" for p in fitted["projection"]["points"]
                )
                sample = fitted["projection"]["points"][0]
                fence1 = fence0 | {"coord_revision": 1}
                async with viewer.post(
                    uri("/viewport"),
                    json=viewport
                    | fence1
                    | {
                        "nearest_point_key": sample["point_key"],
                        "request_around_camera": False,
                    },
                ) as accepted:
                    assert accepted.status == 204
                async with viewer.post(
                    uri("/projection"),
                    json=options
                    | fence1
                    | {
                        "activated": "record_waypoint",
                    },
                ) as saved:
                    result = await saved.json()
                    assert result["panel"]["error"] is None
                async with viewer.post(
                    uri("/projection"),
                    json=options
                    | fence1
                    | {
                        "activated": "branch",
                        "control_values": {
                            "seed_binding": '{"1.seed":"42"}',
                            "warm_start": True,
                        },
                    },
                ) as branched:
                    assert (await branched.json())["panel"]["error"] is None
                active = server.sessions[initial["session_id"]]
                assert (
                    active.surrogate is not None and active.surrogate.frame is not None
                )
                assert active.surrogate.coord_revision == 1
                assert active.inactive_seeds == {"1.seed": "42"}
                assert active.waypoints()[0].seed_values == {"1.seed": str(2**64 - 1)}
                assert active.revision == 1 and len(active.surrogate.history) == 16

        # The public replay entry point restores the same frozen layout with no viewer.
        seeds_path = tmp_path / "seeds.json"
        seeds_path.write_text(
            '{"eval":[{"1.seed":"17"},{"1.seed":"18"}],"confirm":[{"1.seed":"19"}]}'
        )
        monkeypatch.setattr(
            cli,
            "GPUCoordinator",
            lambda media, runtime, *, initial_peak, unload_models=None: GPUCoordinator(
                media,
                runtime,
                initial_peak=initial_peak,
                unload_models=unload_models,
                probe=lambda: Memory(8192 * MIB, 0),
            ),
        )
        args = cli.parser().parse_args(
            [
                "replay",
                "--session",
                initial["session_id"],
                "--seeds",
                str(seeds_path),
                "--data",
                str(engine.cache.directory),
                "--comfy-url",
                engine.comfy.base_url,
                "--media-socket",
                str(engine.gpu.media.socket),
                "--initial-peak-mib",
                "2048",
            ]
        )
        await cli.replay(args)
        report = json.loads(capsys.readouterr().out)
        assert report["eval"]["waypoints"][0]["coverage"] == 1
        assert report["confirm"]["waypoints"][0]["cosine_consistency"] is None
        assert all(sample["pc"] is not None for sample in report["eval"]["samples"][0])
        assert media.lease is None
        reopened = ViewerServer(engine, engine.cache.directory / "sessions", config)
        async with (
            TestServer(reopened.app()) as base,
            aiohttp.ClientSession() as viewer,
        ):
            uri = base.make_url
            async with viewer.post(
                uri("/catalog/stream"), json=options | fence1
            ) as response:
                resumed = await event(response)
                current = fence1 | {"stream_epoch": resumed["stream_epoch"]}
                for name in ("Trajectory View", "Unrolled Validation Grid"):
                    async with viewer.post(
                        uri("/projection"),
                        json=options | current | {"control_values": {"view": name}},
                    ) as view:
                        loaded = await view.json()
                        assert loaded["panel"]["error"] is None
                        assert len(loaded["projection"]["points"]) == 2
                        assert all(
                            "group" not in point and point["mutable_position"]
                            for point in loaded["projection"]["points"]
                        )
                        assert loaded["coord_revision"] == current["coord_revision"] + 1
                        current["coord_revision"] = loaded["coord_revision"]


async def test_active_parameter_subset_reuses_verified_execution(tmp_path):
    async with running(tmp_path) as (engine, mock, media):
        mock.inputs["strength"] = ["FLOAT", {"min": 0.0, "max": 1.0, "step": 0.1}]
        mock.prompt["1"]["inputs"]["strength"] = 0.5
        active = await engine.comfy.workflow()
        size = {"node": "1", "input": "size"}
        strength = {"node": "1", "input": "strength"}
        subset = Workflow(active, mock.schemas, {"parameters": [size]})
        both = Workflow(active, mock.schemas, {"parameters": [size, strength]})
        first = await engine.generate(subset, (8,), "a", 0)
        second = await engine.generate(both, (8, 0.5), "b", 0)
        assert first.image == second.image
        assert [name for name, _ in mock.calls].count("prompt") == 1
        assert [
            request["cmd"] for request in media.calls if request["cmd"] != "gpu_renew"
        ] == [
            "gpu_evict_if_idle",
            "gpu_release",
        ]


async def test_float_refine_projection_queues_fractional_sample(tmp_path):
    async with running(tmp_path) as (engine, mock, _):
        mock.inputs["strength"] = ["FLOAT", {"min": 0.0, "max": 1.0, "step": 0.1}]
        mock.prompt["1"]["inputs"]["strength"] = 0.5
        config = {"parameters": [{"node": "1", "input": "strength"}]}
        server = ViewerServer(engine, tmp_path / "sessions", config)
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            args = {"client_capabilities": list(CAPABILITIES)}
            args["client_capabilities"].remove("gpu_yield_ack")
            async with viewer.post(
                base.make_url("/catalog/stream"), json=args
            ) as response:
                snapshot = await event(response)
                assert any(
                    widget["id"] == "refine" for widget in snapshot["panel"]["widgets"]
                )
                fence = {
                    key: snapshot[key]
                    for key in ("session_id", "stream_epoch", "coord_revision")
                }
                report = (
                    wire("viewport_request")
                    | fence
                    | {
                        "position_cube": [0, 0, 0],
                        "yield_ack_seq": 0,
                        "nearest_point_key": "lattice:0",
                        "request_around_camera": False,
                    }
                )
                async with viewer.post(
                    base.make_url("/viewport"), json=report
                ) as accepted:
                    assert accepted.status == 204
                async with viewer.post(
                    base.make_url("/projection"),
                    json=args
                    | fence
                    | {
                        "activated": "refine",
                        "control_values": {
                            "refine_axis": "1.strength",
                            "refine_offset": "5",
                        },
                    },
                ) as projected:
                    assert (await projected.json())["panel"]["error"] is None
                ready = await until(
                    response,
                    lambda e: any(
                        p.get("status") == "ready" for p in e.get("upserts", [])
                    ),
                )
                assert ready["upserts"][0]["position"] == [pytest.approx(0.5), 0, 0]
                payload = next(body for name, body in mock.calls if name == "prompt")
                assert payload["prompt"]["1"]["inputs"]["strength"] == 0.55


async def test_warm_gpu_admission_credits_only_resident_weights(tmp_path):
    gib = 1024 * MIB
    used = 4 * gib

    def probe():
        return Memory(32 * gib - used, used)

    async with running(tmp_path, probe) as (engine, mock, media):
        engine.gpu.initial_peak = 18 * gib

        def _free_unloads(payload):
            nonlocal used
            if payload.get("unload_models"):
                mock.loaded = 0
                used = 4 * gib

        mock.on_free = _free_unloads
        async with engine.gpu.diffuse("same"):
            used = 24 * gib
            await asyncio.sleep(0.05)
            used = 21 * gib
            mock.loaded = 1
        assert probe().free == 11 * gib
        assert engine.gpu.workflows["same"].cold_peak_bytes == 20 * gib
        assert engine.gpu.resident_weights is not None
        assert engine.gpu.resident_weights.bytes == 17 * gib

        # Same workflow runs warm without unloading.
        free_before = sum(1 for name, _ in mock.calls if name == "free")
        async with engine.gpu.diffuse("same"):
            used = 24 * gib
            await asyncio.sleep(0.03)
            used = 21 * gib
        assert sum(1 for name, _ in mock.calls if name == "free") == free_before

        # Changed workflow key runs a full cache flush + barrier, re-measures, and admits cold.
        async with engine.gpu.diffuse("different"):
            used = 22 * gib
            await asyncio.sleep(0.03)
            used = 19 * gib
            mock.loaded = 1
        free_payloads = [body for name, body in mock.calls if name == "free"]
        assert free_payloads[-1] == {"unload_models": True, "free_memory": True}
        barrier_prompts = [
            body["prompt"] for name, body in mock.calls if name == "prompt"
        ]
        assert barrier_prompts[-1]["1"]["class_type"] == "PoiExploreBarrier"
        assert engine.gpu.resident_weights is not None
        assert engine.gpu.resident_weights.workflow == "different"

        # Warm admission still rejects when inference headroom itself is exhausted.
        used = 29 * gib
        with pytest.raises(RuntimeError, match="Insufficient GPU memory"):
            async with engine.gpu.diffuse("different"):
                pytest.fail("Warm admission still requires inference headroom")

        # Post-flush (no unloadable models left) still rejects when memory is genuinely short.
        used = 21 * gib
        mock.loaded = 0
        with pytest.raises(RuntimeError, match="Insufficient GPU memory"):
            async with engine.gpu.diffuse("different"):
                pytest.fail("A flush restores the cold requirement")
        assert media.lease is None


async def test_stateless_projection_and_legacy_stream_share_one_in_memory_session(
    tmp_path,
):
    async with running(tmp_path) as (engine, _, _):
        server = ViewerServer(engine, tmp_path / "sessions", {})
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            snapshots = []
            for _ in range(12):
                async with viewer.post(
                    base.make_url("/projection"), json={}
                ) as response:
                    assert response.status == 200
                    snapshots.append(await response.json())
            async with viewer.post(
                base.make_url("/catalog/stream"), json={"roots": ["/media"]}
            ) as response:
                snapshots.append(await event(response))
            assert all(snapshot["complete"] for snapshot in snapshots)
            assert len({snapshot["session_id"] for snapshot in snapshots}) == 1
            assert not list(server.directory.glob("*"))
            assert not server.sessions


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://other.example"},
        {"Host": "rebind.example"},
        {"Content-Type": "text/plain"},
    ],
)
async def test_viewer_rejects_foreign_origin_host_and_non_json_posts(tmp_path, headers):
    async with running(tmp_path) as (engine, _, _):
        server = ViewerServer(engine, tmp_path / "sessions", {})
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            url = base.make_url("/projection")
            async with viewer.post(
                url, data="{}", headers={"Content-Type": "application/json"} | headers
            ) as response:
                assert response.status == 403
            assert not server.directory.exists()
            async with viewer.post(
                url,
                data="{}",
                headers={
                    "Origin": str(url.origin()),
                    "Content-Type": "Application/JSON; charset=utf-8",
                },
            ) as response:
                assert response.status == 200


async def test_schema_saved_separately_and_stable_between_samples(tmp_path):
    async with running(tmp_path) as (engine, mock, _):
        server = ViewerServer(engine, tmp_path / "sessions", {})
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            async with viewer.post(
                base.make_url("/catalog/stream"),
                json={"client_capabilities": list(CAPABILITIES)},
            ) as response:
                snapshot = await event(response)
                session = server.sessions[snapshot["session_id"]]
                assert session.store is not None
                schema = session.store.directory / "object_info.json"
                assert json.loads(schema.read_text()) == mock.schemas
                before = schema.stat()
                assert "schemas" not in json.loads(session.store.metadata.read_text())
                session.step += 1
                session.save()
                assert schema.stat().st_ino == before.st_ino
                assert schema.stat().st_mtime_ns == before.st_mtime_ns
                assert session.store.load_session()["schemas"] == mock.schemas


async def test_camera_waypoint_survives_view_switches(tmp_path):
    async with running(tmp_path) as (engine, _, _):
        server = ViewerServer(engine, tmp_path / "sessions", {})
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            async with viewer.post(
                base.make_url("/catalog/stream"),
                json={"client_capabilities": list(CAPABILITIES)},
            ) as response:
                snapshot = await event(response)
                session = server.sessions[snapshot["session_id"]]
                camera = [1, 2, 3]
                session.viewport({"position_cube": camera, "forward": [0, 0, 1]})
                session.apply_controls({"activated": "record_waypoint"})
                assert session.paths()[0]["points"] == [tuple(camera)]
                assert session.store is not None
                (session.store.directory / "replay.json").write_text(
                    '{"waypoint_ids": [], "eval": {"samples": []}}'
                )
                session.apply_controls({"control_values": {"view": "Trajectory View"}})
                session.apply_controls(
                    {"control_values": {"view": "Unrolled Validation Grid"}}
                )
                session.apply_controls({"control_values": {"view": "Explore"}})
                assert session.revision == snapshot["coord_revision"] + 3
                assert session.paths()[0]["points"] == [tuple(camera)]


async def test_reconnecting_viewer_receives_active_gpu_yield(tmp_path):
    free = 3392

    def probe():
        return Memory(free * MIB, 0)

    async with running(tmp_path, probe) as (engine, mock, media):
        mock.behaviors.append("paused")
        server = ViewerServer(engine, tmp_path / "sessions", {}, heartbeat=0.05)
        async with TestServer(server.app()) as base, aiohttp.ClientSession() as viewer:
            stream = base.make_url("/catalog/stream")
            viewport = base.make_url("/viewport")
            request = {"client_capabilities": list(CAPABILITIES)}
            async with viewer.post(stream, json=request) as response:
                snapshot = await event(response)
                session = server.sessions[snapshot["session_id"]]
                report = (
                    wire("viewport_request")
                    | session.fence()
                    | {
                        "position_cube": [0, 0, 0],
                        "yield_ack_seq": 0,
                        "yielded": False,
                        "effective_budget_bytes": 512 * MIB,
                    }
                )
                async with viewer.post(viewport, json=report) as scheduled:
                    assert scheduled.status == 204
                activity = await until(
                    response, lambda event: event["kind"] == "activity"
                )
                assert activity["seq"] == 1 and activity["evict_to_mib"] == 256
                free = 3700
                ack = report | {
                    "yield_ack_seq": 1,
                    "yielded": True,
                    "effective_budget_bytes": 256 * MIB,
                    "request_around_camera": False,
                }
                async with viewer.post(viewport, json=ack) as accepted:
                    assert accepted.status == 204
                try:
                    await asyncio.wait_for(mock.prompt_paused.wait(), 1)
                    assert media.lease is not None
                    async with viewer.post(
                        stream, json=request | session.fence()
                    ) as replacement:
                        resumed = await event(replacement)
                        assert resumed["kind"] == "snapshot"
                        assert resumed["stream_epoch"] == snapshot["stream_epoch"] + 1
                        assert await event(replacement) == {
                            "kind": "activity",
                            "session_id": snapshot["session_id"],
                            "stream_epoch": resumed["stream_epoch"],
                            "seq": 1,
                            "busy_local_gpu": True,
                            "local_gpu_shared": True,
                            "evict_to_mib": 256,
                            "active_jobs": 1,
                            "message": "Running diffusion on the local GPU",
                        }
                        mock.resume_prompt.set()
                        released = await until(
                            replacement,
                            lambda event: (
                                event["kind"] == "activity"
                                and not event["busy_local_gpu"]
                            ),
                        )
                        assert released["seq"] == 2 and media.lease is None
                finally:
                    mock.resume_prompt.set()


async def test_busy_media_index_retries_before_admission(tmp_path, monkeypatch):
    async with running(tmp_path) as (engine, _, media):
        acquire = engine.gpu.media.evict
        attempts = 0

        async def evict():
            nonlocal attempts
            attempts += 1
            return None if attempts < 3 else await acquire()

        monkeypatch.setattr(engine.gpu.media, "evict", evict)
        async with engine.gpu.diffuse("workflow"):
            assert attempts == 3
        assert media.lease is None


async def test_lease_renewal_failure_keeps_prompt_outputs_and_provenance(
    tmp_path, monkeypatch, caplog
):
    async with running(tmp_path, renew_interval=0.02) as (engine, mock, media):
        run = engine.comfy.run

        async def slow_run(*args, **kwargs):
            result = await run(*args, **kwargs)
            await asyncio.wait_for(media.renewed.wait(), 1)
            return result

        async def failed_renew(lease):
            media.renewed.set()
            raise RuntimeError("temporary renewal failure")

        monkeypatch.setattr(engine.gpu.media, "renew", failed_renew)
        monkeypatch.setattr(engine.comfy, "run", slow_run)
        workflow = Workflow(await engine.comfy.workflow(), mock.schemas, {})
        generated = await engine.generate(workflow, (), "test", 1)
        assert Path(generated.image["path"]).is_file()
        with sqlite3.connect(engine.cache.database) as db:
            assert db.execute("SELECT count(*) FROM executions").fetchone() == (1,)
        assert "GPU lease renewal failed" in caplog.text
        assert media.lease is None


async def test_fresh_and_cached_embedding_inputs_match_bit_for_bit(tmp_path):
    async with running(tmp_path) as (engine, mock, media):
        workflow = Workflow(await engine.comfy.workflow(), mock.schemas, {})
        first = await engine.generate(workflow, (), "test", 1, embeddings=True)
        second = await engine.generate(workflow, (), "test", 2, embeddings=True)
        assert len([call for call in media.calls if call["cmd"] == "embed_images"]) == 1
        assert first.vector == second.vector


async def test_comfy_keeps_listener_after_bad_event_and_restarts_finished_task(
    tmp_path, monkeypatch, caplog
):
    async with running(tmp_path) as (engine, mock, _):
        client = engine.comfy
        received = asyncio.Event()

        async def handler(payload):
            if payload["type"] == "bad":
                raise sqlite3.OperationalError("temporary journal failure")
            received.set()

        monkeypatch.setattr(client, "on_event", handler)
        await client.start()
        original = await mock.connections.get()
        await mock.sockets[original].send_json({"type": "bad"})
        await mock.sockets[original].send_json({"type": "good"})
        await asyncio.wait_for(received.wait(), 1)
        assert "Could not process ComfyUI WebSocket event" in caplog.text

        assert client.socket_task is not None
        client.socket_task.cancel()
        await asyncio.gather(client.socket_task, return_exceptions=True)
        await client.start()
        assert await mock.connections.get() != original


async def test_comfy_keeps_non_null_client_id_during_disconnect(tmp_path):
    async with running(tmp_path) as (engine, mock, _):
        client = engine.comfy
        client.interval = 0.1
        await client.start()
        first_id = await mock.connections.get()
        await mock.sockets[first_id].close()
        async with asyncio.timeout(1):
            while client.connected.is_set():
                await asyncio.sleep(0.001)
        assert client.client_id == first_id
        result = await client.run(mock.prompt, ["2"])
        submitted = next(payload for name, payload in mock.calls if name == "prompt")
        assert result.succeeded
        assert client.read(result.prompt_id)["client_id"] == submitted["client_id"]
        assert submitted["client_id"] and submitted["client_id"] != first_id


async def test_viewport_session_limit_evicts_idle_sessions_without_losing_saved_state(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("explorer_server.server.SESSION_LIMIT", 2)
    async with running(tmp_path) as (engine, _, _):
        server = ViewerServer(engine, tmp_path / "sessions", {})
        first = await server.get(None, durable=True)
        second = await server.get(None, durable=True)
        assert first is not None and second is not None
        first.last_access = second.last_access - 1
        first.step = 3
        first.save()
        second.stream = asyncio.Queue()
        third = await server.get(None, durable=True)
        assert third is not None and set(server.sessions) == {second.id, third.id}
        third.stream = asyncio.Queue()
        with pytest.raises(web.HTTPServiceUnavailable):
            await server.get(None, durable=True)
        third.stream = None
        third.last_access -= 3600
        loaded = await server.get(first.id, durable=True)
        assert loaded is not None and loaded.step == 3
        assert set(server.sessions) == {second.id, first.id}
        assert len(list(server.directory.iterdir())) == 3


async def test_legacy_lattice_session_migrates_schema_and_keeps_ready_sample_identity(
    tmp_path,
):
    async with running(tmp_path) as (engine, mock, _):
        mock.inputs["strength"] = ["FLOAT", {"min": 0, "max": 1, "step": 0.01}]
        mock.prompt["1"]["inputs"]["strength"] = 0.125
        config = {"parameters": [{"node": "1", "input": "strength"}]}
        server = ViewerServer(engine, tmp_path / "sessions", config)
        original = await server.get(None, durable=True)
        assert original is not None and original.store is not None
        old = original.store.load_session()
        for key in (
            "frame_id",
            "lattice_prefix",
            "legacy_frame_id",
            "legacy_frame_revision",
        ):
            old.pop(key)
        old["points"]["lattice:0"]["status"] = "ready"
        old["values"]["lattice:0"] = [0.12]
        original.store.save_session(old)
        original.store.object_info.unlink()
        reopened = ViewerServer(engine, server.directory, config)
        restored = await reopened.get(original.id, durable=True)
        assert restored is not None and restored.store is not None
        assert restored.frame_id == 1 and restored.revision == 1
        assert restored.points["lattice:0"]["status"] == "ready"
        assert (
            restored.points["lattice:0"]["image_id"]
            == old["points"]["lattice:0"]["image_id"]
        )
        assert restored.points["lattice:0"]["position"] == (-0.5, 0, 0)
        assert restored.values["lattice:v2:0"] == (0.125,)
        restored.save()
        assert "schemas" not in json.loads(restored.store.metadata.read_text())
        assert json.loads(restored.store.object_info.read_text()) == mock.schemas
