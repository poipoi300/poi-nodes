"""Companion daemon and viewerless paired replay entry points."""

import argparse
import asyncio
import fcntl
import json
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import aiohttp
from aiohttp import web

from .cache import Cache, Json, atomic_write, json_text
from .comfy_client import ComfyClient
from .engine import Engine
from .gpu_coordinator import MIB, GPUCoordinator
from .media_index_client import MediaIndex
from .scorers import HTTPScorer, load_scorer
from .server import Session, ViewerServer
from .trajectories import (
    ReplaySample,
    SeedBinding,
    TrajectoryStore,
    Waypoint,
    paired_replay,
)


def read_json(path: Path | None) -> Json:
    return {} if path is None else json.loads(path.read_text())


@asynccontextmanager
async def open_engine(args: argparse.Namespace) -> AsyncIterator[Engine]:
    args.data.mkdir(parents=True, exist_ok=True)
    with (args.data / "companion.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another companion is using {args.data}") from exc
        cache = Cache(args.data)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=120)
        ) as http:
            comfy = ComfyClient(args.comfy_url, http, cache.database)
            gpu = GPUCoordinator(
                MediaIndex(args.media_socket),
                comfy.runtime,
                initial_peak=args.initial_peak_mib * MIB,
                unload_models=comfy.flush,
            )
            scorer = (
                load_scorer(args.scorer, **read_json(args.scorer_options))
                if args.scorer
                else None
            )
            if args.scorer_url:
                scorer = HTTPScorer(http, args.scorer_url, args.calibration)
            try:
                await comfy.recover()
                yield Engine(comfy, cache, gpu, scorer)
            finally:
                await comfy.close()


async def application(args: argparse.Namespace) -> web.Application:
    lifetime = open_engine(args)
    engine = await lifetime.__aenter__()
    try:
        server = ViewerServer(
            engine,
            args.data / "sessions",
            read_json(args.config),
            host=args.host,
            port=args.port,
        )
        app = server.app()
    except BaseException:
        await lifetime.__aexit__(*sys.exc_info())
        raise

    async def close_engine(app: web.Application) -> None:
        await lifetime.__aexit__(None, None, None)

    app.on_cleanup.append(close_engine)
    return app


async def replay(args: argparse.Namespace) -> None:
    session_id = str(UUID(args.session))
    directory = args.data / "sessions" / session_id
    if not (directory / "session.json").is_file():
        raise ValueError(f"Unknown session {session_id}")
    store = TrajectoryStore(directory)
    meta = store.load_session()
    seed_sets = read_json(args.seeds)
    async with open_engine(args) as engine:
        session = Session(
            session_id,
            engine,
            meta["workflow"],
            meta["schemas"],
            meta["config"],
            store,
            saved=meta,
        )
        waypoints = session.waypoints()
        if not waypoints:
            raise ValueError("The session has no recorded waypoints")
        seed_params = session.workflow.seed_parameters
        for binding in seed_sets["eval"] + seed_sets.get("confirm", []):
            if binding.keys() != seed_params.keys():
                raise ValueError("Replay must provide every nominal seed input")
            canonical = session.workflow.canonical_binding(binding)
            if any(str(value) != canonical[key] for key, value in binding.items()):
                raise ValueError(
                    "Replay seeds must be canonical decimal values within their domains"
                )
        step = session.step

        async def evaluate(wp: Waypoint, binding: SeedBinding) -> ReplaySample:
            nonlocal step
            step += 1
            theta = wp.theta | binding
            values = tuple(
                theta[parameter.key] for parameter in session.workflow.parameters
            )
            result = await engine.generate(
                session.workflow,
                values,
                session.id,
                step,
                embeddings=True,
                seed_binding=binding,
            )
            pc = None
            if (
                session.surrogate
                and session.surrogate.frame
                and result.vector is not None
                and result.layout_space_id is not None
            ):
                pc = float(
                    session.surrogate.frame.transform(
                        [result.vector], result.layout_space_id
                    )[0, 0]
                )
            return ReplaySample(
                result.image["path"],
                result.score,
                result.vector,
                pc,
                result.layout_space_id,
            )

        report = await paired_replay(
            waypoints,
            seed_sets["eval"],
            evaluate,
            confirm=seed_sets.get("confirm", []),
            calibration=engine.calibration or "raw",
        )
        session.step = step
        session.save()
        report["waypoint_ids"] = [wp.id for wp in waypoints]
        atomic_write(directory / "replay.json", (json_text(report) + "\n").encode())
        print(json_text(report))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="explorer-server")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", type=Path, default=Path("explorer-data"))
    shared.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    shared.add_argument(
        "--media-socket",
        type=Path,
        default=Path(runtime, "media-index.sock") if runtime else None,
        required=runtime is None,
    )
    shared.add_argument("--initial-peak-mib", type=int, default=8192)
    scorers = shared.add_mutually_exclusive_group()
    scorers.add_argument("--scorer", help="Python module:ClassName")
    scorers.add_argument("--scorer-url", help="HTTP scorer base URL")
    shared.add_argument("--scorer-options", type=Path)
    shared.add_argument("--calibration", default="raw")
    commands = root.add_subparsers(dest="mode", required=True)
    server = commands.add_parser("serve", parents=[shared])
    server.add_argument("--config", type=Path)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8766)
    headless = commands.add_parser("replay", parents=[shared])
    headless.add_argument("--session", required=True)
    headless.add_argument("--seeds", type=Path, required=True)
    return root


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parser().parse_args()
    if args.mode == "serve":
        web.run_app(application(args), host=args.host, port=args.port)
    else:
        asyncio.run(replay(args))
