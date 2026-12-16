"""HTTP and WebSocket ComfyUI adapter with a durable prompt journal."""

import asyncio
import json
import logging
import sqlite3
from collections.abc import Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiohttp

from .cache import Json, json_text

LOG = logging.getLogger(__name__)
BRIDGE = "/poi/explorer"
FREE_FLAGS = {"unload_models": True, "free_memory": True}


class State(StrEnum):
    SUBMITTING = "SUBMITTING"
    ENQUEUED = "ENQUEUED"
    RUNNING = "RUNNING"
    TERMINAL = "TERMINAL"
    LIMBO = "LIMBO"


@dataclass(frozen=True)
class PromptResult:
    prompt_id: str
    state: State
    outputs: Json
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return (
            self.state == State.TERMINAL and self.error is None and bool(self.outputs)
        )


class ComfyClient:
    def __init__(
        self,
        base_url: str,
        http: aiohttp.ClientSession,
        database: Path,
        *,
        interval: float = 0.5,
        timeout: float = 600,
        missing_grace: float = 5,
    ):
        self.base_url = base_url.rstrip("/")
        self.http = http
        self.database = database
        self.interval = interval
        self.timeout = timeout
        self.missing_grace = missing_grace
        self.client_id: str | None = None
        self.connected = asyncio.Event()
        self.socket_task: asyncio.Task[None] | None = None
        self.wakeup: dict[str, asyncio.Event] = {}
        self.flush_lock = asyncio.Lock()
        self.attached_boot: str | None = None
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS prompts(
                prompt_id TEXT PRIMARY KEY, state TEXT NOT NULL, client_id TEXT NOT NULL,
                prompt_json TEXT NOT NULL, targets_json TEXT NOT NULL, cancelled INTEGER DEFAULT 0,
                outputs_json TEXT NOT NULL DEFAULT '{}', error TEXT)""")

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            yield db

    async def _request(
        self, method: str, path: str, *, missing_ok: bool = False, **kwargs: Any
    ) -> Json:
        kwargs.setdefault("timeout", aiohttp.ClientTimeout(total=15))
        async with self.http.request(method, self.base_url + path, **kwargs) as result:
            if missing_ok and result.status == 404:
                return {}
            result.raise_for_status()
            if result.status == 204 or result.content_length == 0:
                return {}
            data: Json = await result.json(content_type=None)
            return data

    async def workflow(self) -> Json:
        return await self._bridge("GET", "/workflow")

    async def runtime(self) -> Json:
        return await self._bridge("GET", "/runtime_state")

    async def schemas(self) -> Json:
        return await self._request("GET", "/object_info")

    async def _bridge(self, method: str, path: str, **kwargs: Any) -> Json:
        data = await self._request(method, BRIDGE + path, **kwargs)
        if data.get("protocol_version") != 1:
            raise ValueError("Unsupported ComfyUI explorer bridge protocol")
        return data

    async def image(self, descriptor: Json) -> bytes:
        params: dict[str, str] = {
            key: descriptor[key]
            for key in ("filename", "subfolder", "type")
            if key in descriptor
        }
        async with self.http.get(
            self.base_url + "/view",
            params=params,
            timeout=aiohttp.ClientTimeout(total=30),
        ) as result:
            result.raise_for_status()
            return await result.read()

    async def serve_events(self) -> None:
        while True:
            client_id = f"poi-explorer-{uuid4()}"
            try:
                async with self.http.ws_connect(
                    self.base_url + "/ws", params={"clientId": client_id}, heartbeat=10
                ) as socket:
                    self.client_id = client_id
                    self.connected.set()
                    async for message in socket:
                        if message.type == aiohttp.WSMsgType.TEXT:
                            try:
                                await self.on_event(message.json())
                            except Exception:
                                LOG.warning(
                                    "Could not process ComfyUI WebSocket event",
                                    exc_info=True,
                                )
            except (aiohttp.ClientError, TimeoutError):
                LOG.debug("ComfyUI websocket disconnected", exc_info=True)
            finally:
                self.connected.clear()
            await asyncio.sleep(self.interval)

    async def start(self) -> str:
        previous = self.socket_task
        if previous is None or previous.done():
            if previous is not None and not previous.cancelled():
                if (error := previous.exception()) is not None:
                    LOG.warning("ComfyUI WebSocket listener stopped", exc_info=error)
            self.connected.clear()
            self.socket_task = asyncio.create_task(self.serve_events())
        await asyncio.wait_for(self.connected.wait(), min(self.timeout, 15))
        client_id = self.client_id
        if client_id is None:
            raise RuntimeError("ComfyUI WebSocket did not supply a client ID")
        return client_id

    async def close(self) -> None:
        if self.socket_task:
            self.socket_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.socket_task
            self.socket_task = None

    def read(self, prompt_id: str) -> sqlite3.Row:
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM prompts WHERE prompt_id=?", (prompt_id,)
            ).fetchone()
        if row is None:
            raise KeyError(prompt_id)
        return row

    def result(self, prompt_id: str) -> PromptResult:
        row = self.read(prompt_id)
        return PromptResult(
            prompt_id,
            State(row["state"]),
            json.loads(row["outputs_json"]),
            row["error"],
        )

    def _state(
        self,
        prompt_id: str,
        state: State,
        outputs: Json | None = None,
        error: str | None = None,
    ) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE prompts SET state=?, outputs_json=?, error=? WHERE prompt_id=? AND state != ?",
                (state, json_text(outputs or {}), error, prompt_id, State.TERMINAL),
            )
        wakeup = self.wakeup.get(prompt_id)
        if wakeup is not None:
            wakeup.set()

    async def on_event(self, event: Json) -> None:
        kind, data = event.get("type"), event.get("data") or {}
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            return
        try:
            row = self.read(prompt_id)
        except KeyError:
            return
        if kind == "execution_start":
            self._state(prompt_id, State.RUNNING)
            if row["cancelled"]:
                await self.cancel(prompt_id)
        elif kind in {"execution_error", "execution_interrupted"}:
            message = str(data.get("exception_message") or kind)
            self._state(prompt_id, State.TERMINAL, error=message)
            if (
                "out of memory" in message.lower()
                or "outofmemory" in str(data.get("exception_type", "")).lower()
            ):
                await self._request("POST", "/free", json=FREE_FLAGS)
        elif kind in {"execution_success", "executed"} and (
            wakeup := self.wakeup.get(prompt_id)
        ):
            wakeup.set()

    async def cancel(self, prompt_id: str) -> None:
        with self._db() as db:
            db.execute("UPDATE prompts SET cancelled=1 WHERE prompt_id=?", (prompt_id,))
        await self._request("POST", "/api/jobs/cancel", json={"job_ids": [prompt_id]})

    async def reconcile(self, prompt_id: str) -> PromptResult:
        current = self.result(prompt_id)
        if current.state == State.TERMINAL:
            return current
        row = self.read(prompt_id)
        job = await self._request("GET", f"/api/jobs/{prompt_id}", missing_ok=True)
        history = (
            await self._request("GET", f"/history/{prompt_id}", missing_ok=True)
        ).get(prompt_id)
        if history is not None:
            status = history.get("status") or {}
            messages = status.get("messages") or []
            errors = [
                (kind, data)
                for kind, data in messages
                if kind in {"execution_error", "execution_interrupted"}
            ]
            outputs = history.get("outputs") or {}
            targets = json.loads(row["targets_json"])
            if not status.get("completed") or errors:
                kind, data = (
                    errors[-1]
                    if errors
                    else ("ComfyUI did not complete the prompt", {})
                )
                message = str(data.get("exception_message") or kind)
                self._state(prompt_id, State.TERMINAL, error=message)
                if (
                    "out of memory" in message.lower()
                    or "outofmemory" in str(data.get("exception_type", "")).lower()
                ):
                    await self._request("POST", "/free", json=FREE_FLAGS)
            elif row["cancelled"]:
                self._state(prompt_id, State.TERMINAL, error="Prompt cancelled")
            elif not outputs or any(
                not any(outputs.get(target, {}).values()) for target in targets
            ):
                self._state(
                    prompt_id, State.TERMINAL, error="ComfyUI returned missing outputs"
                )
            else:
                self._state(prompt_id, State.TERMINAL, outputs)
        elif job.get("status") in {"in_progress", "running"}:
            self._state(prompt_id, State.RUNNING)
            if row["cancelled"]:
                await self.cancel(prompt_id)
        elif job.get("status") in {"pending", "queued"}:
            if current.state != State.RUNNING:
                self._state(prompt_id, State.ENQUEUED)
            if row["cancelled"]:
                await self.cancel(prompt_id)
        elif job.get("status") in {"failed", "cancelled", "completed"}:
            self._state(
                prompt_id,
                State.TERMINAL,
                error=f"ComfyUI job {job['status']} without usable history",
            )
        elif row["cancelled"]:
            self._state(
                prompt_id, State.TERMINAL, error="Cancelled prompt is no longer queued"
            )
        else:
            self._state(
                prompt_id, State.LIMBO, error="Prompt absent from queue and history"
            )
        return self.result(prompt_id)

    async def recover(self) -> None:
        """Cancel interrupted companion work, preserving any finished results."""
        with self._db() as db:
            pending = db.execute(
                "SELECT prompt_id FROM prompts WHERE state != ?", (State.TERMINAL,)
            ).fetchall()
        for row in pending:
            prompt_id = row["prompt_id"]
            result = await self.reconcile(prompt_id)
            if result.state != State.TERMINAL:
                await self.cancel(prompt_id)
                await self._wait(prompt_id)

    async def _wait(self, prompt_id: str) -> PromptResult:
        event = self.wakeup.setdefault(prompt_id, asyncio.Event())
        clock = asyncio.get_running_loop()
        deadline = clock.time() + self.timeout
        missing_since: float | None = None
        try:
            while clock.time() < deadline:
                current = self.result(prompt_id)
                if current.state == State.TERMINAL:
                    return current
                event.clear()
                try:
                    current = await self.reconcile(prompt_id)
                except (aiohttp.ClientError, TimeoutError):
                    await asyncio.sleep(self.interval)
                    continue
                if current.state == State.TERMINAL:
                    return current
                if current.state == State.LIMBO:
                    missing_since = (
                        clock.time() if missing_since is None else missing_since
                    )
                    if clock.time() - missing_since >= self.missing_grace:
                        return current
                else:
                    missing_since = None
                # State written by reconciliation is already observed above.
                event.clear()
                with suppress(TimeoutError):
                    await asyncio.wait_for(event.wait(), self.interval)
            self._state(prompt_id, State.LIMBO, error="ComfyUI prompt timed out")
            return self.result(prompt_id)
        finally:
            self.wakeup.pop(prompt_id, None)

    async def run(
        self, prompt: Json, targets: Sequence[str] = (), *, limbo_retries: int = 1
    ) -> PromptResult:
        for attempt in range(limbo_retries + 1):
            result = await self._submit(prompt, targets)
            if result.state != State.LIMBO:
                return result
            await self.cancel(result.prompt_id)
            cancelled = await self._wait(result.prompt_id)
            if (
                cancelled.succeeded
                or cancelled.state != State.TERMINAL
                or attempt == limbo_retries
            ):
                return cancelled
        raise ValueError("Invalid LIMBO retry count")

    async def _submit(self, prompt: Json, targets: Sequence[str]) -> PromptResult:
        client_id = await self.start()
        prompt_id = str(uuid4())
        with self._db() as db:
            db.execute(
                "INSERT INTO prompts(prompt_id,state,client_id,prompt_json,targets_json) VALUES(?,?,?,?,?)",
                (
                    prompt_id,
                    State.SUBMITTING,
                    client_id,
                    json_text(prompt),
                    json_text(targets),
                ),
            )
        payload: Json = {
            "prompt": prompt,
            "prompt_id": prompt_id,
            "client_id": client_id,
        }
        if targets:
            payload["partial_execution_targets"] = list(targets)
        try:
            try:
                posted = await self._request("POST", "/prompt", json=payload)
                if posted.get("prompt_id") != prompt_id:
                    self._state(
                        prompt_id,
                        State.LIMBO,
                        error="ComfyUI did not echo the journaled prompt ID",
                    )
                elif self.result(prompt_id).state == State.SUBMITTING:
                    self._state(prompt_id, State.ENQUEUED)
            except aiohttp.ClientResponseError as exc:
                state = State.TERMINAL if 400 <= exc.status < 500 else State.LIMBO
                self._state(
                    prompt_id,
                    state,
                    error=f"ComfyUI submission returned HTTP {exc.status}",
                )
            except (aiohttp.ClientError, TimeoutError):
                self._state(
                    prompt_id,
                    State.LIMBO,
                    error="ComfyUI submission outcome is unknown",
                )
            return await self._wait(prompt_id)
        except asyncio.CancelledError:
            try:
                await self.cancel(prompt_id)
                await self._wait(prompt_id)
            except (aiohttp.ClientError, TimeoutError):
                LOG.warning(
                    "Could not reconcile cancelled prompt %s", prompt_id, exc_info=True
                )
            raise

    async def fingerprint(self, prompt: Json, targets: Sequence[str]) -> Json:
        async with self.flush_lock:
            state = await self.runtime()
            request = {"prompt": prompt, "target_outputs": list(targets)}
            verdict = await self._bridge(
                "POST",
                "/fingerprint",
                json=request,
                timeout=aiohttp.ClientTimeout(total=None),
            )
            if verdict["boot_id"] != state["boot_id"]:
                raise RuntimeError("ComfyUI restarted during fingerprinting")
            attach = self.attached_boot != state["boot_id"]
            if verdict["comfy_cache_stale"] or (
                attach
                and (state["active_models_count"] or state["torch_reserved_free_bytes"])
            ):
                await self._flush_unlocked()
                verdict = await self._bridge(
                    "POST",
                    "/fingerprint",
                    json=request | {"mark_flushed": True},
                    timeout=aiohttp.ClientTimeout(total=None),
                )
                if (
                    verdict["boot_id"] != state["boot_id"]
                    or verdict["comfy_cache_stale"]
                ):
                    raise RuntimeError("ComfyUI changed during the cache flush")
            self.attached_boot = state["boot_id"]
            return verdict

    async def flush(self) -> None:
        """Unload models and reset ComfyUI execution cache via barrier under flush_lock."""
        async with self.flush_lock:
            await self._flush_unlocked()

    async def _flush_unlocked(self) -> None:
        await self._request("POST", "/free", json=FREE_FLAGS)
        sentinel = {
            "1": {"class_type": "PoiExploreBarrier", "inputs": {"token": str(uuid4())}}
        }
        result = await self.run(sentinel, ["1"])
        if not result.succeeded or result.outputs["1"].get("flushed") != [True]:
            raise RuntimeError(
                f"ComfyUI barrier failed: {result.error or result.outputs}"
            )
