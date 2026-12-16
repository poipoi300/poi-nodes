"""Async media-index v1 client over its local NDJSON socket."""

import asyncio
import json
from pathlib import Path

from .cache import Json, json_text


class MediaIndexError(RuntimeError):
    pass


class MediaIndex:
    def __init__(self, socket: Path, timeout: float = 120):
        self.socket = socket
        self.timeout = timeout

    async def request(self, command: str, **payload: object) -> Json:
        frame = json_text({"cmd": command, **payload}).encode() + b"\n"
        if len(frame) > 16 * 1024**2:
            raise ValueError("media-index request exceeds the v1 framing limit")
        async with asyncio.timeout(self.timeout):
            reader, writer = await asyncio.open_unix_connection(
                self.socket, limit=256 * 1024**2
            )
            try:
                writer.write(frame)
                await writer.drain()
                line = await reader.readline()
                if not line.endswith(b"\n"):
                    raise MediaIndexError(
                        "media-index closed without a complete response"
                    )
                result: Json = json.loads(line)
            finally:
                writer.close()
                await writer.wait_closed()
        if result.get("protocol_version") != 1:
            raise MediaIndexError("Unsupported media-index protocol")
        if result.get("ok") is not True:
            error = result.get("error", {})
            raise MediaIndexError(f"{error.get('code')}: {error.get('message')}")
        return result

    async def status(self) -> Json:
        return await self.request("status")

    async def embed_images(self, paths: list[str], device: str = "cpu") -> Json:
        return await self.request(
            "embed_images", paths=paths, pool="mean", persist=False, device=device
        )

    async def evict(self) -> str | None:
        result = await self.request(
            "gpu_evict_if_idle",
            client="explorer",
            wait_s=5.0,
            ttl_s=30.0,
            active_job=True,
        )
        return result.get("lease_id")

    async def renew(self, lease_id: str) -> None:
        await self.request("gpu_renew", lease_id=lease_id, ttl_s=30.0, active_job=True)

    async def release(self, lease_id: str) -> None:
        await self.request("gpu_release", lease_id=lease_id)
