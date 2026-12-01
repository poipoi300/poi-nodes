"""Three-party GPU admission and post-diffusion embedding placement."""

import asyncio
import ctypes
import logging
import subprocess
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from math import ceil
from typing import Protocol

from .cache import Json
from .media_index_client import MediaIndex

MIB = 1024**2
DIFFUSION_MARGIN = 1536 * MIB
EVICTION_RETRY_DELAYS = (0.25, 0.5)
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Memory:
    free: int
    used: int


class _NVMLMemory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]
    total: int
    free: int
    used: int


def nvml_memory() -> Memory | None:
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            raise OSError("NVML initialization failed")
        try:
            handle = ctypes.c_void_p()
            info = _NVMLMemory()
            if (
                nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0
                and nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)) == 0
            ):
                return Memory(info.free, info.used)
        finally:
            nvml.nvmlShutdown()
    except (OSError, AttributeError):
        pass
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        free, used = map(int, line.strip().split(","))
        return Memory(free * MIB, used * MIB)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class ViewerYield(Protocol):
    @property
    def attached(self) -> bool: ...
    @property
    def budget(self) -> int | None: ...
    async def yield_gpu(self, evict_to_mib: int | None) -> None: ...
    def release_gpu(self) -> None: ...


@dataclass
class WorkflowUsage:
    cold_peak_bytes: int
    duration_seconds: float
    warm_headroom_bytes: int = 0


@dataclass(frozen=True)
class ResidentWeights:
    workflow: str
    boot_id: str | None
    model_count: int
    bytes: int


class GPUCoordinator:
    def __init__(
        self,
        media: MediaIndex,
        runtime: Callable[[], Awaitable[Json]],
        *,
        initial_peak: int,
        unload_models: Callable[[], Awaitable[None]] | None = None,
        probe: Callable[[], Memory | None] = nvml_memory,
        renew_interval: float = 10,
        sample_interval: float = 0.5,
    ):
        self.media = media
        self.runtime = runtime
        self.initial_peak = initial_peak
        self.unload_models = unload_models
        self.probe = probe
        self.renew_interval = renew_interval
        self.sample_interval = sample_interval
        self.workflows: dict[str, WorkflowUsage] = {}
        self.resident_weights: ResidentWeights | None = None
        self.admission = asyncio.Lock()

    async def memory(self) -> Memory | None:
        return await asyncio.to_thread(self.probe)

    def required_headroom(self, workflow: str, state: Json) -> tuple[int, bool]:
        usage = self.workflows.get(workflow)
        cold = usage.cold_peak_bytes if usage else self.initial_peak
        resident = self.resident_weights
        if resident is not None and (
            resident.boot_id != state.get("boot_id")
            or state["active_models_count"] < resident.model_count
        ):
            self.resident_weights = resident = None
        if resident is not None and resident.workflow == workflow:
            warm_peak = usage.warm_headroom_bytes if usage else 0
            return max(0, cold - resident.bytes, warm_peak) + DIFFUSION_MARGIN, True
        return cold + DIFFUSION_MARGIN, False

    async def measured_headroom(self) -> tuple[Memory, Json, int]:
        state = await self.runtime()
        memory = await self.memory()
        if memory is None:
            raise RuntimeError("NVML could not measure diffusion headroom")
        return memory, state, memory.free + int(state["torch_reserved_free_bytes"])

    async def acquire_lease(self) -> str:
        lease = await self.media.evict()
        for delay in EVICTION_RETRY_DELAYS:
            if lease:
                break
            await asyncio.sleep(delay)
            lease = await self.media.evict()
        if not lease:
            raise RuntimeError("media-index GPU is busy")
        return lease

    @asynccontextmanager
    async def diffuse(
        self, workflow: str, viewer: ViewerYield | None = None
    ) -> AsyncIterator[None]:
        async with self.admission:
            viewer_yielded = False
            lease = None
            monitor = None
            clock = asyncio.get_running_loop()
            high_water = 0

            try:
                evict = None
                if viewer is not None and viewer.attached:
                    _, state, available = await self.measured_headroom()
                    required, _ = self.required_headroom(workflow, state)
                    shortfall = max(0, required - available)
                    budget = viewer.budget
                    if shortfall and budget is not None:
                        # Round down to a MiB and keep a small buffer against repeated evictions.
                        evict = max(0, (budget // MIB) - ceil(shortfall / MIB) - 64)
                if viewer is not None:
                    viewer_yielded = True
                    await viewer.yield_gpu(evict)

                lease = await self.acquire_lease()
                before, state, available = await self.measured_headroom()
                required, warm = self.required_headroom(workflow, state)
                if (
                    available < required
                    and not warm
                    and state["active_models_count"] > 0
                    and self.unload_models is not None
                ):
                    self.resident_weights = None
                    await self.unload_models()
                    before, state, available = await self.measured_headroom()
                    required, warm = self.required_headroom(workflow, state)
                if available < required:
                    raise RuntimeError("Insufficient GPU memory for diffusion")
                if not warm:
                    self.resident_weights = None
                start = clock.time()

                async def monitor_gpu(lease_id: str) -> None:
                    nonlocal high_water
                    renew_at = clock.time() + self.renew_interval
                    while True:
                        reading = await self.memory()
                        if reading is not None:
                            high_water = max(high_water, reading.used - before.used)
                        if clock.time() >= renew_at:
                            try:
                                async with asyncio.timeout(
                                    max(self.renew_interval, 2.0)
                                ):
                                    await self.media.renew(lease_id)
                            except Exception:
                                LOG.warning(
                                    "media-index GPU lease renewal failed",
                                    exc_info=True,
                                )
                            renew_at = clock.time() + self.renew_interval
                        await asyncio.sleep(
                            min(self.sample_interval, self.renew_interval)
                        )

                monitor = asyncio.create_task(monitor_gpu(lease))
                yield
                try:
                    after, end_state, _ = await self.measured_headroom()
                    high_water = max(high_water, after.used - before.used)
                    usage = self.workflows.setdefault(
                        workflow, WorkflowUsage(self.initial_peak, 0)
                    )
                    usage.duration_seconds = clock.time() - start
                    reserved = int(state["torch_reserved_free_bytes"])
                    if warm:
                        usage.warm_headroom_bytes = max(
                            usage.warm_headroom_bytes, high_water + reserved
                        )
                    elif not state["active_models_count"]:
                        usage.cold_peak_bytes = max(
                            usage.cold_peak_bytes, high_water + reserved
                        )
                        if end_state["active_models_count"] > 0 and end_state.get(
                            "boot_id"
                        ) == state.get("boot_id"):
                            # Allocator slack is already included in available headroom.
                            resident = max(
                                0,
                                after.used
                                - before.used
                                + reserved
                                - int(end_state["torch_reserved_free_bytes"]),
                            )
                            self.resident_weights = ResidentWeights(
                                workflow,
                                state.get("boot_id"),
                                end_state["active_models_count"],
                                resident,
                            )
                    if not end_state["active_models_count"] or end_state.get(
                        "boot_id"
                    ) != state.get("boot_id"):
                        self.resident_weights = None
                except Exception:
                    self.resident_weights = None
                    LOG.warning("Could not record diffusion GPU usage", exc_info=True)
            finally:
                if monitor is not None:
                    monitor.cancel()
                    try:
                        await monitor
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        LOG.warning("GPU monitoring failed", exc_info=True)
                try:
                    if lease:
                        await self.media.release(lease)
                except Exception:
                    LOG.warning("media-index GPU lease release failed", exc_info=True)
                finally:
                    if viewer is not None and viewer_yielded:
                        viewer.release_gpu()

    async def embed(self, paths: list[str]) -> Json:
        state = await self.runtime()
        if state["queue_running_ids"] or state["queue_pending_ids"]:
            return await self.media.embed_images(paths, "cpu")
        memory = await self.memory()
        if memory is None:
            return await self.media.embed_images(paths, "cpu")
        status = await self.media.status()
        peak = int(status["gpu"]["peak_vram_mib"]) * MIB
        device = "gpu" if peak > 0 and memory.free >= peak + 2048 * MIB else "cpu"
        return await self.media.embed_images(paths, device)
