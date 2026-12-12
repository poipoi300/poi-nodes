"""Deterministic workflow VRAM and RAM estimation for Spatial Settings nodes.

Pure Python standard library with lazy ComfyUI `folder_paths` resolution so the
module works identically inside ComfyUI and standalone in unit tests.
"""

from __future__ import annotations

import math
import ntpath
import os
import re
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_VRAM_MIB = 262_144
MAX_RAM_MIB = 1_048_576
CUDA_OVERHEAD_MIB = 512

_MIN_SIDE = 64
_MAX_SIDE = 8192
_MAX_BATCH = 64
_MAX_UPSCALE = 4.0

_INLINE_LORA_RE = re.compile(r"<lora:([^:>]+)(?::[^>]*)?>", re.IGNORECASE)
_FP8_RE = re.compile(
    r"(?:^|[^a-z0-9])(fp8[a-z0-9]*|e4m3(?:fn(?:uz)?)?|e5m2(?:fn)?|q[4568](?:_[a-z0-9]+)?|gguf)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_ANIMA_RE = re.compile(r"(?:^|[^a-z0-9])(anima|miaomiao)(?:[0-9._-]|[^a-z0-9]|$)", re.IGNORECASE)
_KONTEXT_RE = re.compile(r"(?:^|[^a-z0-9])kontext(?:[0-9._-]|[^a-z0-9]|$)", re.IGNORECASE)
_FLUX_RE = re.compile(r"(?:^|[^a-z0-9])flux(?:[0-9._-]|[^a-z0-9]|$)", re.IGNORECASE)
_DIT_LARGE_RE = re.compile(r"(?:^|[^a-z0-9])(qwen|wan|sd3|sd3\.5|hunyuan)(?:[0-9._-]|[^a-z0-9]|$)", re.IGNORECASE)
_SDXL_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:sdxl|pony|illustrious|noobai|wai)[a-z0-9]*"
    r"|illustrious"
    r"|(?:^|[^a-z0-9])xl(?:[0-9._-]|[^a-z0-9]|$)"
    r"|[a-z0-9]xl(?:[0-9]|v\d|[^a-z0-9]|$)",
    re.IGNORECASE,
)
_SD1_RE = re.compile(r"(?:^|[^a-z0-9])(sd1|sd15|sd1\.5|v1-5|v1\.5)(?:[^a-z0-9]|$)", re.IGNORECASE)
_T5_RE = re.compile(r"(?:^|[^a-z0-9])(?:um)?t5[-_]?xxl", re.IGNORECASE)
_ASPECT_DIM_RE = re.compile(r"(\d{3,4})\s*[xX\u00d7]\s*(\d{3,4})")

ModelPathResolver = Callable[[str, str], str | None]


@dataclass(frozen=True)
class ResourceEstimate:
    ckpt_vram_mib: int
    workflow_peak_vram_mib: int
    ram_mib: int
    gpu_exclusive: bool
    source: str
    model_family: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ckpt_vram_mib": self.ckpt_vram_mib,
            "workflow_peak_vram_mib": self.workflow_peak_vram_mib,
            "ram_mib": self.ram_mib,
            "gpu_exclusive": self.gpu_exclusive,
            "source": self.source,
            "model_family": self.model_family,
        }


def strict_nonneg_int(value: Any, *, field: str, maximum: int) -> int:
    """Validate a non-negative integer while rejecting booleans, strings, and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {type(value).__name__}")
    if value < 0 or value > maximum:
        raise ValueError(f"{field} must be in 0..={maximum}, got {value}")
    return value


def strict_bool(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean, got {type(value).__name__}")
    return value


def _is_link(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)


def _literal_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


def _literal_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return round(value)
    return None


def _literal_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            converted = float(value)
        except OverflowError:
            return None
        if math.isfinite(converted):
            return converted
    return None


def _node_sort_key(node_id: Any) -> tuple[int, int, str]:
    text = str(node_id)
    try:
        return (0, int(text), text)
    except ValueError:
        return (1, 0, text)


def _round_up(value: int, multiple: int) -> int:
    if value <= 0:
        return 0
    return ((value + multiple - 1) // multiple) * multiple


def classify_model_family(names: list[str]) -> tuple[str, int, int]:
    """Return `(family, base_ckpt_mib, activation_mib_per_mp)` from model filenames."""
    joined = " ".join(names)
    is_quant = bool(_FP8_RE.search(joined))

    if _ANIMA_RE.search(joined):
        return ("Anima", 7500, 1800)
    if _KONTEXT_RE.search(joined):
        return ("Kontext", 12500 if is_quant else 23500, 2600)
    if _FLUX_RE.search(joined):
        return ("Flux", 11500 if is_quant else 22000, 2400)
    if _DIT_LARGE_RE.search(joined):
        return ("DiT-Large", 9500 if is_quant else 15000, 2200)
    # Strip known T5-XXL encoder names before testing SDXL so `t5xxl` never collides with `xl`.
    cleaned_for_sd = _T5_RE.sub(" ", joined)
    if _SDXL_RE.search(cleaned_for_sd):
        return ("SDXL", 6800, 1600)
    if _SD1_RE.search(cleaned_for_sd):
        return ("SD1", 2200, 800)
    return ("Unknown", 6800, 1600)


def _is_safe_relative_model_name(name: str) -> bool:
    if not name or "\0" in name:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in name):
        return False
    if name.startswith(("/", "\\")) or ntpath.isabs(name) or ntpath.splitdrive(name)[0]:
        return False
    return ".." not in name.replace("\\", "/").split("/")


def _is_contained_regular_file(roots: list[str], candidate_path: str) -> bool:
    abs_cand = os.path.normcase(os.path.abspath(candidate_path))
    real_cand = os.path.normcase(os.path.realpath(candidate_path))
    contained = False
    for root in roots:
        abs_root = os.path.normcase(os.path.abspath(root))
        real_root = os.path.normcase(os.path.realpath(root))
        try:
            if os.path.commonpath((abs_root, abs_cand)) == abs_root:
                contained = True
                break
        except ValueError:
            pass
        try:
            if os.path.commonpath((real_root, real_cand)) == real_root:
                contained = True
                break
        except ValueError:
            pass
    if not contained:
        return False
    try:
        st = Path(candidate_path).stat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


def default_comfy_model_resolver(folder_paths_module: Any | None = None) -> ModelPathResolver | None:
    """Lazily bind ComfyUI's `folder_paths.get_full_path` if running inside ComfyUI."""
    if folder_paths_module is None:
        try:
            import folder_paths as folder_paths_module  # type: ignore[import-not-found]
        except Exception:
            return None

    fallback_keys: dict[str, tuple[str, ...]] = {
        "checkpoints": ("checkpoints",),
        "unet": ("diffusion_models", "unet"),
        "clip": ("text_encoders", "clip"),
        "vae": ("vae",),
        "controlnet": ("controlnet",),
        "loras": ("loras",),
        "upscale_models": ("upscale_models",),
    }

    def resolve(folder_key: str, filename: str) -> str | None:
        if not isinstance(filename, str) or not _is_safe_relative_model_name(filename):
            return None
        normalized = filename.replace("\\", "/")
        candidates = (normalized,) if normalized == filename else (normalized, filename)
        for key in fallback_keys.get(folder_key, (folder_key,)):
            try:
                raw_roots = folder_paths_module.get_folder_paths(key)
            except Exception:
                continue
            roots = [r for r in raw_roots if isinstance(r, str) and r] if isinstance(raw_roots, (list, tuple)) else []
            if not roots:
                continue
            for cand in candidates:
                try:
                    full = folder_paths_module.get_full_path(key, cand)
                except Exception:
                    continue
                if isinstance(full, str) and full and _is_contained_regular_file(roots, full):
                    return full
        return None

    return resolve


@dataclass
class _GraphSignals:
    models: list[tuple[str, str, str | None]]  # (folder_key, filename, weight_dtype)
    primary_model_names: list[str]
    has_bundled_checkpoint: bool
    separate_clips: list[str]
    controlnets: int
    lllites: int
    loras: list[str]
    upscalers: int
    width: int
    height: int
    batch_size: int
    upscale_factor: float


def _inspect_prompt(prompt: Mapping[str, Any] | None) -> _GraphSignals:
    models: list[tuple[str, str, str | None]] = []
    seen_models: set[tuple[str, str]] = set()
    primary_names: list[str] = []
    has_bundled_checkpoint = False
    separate_clips: list[str] = []
    controlnets = 0
    lllites = 0
    loras: list[str] = []
    seen_loras: set[str] = set()
    upscalers = 0

    width = 1024
    height = 1024
    batch_size = 1
    found_latent = False
    upscale_factor = 1.0
    latent_upscale_targets: list[tuple[int, int]] = []

    if not isinstance(prompt, Mapping):
        return _GraphSignals(
            models=[],
            primary_model_names=[],
            has_bundled_checkpoint=False,
            separate_clips=[],
            controlnets=0,
            lllites=0,
            loras=[],
            upscalers=0,
            width=width,
            height=height,
            batch_size=batch_size,
            upscale_factor=upscale_factor,
        )

    def add_model(folder: str, raw_name: Any, dtype: str | None = None) -> str | None:
        name = _literal_str(raw_name)
        if not name:
            return None
        key = (folder, name)
        if key not in seen_models:
            seen_models.add(key)
            models.append((folder, name, dtype))
        return name

    def add_lora(raw_name: Any) -> None:
        name = _literal_str(raw_name)
        if not name:
            return
        low = name.replace("\\", "/").lower()
        if low in ("none", "off", "null"):
            return
        if low not in seen_loras:
            seen_loras.add(low)
            loras.append(name)
            add_model("loras", name)

    for node_id in sorted(prompt.keys(), key=_node_sort_key):
        node = prompt.get(node_id)
        if not isinstance(node, Mapping):
            continue
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(class_type, str) or not isinstance(inputs, Mapping):
            continue

        if class_type in (
            "CheckpointLoaderSimple",
            "CheckpointLoader",
            "ImageOnlyCheckpointLoader",
        ):
            if name := add_model("checkpoints", inputs.get("ckpt_name")):
                primary_names.append(name)
                has_bundled_checkpoint = True
        elif class_type in ("UNETLoader", "UnetLoaderGGUF", "GGUFLoader", "DiffusionModelLoader"):
            dtype = _literal_str(inputs.get("weight_dtype"))
            raw = inputs.get("unet_name") or inputs.get("model_name") or inputs.get("gguf_name")
            if name := add_model("unet", raw, dtype=dtype):
                primary_names.append(name)
        elif class_type in ("CLIPLoader", "DualCLIPLoader", "TripleCLIPLoader"):
            separate_clips.extend(
                name
                for key in ("clip_name", "clip_name1", "clip_name2", "clip_name3")
                if (name := add_model("clip", inputs.get(key)))
            )
        elif class_type == "VAELoader":
            add_model("vae", inputs.get("vae_name"))
        elif class_type == "ControlNetLoader":
            if add_model("controlnet", inputs.get("control_net_name")):
                controlnets += 1
        elif class_type == "AnimaLLLiteApply_sdscripts" or "lllite_name" in inputs:
            if add_model("controlnet", inputs.get("lllite_name")):
                lllites += 1
        elif class_type in ("LoraLoader", "LoraLoaderModelOnly"):
            add_lora(inputs.get("lora_name"))
        elif class_type == "Power Lora Loader (rgthree)":
            for key, val in sorted(inputs.items()):
                if key.startswith("lora_") and isinstance(val, Mapping) and val.get("on") is True:
                    add_lora(val.get("lora"))
        elif class_type == "UpscaleModelLoader" and add_model("upscale_models", inputs.get("model_name")):
            upscalers += 1

        # Inline <lora:name:strength> tags inside literal prompt inputs.
        for val in inputs.values():
            if isinstance(val, str) and "<lora:" in val.lower():
                for match in _INLINE_LORA_RE.finditer(val):
                    add_lora(match.group(1))

        # Latent dimensions & batch size (first valid latent node wins deterministically).
        if not found_latent and class_type in (
            "EmptyLatentImage",
            "EmptySD3LatentImage",
            "EmptyFlux2LatentImage",
            "EmptyHunyuanLatentVideo",
        ):
            w = _literal_int(inputs.get("width"))
            h = _literal_int(inputs.get("height"))
            b = _literal_int(inputs.get("batch_size"))
            if w is not None and h is not None:
                width = max(_MIN_SIDE, min(_MAX_SIDE, w))
                height = max(_MIN_SIDE, min(_MAX_SIDE, h))
                found_latent = True
            if b is not None:
                batch_size = max(1, min(_MAX_BATCH, b))
        elif not found_latent and class_type == "SDXLAspectRatio":
            aspect = _literal_str(inputs.get("aspect_ratio"))
            if aspect:
                m = _ASPECT_DIM_RE.search(aspect)
                if m:
                    width = max(_MIN_SIDE, min(_MAX_SIDE, int(m.group(1))))
                    height = max(_MIN_SIDE, min(_MAX_SIDE, int(m.group(2))))
                    found_latent = True
            b = _literal_int(inputs.get("batch_size"))
            if b is not None:
                batch_size = max(1, min(_MAX_BATCH, b))

        if class_type == "LatentUpscaleBy":
            sb = _literal_float(inputs.get("scale_by"))
            if sb is not None and sb > 1.0:
                upscale_factor = max(upscale_factor, min(_MAX_UPSCALE, sb))
        elif class_type == "LatentUpscale":
            uw = _literal_int(inputs.get("width"))
            uh = _literal_int(inputs.get("height"))
            if uw is not None and uh is not None and uw > 0 and uh > 0:
                latent_upscale_targets.append((min(_MAX_SIDE, uw), min(_MAX_SIDE, uh)))
        elif class_type == "ImageUpscaleWithModel":
            upscale_factor = max(upscale_factor, 1.5)

    for uw, uh in latent_upscale_targets:
        ratio = math.sqrt(max(1.0, (uw * uh) / float(width * height)))
        upscale_factor = max(upscale_factor, min(_MAX_UPSCALE, ratio))

    return _GraphSignals(
        models=models,
        primary_model_names=primary_names,
        has_bundled_checkpoint=has_bundled_checkpoint,
        separate_clips=separate_clips,
        controlnets=controlnets,
        lllites=lllites,
        loras=loras,
        upscalers=upscalers,
        width=width,
        height=height,
        batch_size=batch_size,
        upscale_factor=upscale_factor,
    )


def _dtype_factor(filename: str, weight_dtype: str | None) -> float:
    low = filename.lower()
    if low.endswith(".gguf"):
        return 1.10
    if weight_dtype and "fp8" in weight_dtype.lower() and not _FP8_RE.search(filename):
        return 0.55
    return 1.05


def _heuristic_ckpt_mib(signals: _GraphSignals, base_ckpt_mib: int) -> int:
    total = base_ckpt_mib
    total += signals.controlnets * 1400
    total += signals.lllites * 600
    total += len(signals.loras) * 180
    total += signals.upscalers * 600
    if not signals.has_bundled_checkpoint and signals.separate_clips:
        for clip in signals.separate_clips:
            if _T5_RE.search(clip):
                total += 4500 if _FP8_RE.search(clip) else 9500
            else:
                total += 1400
    return min(MAX_VRAM_MIB, _round_up(total, 64))


def estimate_workflow_resources(
    prompt: Mapping[str, Any] | None,
    *,
    ckpt_vram_mib: int = 0,
    workflow_peak_vram_mib: int = 0,
    ram_mib: int = 0,
    gpu_exclusive: bool = False,
    model_path_resolver: ModelPathResolver | None = None,
) -> ResourceEstimate:
    """Estimate checkpoint VRAM, peak workflow VRAM, and host RAM in MiB."""
    override_ckpt = strict_nonneg_int(ckpt_vram_mib, field="ckpt_vram_mib", maximum=MAX_VRAM_MIB)
    override_peak = strict_nonneg_int(workflow_peak_vram_mib, field="workflow_peak_vram_mib", maximum=MAX_VRAM_MIB)
    override_ram = strict_nonneg_int(ram_mib, field="ram_mib", maximum=MAX_RAM_MIB)
    exclusive = strict_bool(gpu_exclusive, field="gpu_exclusive")

    signals = _inspect_prompt(prompt)
    family, base_ckpt, act_per_mp = classify_model_family(
        signals.primary_model_names or [name for _, name, _ in signals.models]
    )

    source = "heuristic"
    if override_ckpt > 0:
        resolved_ckpt = override_ckpt
        source = "explicit"
    else:
        file_stat_mib = 0.0
        matched_primary = False
        if model_path_resolver is not None:
            for folder, filename, dtype in signals.models:
                full = model_path_resolver(folder, filename)
                if not full:
                    continue
                try:
                    size_bytes = Path(full).stat().st_size
                except OSError:
                    continue
                if size_bytes <= 0:
                    continue
                size_mib = size_bytes / (1024.0 * 1024.0)
                file_stat_mib += size_mib * _dtype_factor(filename, dtype)
                if folder in ("checkpoints", "unet"):
                    matched_primary = True
        if matched_primary and file_stat_mib > 0.0:
            resolved_ckpt = min(MAX_VRAM_MIB, _round_up(math.ceil(file_stat_mib), 64))
            source = "file_stat"
        else:
            resolved_ckpt = _heuristic_ckpt_mib(signals, base_ckpt)
            source = "heuristic"

    if override_peak > 0:
        resolved_peak = min(MAX_VRAM_MIB, max(resolved_ckpt, override_peak))
        if override_ckpt == 0 and source != "file_stat":
            source = "explicit"
    else:
        megapixels = max(0.25, (signals.width * signals.height) / float(1024 * 1024))
        activation_mib = math.ceil(megapixels * signals.batch_size * act_per_mp * signals.upscale_factor)
        resolved_peak = min(
            MAX_VRAM_MIB,
            _round_up(resolved_ckpt + activation_mib + CUDA_OVERHEAD_MIB, 64),
        )

    if override_ram > 0:
        resolved_ram = override_ram
    else:
        resolved_ram = min(
            MAX_RAM_MIB,
            _round_up(max(2048, math.ceil(resolved_ckpt * 1.25)), 128),
        )

    return ResourceEstimate(
        ckpt_vram_mib=resolved_ckpt,
        workflow_peak_vram_mib=resolved_peak,
        ram_mib=resolved_ram,
        gpu_exclusive=exclusive,
        source=source,
        model_family=family,
    )


def heuristic_vram_floor(prompt: Mapping[str, Any] | None) -> int:
    """Conservative minimum peak VRAM floor to guard against untrusted low overrides."""
    est = estimate_workflow_resources(prompt)
    return max(1024, _round_up(math.ceil(est.workflow_peak_vram_mib * 0.5), 64))
