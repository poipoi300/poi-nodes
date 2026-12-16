"""Generalized Spatial Settings & Channel Publisher ComfyUI nodes.

Emits core output directory hints, expected GPU/RAM resource consumption, and
plugin-namespaced channel payloads so any external spatial viewer or plugin
ecosystem can subscribe cleanly without hardcoding plugin-specific widgets.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .spatial_vram import (
    MAX_RAM_MIB,
    MAX_VRAM_MIB,
    ModelPathResolver,
    _is_link,
    _node_sort_key,
    default_comfy_model_resolver,
    estimate_workflow_resources,
    strict_bool,
    strict_nonneg_int,
)

SCHEMA_VERSION = 1
EXTRA_PNGINFO_KEY = "spatial_settings"
NODE_TYPE_SETTINGS = "PoiSpatialSettings"
NODE_TYPE_CHANNEL = "PoiSpatialChannel"
CHANNEL_IO_TYPE = "POI_SPATIAL_CHANNELS"

MAX_CHANNELS = 32
MAX_CHANNELS_JSON_BYTES = 16_384
MAX_EXTRA_JSON_BYTES = 65_536
MAX_CHANNEL_CHAIN_HOPS = 64
MAX_NODE_ID_LEN = 64
MAX_JSON_DEPTH = 6

# Frozen widget ordering for deterministic ComfyUI UI `workflow.nodes` decoding.
SETTINGS_INPUT_FIELD_NAMES: tuple[str, ...] = (
    "output_base_folder",
    "output_subfolder",
    "filename_prefix",
    "ckpt_vram_mib",
    "workflow_peak_vram_mib",
    "ram_mib",
    "gpu_exclusive",
    "channels_json",
)

CHANNEL_INPUT_FIELD_NAMES: tuple[str, ...] = (
    "namespace",
    "payload_json",
    "enabled",
)

_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_DATE_MACRO_RE = re.compile(r"%date:([^%]*)%")
_DATE_FORMAT_ALLOW_RE = re.compile(r"^[yMdHms_-]+$")
_WIN_ILLEGAL_CHARS = frozenset('<>:"|?*\\')
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_BIDI_CHARS = frozenset(
    {
        "\u061c",
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
    }
)
_DATE_TOKEN_MAP: tuple[tuple[str, str], ...] = (
    ("yyyy", "%Y"),
    ("yy", "%y"),
    ("MM", "%m"),
    ("dd", "%d"),
    ("HH", "%H"),
    ("hh", "%I"),
    ("mm", "%M"),
    ("ss", "%S"),
)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _has_control_or_bidi(text: str, *, allow_whitespace_controls: bool = False) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20:
            if allow_whitespace_controls and ch in ("\t", "\n", "\r"):
                continue
            return True
        if code == 0x7F or 0x80 <= code <= 0x9F or ch in _BIDI_CHARS:
            return True
    return False


def _is_unc_or_device_path(raw: str) -> bool:
    return raw.startswith(("\\\\", "//"))


def expand_date_tokens(text: str, *, now: _dt.datetime | None = None) -> str:
    """Expand ComfyUI `%date:FORMAT%` tokens strictly before path validation.

    Only format strings matching `^[yMdHms_-]+$` are permitted so date macros
    can never inject `.`, `..`, `/`, `\\`, `:`, or drive prefixes.
    """
    if "%date:" not in text:
        return text
    stamp = now if now is not None else _dt.datetime.now()

    def replace_match(match: re.Match[str]) -> str:
        fmt = match.group(1)
        if not fmt or not _DATE_FORMAT_ALLOW_RE.fullmatch(fmt):
            raise ValueError(f"Invalid %date:...% format {fmt!r}: only characters [yMdHms_-] are allowed")
        rendered = fmt
        for src, strftime_code in _DATE_TOKEN_MAP:
            rendered = rendered.replace(src, stamp.strftime(strftime_code))
        return rendered

    expanded = _DATE_MACRO_RE.sub(replace_match, text)
    if "%date:" in expanded:
        raise ValueError("Malformed unclosed %date:...% macro")
    return expanded


def validate_path_segment(segment: str, *, field: str) -> str:
    if not segment:
        raise ValueError(f"{field} contains an empty path segment")
    if segment in (".", ".."):
        raise ValueError(f"{field} must not contain '.' or '..' traversal segments")
    if _has_control_or_bidi(segment):
        raise ValueError(f"{field} contains disallowed control or BiDi characters")
    if any(ch in _WIN_ILLEGAL_CHARS for ch in segment) or "/" in segment:
        raise ValueError(f"{field} segment {segment!r} contains illegal path characters")
    if segment.endswith((" ", ".")):
        raise ValueError(f"{field} segment {segment!r} must not end with space or dot")
    stem = segment.split(".", 1)[0].rstrip(" ").upper()
    if stem in _WIN_RESERVED_NAMES:
        raise ValueError(f"{field} segment {segment!r} uses a reserved Windows device name")
    return segment


def validate_subpath(raw: str, *, field: str, now: _dt.datetime | None = None) -> list[str]:
    """Expand allowed `%date:...%` tokens first, then strictly validate POSIX segments."""
    if not isinstance(raw, str):
        raise ValueError(f"{field} must be a string")
    if _has_control_or_bidi(raw):
        raise ValueError(f"{field} contains disallowed control or BiDi characters")
    stripped = raw.strip()
    if not stripped:
        return []
    if _is_unc_or_device_path(stripped) or stripped.startswith(("/", "\\")):
        raise ValueError(f"{field} must be a relative subpath, not absolute or UNC")
    if "\\" in stripped:
        raise ValueError(f"{field} must use '/' separators (backslashes are disallowed)")
    expanded = expand_date_tokens(stripped, now=now)
    if _is_unc_or_device_path(expanded) or expanded.startswith("/"):
        raise ValueError(f"{field} expanded to an absolute or UNC path")
    parts = expanded.split("/")
    return [validate_path_segment(part, field=field) for part in parts]


def validate_filename_prefix(raw: str, *, now: _dt.datetime | None = None) -> str:
    if not isinstance(raw, str):
        raise ValueError("filename_prefix must be a string")
    if _has_control_or_bidi(raw):
        raise ValueError("filename_prefix contains disallowed control or BiDi characters")
    stripped = raw.strip()
    if not stripped:
        return "spatial_live"
    parts = validate_subpath(stripped, field="filename_prefix", now=now)
    return "/".join(parts)


def _is_windows_drive_abs(path: str) -> bool:
    return len(path) >= 3 and path[0].isascii() and path[0].isalpha() and path[1] == ":" and path[2] in ("/", "\\")


def _is_posix_abs(path: str) -> bool:
    return path.startswith("/") and not path.startswith("//")


def _is_abs_any_os(path: str) -> bool:
    return _is_posix_abs(path) or _is_windows_drive_abs(path)


def _is_native_abs(path: str) -> bool:
    return _is_windows_drive_abs(path) if os.name == "nt" else _is_posix_abs(path)


def validate_base_folder(raw: str, *, field: str = "output_base_folder") -> str:
    """Validate `output_base_folder` without running `%date:` expansion."""
    if not isinstance(raw, str):
        raise ValueError(f"{field} must be a string")
    if _has_control_or_bidi(raw):
        raise ValueError(f"{field} contains disallowed control or BiDi characters")
    stripped = raw.strip()
    if not stripped:
        return ""
    if _is_unc_or_device_path(stripped) or stripped.startswith("\\"):
        raise ValueError(f"{field} must not be a UNC, device, or backslash-rooted path")
    if "%date:" in stripped.lower():
        raise ValueError(f"{field} must not contain %date:...% macros")
    # Reject drive-relative Windows paths such as `C:` or `C:foo`.
    if (
        len(stripped) >= 2
        and stripped[0].isascii()
        and stripped[0].isalpha()
        and stripped[1] == ":"
        and (len(stripped) == 2 or stripped[2] not in ("/", "\\"))
    ):
        raise ValueError(f"{field} must not be a drive-relative path")

    if _is_windows_drive_abs(stripped):
        tail = stripped[3:].rstrip("/\\")
        if tail:
            for part in re.split(r"[/\\]", tail):
                validate_path_segment(part, field=field)
        return stripped

    if _is_posix_abs(stripped):
        tail = stripped[1:].rstrip("/")
        if tail:
            for part in tail.split("/"):
                validate_path_segment(part, field=field)
        return stripped

    # Relative base folder: validate strictly through `validate_subpath` (no `%date:` allowed above).
    parts = validate_subpath(stripped, field=field)
    return "/".join(parts)


def validate_channel_namespace(namespace: Any) -> str:
    if not isinstance(namespace, str):
        raise ValueError("channel namespace must be a string")
    if not _NAMESPACE_RE.fullmatch(namespace):
        raise ValueError(f"Invalid channel namespace {namespace!r}: expected lowercase [a-z0-9][a-z0-9._-]{{0,63}}")
    return namespace


def _check_json_value(value: Any, *, depth: int) -> Any:
    if depth > MAX_JSON_DEPTH:
        raise ValueError(f"Channel payload exceeds maximum nesting depth ({MAX_JSON_DEPTH})")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not (value == value and value not in (float("inf"), float("-inf"))):
            raise ValueError("Channel payload contains non-finite float")
        return value
    if isinstance(value, str):
        if _has_control_or_bidi(value, allow_whitespace_controls=True):
            raise ValueError("Channel payload string contains disallowed control/BiDi characters")
        return value
    if isinstance(value, list):
        return [_check_json_value(item, depth=depth + 1) for item in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str) or _has_control_or_bidi(k):
                raise ValueError("Channel payload keys must be safe strings")
            out[k] = _check_json_value(v, depth=depth + 1)
        return out
    raise ValueError(f"Unsupported value type in channel payload: {type(value).__name__}")


def parse_single_channel_payload(raw_json: str) -> dict[str, Any]:
    if not isinstance(raw_json, str):
        raise ValueError("payload_json must be a string")
    stripped = raw_json.strip()
    if not stripped:
        return {}
    if len(stripped) > MAX_CHANNELS_JSON_BYTES or len(stripped.encode("utf-8")) > MAX_CHANNELS_JSON_BYTES:
        raise ValueError(f"payload_json exceeds {MAX_CHANNELS_JSON_BYTES} bytes")
    try:
        parsed = json.loads(stripped, parse_constant=_reject_non_finite)
    except RecursionError:
        raise ValueError(f"payload_json exceeds maximum nesting depth ({MAX_JSON_DEPTH})") from None
    if not isinstance(parsed, dict):
        raise ValueError("payload_json must decode to a JSON object")
    validated = _check_json_value(parsed, depth=1)
    assert isinstance(validated, dict)
    return validated


def parse_channels_json(raw_json: str) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_json, str):
        raise ValueError("channels_json must be a string")
    stripped = raw_json.strip()
    if not stripped:
        return {}
    if len(stripped) > MAX_CHANNELS_JSON_BYTES or len(stripped.encode("utf-8")) > MAX_CHANNELS_JSON_BYTES:
        raise ValueError(f"channels_json exceeds {MAX_CHANNELS_JSON_BYTES} bytes")
    try:
        parsed = json.loads(stripped, parse_constant=_reject_non_finite)
    except RecursionError:
        raise ValueError(f"channels_json exceeds maximum nesting depth ({MAX_JSON_DEPTH})") from None
    if not isinstance(parsed, dict):
        raise ValueError("channels_json must decode to a JSON object keyed by namespace")
    return validate_channels_map(parsed)


def validate_channels_map(channels: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    if channels is None:
        return {}
    if not isinstance(channels, Mapping):
        raise ValueError("channels must be a mapping of namespace -> object")
    if len(channels) > MAX_CHANNELS:
        raise ValueError(f"Too many channels ({len(channels)} > {MAX_CHANNELS})")
    out: dict[str, dict[str, Any]] = {}
    for raw_ns, raw_payload in channels.items():
        ns = validate_channel_namespace(raw_ns)
        if ns in out:
            raise ValueError(f"Duplicate channel namespace {ns!r}")
        if not isinstance(raw_payload, Mapping):
            raise ValueError(f"Channel {ns!r} payload must be a JSON object")
        checked = _check_json_value(raw_payload, depth=1)
        assert isinstance(checked, dict)
        out[ns] = checked
    encoded = json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_CHANNELS_JSON_BYTES:
        raise ValueError(f"Merged channels payload exceeds {MAX_CHANNELS_JSON_BYTES} bytes")
    return out


def merge_channels(base: Mapping[str, Any] | None, overlay: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = copy.deepcopy(validate_channels_map(base))
    for ns, payload in validate_channels_map(overlay).items():
        if ns in merged:
            combined = dict(merged[ns])
            combined.update(copy.deepcopy(payload))
            merged[ns] = combined
        else:
            merged[ns] = copy.deepcopy(payload)
    return validate_channels_map(merged)


def default_comfy_output_dir() -> str | None:
    try:
        import folder_paths  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        out = folder_paths.get_output_directory()
    except Exception:
        return None
    return str(out) if isinstance(out, str) and out else None


@dataclass(frozen=True)
class ResolvedOutput:
    base_folder: str
    resolved_base_folder: str
    comfy_output_dir: str | None
    subfolder: str
    filename_prefix: str
    save_image_prefix: str
    outside_comfy_root: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_folder": self.base_folder,
            "resolved_base_folder": self.resolved_base_folder,
            "comfy_output_dir": self.comfy_output_dir,
            "subfolder": self.subfolder,
            "filename_prefix": self.filename_prefix,
            "outside_comfy_root": self.outside_comfy_root,
        }


def _relative_posix_inside(target: str, root: str) -> str | None:
    """Return POSIX relative path if `target` is equal to or inside `root` (junction-safe)."""
    if os.name == "nt":
        if not (_is_windows_drive_abs(target) and _is_windows_drive_abs(root)):
            return None
    else:
        if not (_is_posix_abs(target) and _is_posix_abs(root)):
            return None
    real_root = os.path.normcase(os.path.realpath(root))
    real_target = os.path.normcase(os.path.realpath(target))
    try:
        common = os.path.commonpath([real_root, real_target])
    except ValueError:
        return None
    if common != real_root:
        return None
    rel = os.path.relpath(real_target, real_root)
    if rel == ".":
        return ""
    parts = [p for p in re.split(r"[/\\]", rel) if p]
    if any(p in (".", "..") for p in parts):
        return None
    return "/".join(parts)


def resolve_output_paths(
    *,
    output_base_folder: str,
    output_subfolder: str,
    filename_prefix: str,
    comfy_output_dir: str | None,
    now: _dt.datetime | None = None,
) -> ResolvedOutput:
    base = validate_base_folder(output_base_folder)
    subfolder_parts = validate_subpath(output_subfolder, field="output_subfolder", now=now)
    prefix = validate_filename_prefix(filename_prefix, now=now)
    clean_comfy: str | None = None
    if isinstance(comfy_output_dir, str) and comfy_output_dir.strip():
        clean_comfy = validate_base_folder(comfy_output_dir, field="comfy_output_dir")

    outside_comfy_root = False
    rel_base = ""
    if base:
        if _is_abs_any_os(base):
            resolved_base = base
            if clean_comfy:
                rel = _relative_posix_inside(resolved_base, clean_comfy)
                if rel is None:
                    outside_comfy_root = True
                else:
                    rel_base = rel
        else:
            # `base` is already validated and normalized to safe relative POSIX segments.
            rel_base = base
            if clean_comfy:
                if _is_native_abs(clean_comfy):
                    resolved_base = str(Path(clean_comfy) / base)
                    rel = _relative_posix_inside(resolved_base, clean_comfy)
                    if rel is None:
                        outside_comfy_root = True
                        rel_base = ""
                    else:
                        rel_base = rel
                elif _is_abs_any_os(clean_comfy):
                    sep = "\\" if "\\" in clean_comfy else "/"
                    rel_part = base.replace("/", sep)
                    clean_root = clean_comfy.rstrip("/\\")
                    resolved_base = f"{clean_root}{sep}{rel_part}"
                else:
                    resolved_base = str(Path(clean_comfy) / base)
            else:
                resolved_base = base
    elif clean_comfy:
        resolved_base = clean_comfy
    else:
        resolved_base = ""

    prefix_segments: list[str] = []
    if rel_base:
        prefix_segments.append(rel_base)
    if subfolder_parts:
        prefix_segments.append("/".join(subfolder_parts))
    prefix_segments.append(prefix)
    save_image_prefix = "/".join(prefix_segments)

    return ResolvedOutput(
        base_folder=base,
        resolved_base_folder=resolved_base,
        comfy_output_dir=clean_comfy,
        subfolder="/".join(subfolder_parts),
        filename_prefix=prefix,
        save_image_prefix=save_image_prefix,
        outside_comfy_root=outside_comfy_root,
    )


class PoiSpatialChannel:
    """Attach a plugin-namespaced configuration channel to `PoiSpatialSettings`."""

    CATEGORY = "poi/spatial"
    FUNCTION = "emit"
    RETURN_TYPES = (CHANNEL_IO_TYPE, "STRING")
    RETURN_NAMES = ("channels", "channels_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "namespace": (
                    "STRING",
                    {
                        "default": "spatial.bindings",
                        "multiline": False,
                        "tooltip": "Lowercase plugin/channel namespace (e.g. 'spatial.bindings' or plugin id).",
                    },
                ),
                "payload_json": (
                    "STRING",
                    {
                        "default": "{}",
                        "multiline": True,
                        "tooltip": "JSON object payload delivered to plugins subscribing to this namespace.",
                    },
                ),
                "enabled": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "channels_in": (CHANNEL_IO_TYPE,),
            },
        }

    def emit(
        self,
        namespace: str,
        payload_json: str,
        enabled: bool,
        channels_in: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], str]:
        base = validate_channels_map(channels_in)
        if not strict_bool(enabled, field="enabled"):
            return (base, json.dumps(base, sort_keys=True))
        clean_ns = namespace.strip() if isinstance(namespace, str) else namespace
        ns = validate_channel_namespace(clean_ns)
        payload = parse_single_channel_payload(payload_json)
        merged = merge_channels(base, {ns: payload})
        return (merged, json.dumps(merged, sort_keys=True))


class PoiSpatialSettings:
    """Declare output root, expected VRAM/RAM footprint, and plugin-namespaced channels."""

    CATEGORY = "poi/spatial"
    FUNCTION = "apply"
    OUTPUT_NODE = True
    NOT_IDEMPOTENT = True
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("filename_prefix", "settings_json")

    def __init__(
        self,
        *,
        output_dir_resolver: Callable[[], str | None] | None = None,
        model_path_resolver: ModelPathResolver | None = None,
        now_provider: Callable[[], _dt.datetime] | None = None,
    ) -> None:
        self._output_dir_resolver = output_dir_resolver
        self._model_path_resolver = model_path_resolver
        self._now_provider = now_provider

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "output_base_folder": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": (
                            "Base folder mounted recursively by an external spatial viewer. "
                            "Use an absolute local path, a folder relative to ComfyUI's output "
                            "directory, or leave empty to use ComfyUI's output directory."
                        ),
                    },
                ),
                "output_subfolder": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": (
                            "Optional relative subfolder inside output_base_folder (supports %date:yyyy-MM-dd% tokens)."
                        ),
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "spatial_live",
                        "multiline": False,
                        "tooltip": "Filename stem prefix combined with output_subfolder for SaveImage.",
                    },
                ),
                "ckpt_vram_mib": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_VRAM_MIB,
                        "step": 64,
                        "tooltip": "Model/checkpoint weights VRAM in MiB (0 = auto-estimate).",
                    },
                ),
                "workflow_peak_vram_mib": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_VRAM_MIB,
                        "step": 64,
                        "tooltip": "Peak workflow VRAM in MiB including activations (0 = auto-estimate).",
                    },
                ),
                "ram_mib": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_RAM_MIB,
                        "step": 128,
                        "tooltip": "Expected host RAM footprint in MiB (0 = auto-estimate).",
                    },
                ),
                "gpu_exclusive": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "If true, request exclusive GPU access while this workflow runs.",
                    },
                ),
            },
            "optional": {
                "channels_json": (
                    "STRING",
                    {
                        "default": "{}",
                        "multiline": True,
                        "tooltip": (
                            "Optional JSON object mapping plugin namespaces to config objects, "
                            'e.g. {"spatial.bindings": {"positive_node_id": "6"}}.'
                        ),
                    },
                ),
                "channels_in": (CHANNEL_IO_TYPE,),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs: Any) -> float:
        # Always execute so `extra_pnginfo["spatial_settings"]` and VRAM estimates stay fresh.
        return float("nan")

    def apply(
        self,
        output_base_folder: str,
        output_subfolder: str,
        filename_prefix: str,
        ckpt_vram_mib: int,
        workflow_peak_vram_mib: int,
        ram_mib: int,
        gpu_exclusive: bool,
        channels_json: str = "{}",
        channels_in: Mapping[str, Any] | None = None,
        prompt: Mapping[str, Any] | None = None,
        extra_pnginfo: Any = None,
        unique_id: Any = None,
    ) -> dict[str, Any]:
        now = self._now_provider() if self._now_provider is not None else _dt.datetime.now()
        comfy_output_dir = (
            self._output_dir_resolver() if self._output_dir_resolver is not None else default_comfy_output_dir()
        )
        model_resolver = (
            self._model_path_resolver if self._model_path_resolver is not None else default_comfy_model_resolver()
        )

        resolved_output = resolve_output_paths(
            output_base_folder=output_base_folder,
            output_subfolder=output_subfolder,
            filename_prefix=filename_prefix,
            comfy_output_dir=comfy_output_dir,
            now=now,
        )
        resources = estimate_workflow_resources(
            prompt,
            ckpt_vram_mib=ckpt_vram_mib,
            workflow_peak_vram_mib=workflow_peak_vram_mib,
            ram_mib=ram_mib,
            gpu_exclusive=gpu_exclusive,
            model_path_resolver=model_resolver,
        )
        merged_channels = merge_channels(channels_in, parse_channels_json(channels_json))

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "node_id": _validate_node_id(unique_id),
            "output": resolved_output.to_dict(),
            "resources": resources.to_dict(),
            "channels": merged_channels,
        }

        if isinstance(extra_pnginfo, dict):
            extra_pnginfo[EXTRA_PNGINFO_KEY] = payload

        return {
            "ui": {EXTRA_PNGINFO_KEY: [payload]},
            "result": (resolved_output.save_image_prefix, json.dumps(payload, sort_keys=True)),
        }


def _validate_node_id(raw: Any) -> str:
    if raw is None or isinstance(raw, bool):
        return ""
    if not isinstance(raw, (str, int)):
        return ""
    text = str(raw).strip()
    if len(text) > MAX_NODE_ID_LEN or _has_control_or_bidi(text):
        raise ValueError("Invalid node_id")
    return text


def _str_input(mapping: Mapping[str, Any], key: str, default: str) -> str:
    val = mapping.get(key)
    if val is None or _is_link(val):
        return default
    if not isinstance(val, str):
        raise ValueError(f"{key} must be a string")
    return val


def _int_input(mapping: Mapping[str, Any], key: str, *, maximum: int) -> int:
    val = mapping.get(key)
    if val is None or _is_link(val):
        return 0
    return strict_nonneg_int(val, field=key, maximum=maximum)


def _bool_input(mapping: Mapping[str, Any], key: str) -> bool:
    val = mapping.get(key)
    if val is None or _is_link(val):
        return False
    return strict_bool(val, field=key)


def _is_channel_output_link(link: Any) -> bool:
    return (
        isinstance(link, list)
        and len(link) == 2
        and isinstance(link[0], str)
        and not isinstance(link[1], bool)
        and link[1] == 0
    )


def _collect_channel_chain_from_prompt(prompt: Mapping[str, Any], link: Any) -> dict[str, dict[str, Any]]:
    """Iteratively collect wired `PoiSpatialChannel` nodes upstream -> downstream."""
    chain: list[Mapping[str, Any]] = []
    visited: set[str] = set()
    cursor = link
    while len(chain) < MAX_CHANNEL_CHAIN_HOPS and _is_channel_output_link(cursor):
        node_id = cursor[0]
        if node_id in visited:
            break
        visited.add(node_id)
        node = prompt.get(node_id)
        if not isinstance(node, Mapping) or node.get("class_type") != NODE_TYPE_CHANNEL:
            break
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            break
        chain.append(inputs)
        cursor = inputs.get("channels_in")

    merged: dict[str, dict[str, Any]] = {}
    for inputs in reversed(chain):
        enabled = inputs.get("enabled", True)
        if not isinstance(enabled, bool) or not enabled:
            continue
        raw_ns = inputs.get("namespace")
        raw_payload = inputs.get("payload_json", "{}")
        if not isinstance(raw_ns, str) or (raw_payload is not None and not isinstance(raw_payload, str)):
            continue
        try:
            ns = validate_channel_namespace(raw_ns.strip())
            payload = parse_single_channel_payload(raw_payload if isinstance(raw_payload, str) else "{}")
            merged = merge_channels(merged, {ns: payload})
        except ValueError:
            continue
    return merged


def _is_workflow_node_active(node: Mapping[str, Any]) -> bool:
    mode = node.get("mode", 0)
    return mode is None or (not isinstance(mode, bool) and mode == 0)


def _workflow_channels_in_link_id(node: Mapping[str, Any]) -> tuple[bool, Any]:
    inputs = node.get("inputs")
    if not isinstance(inputs, list):
        return (False, None)
    for item in inputs:
        if isinstance(item, Mapping) and item.get("name") == "channels_in":
            return (True, item.get("link"))
    return (True, None)


def _extract_from_workflow_nodes(workflow: Mapping[str, Any]) -> dict[str, Any] | None:
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return None
    settings_node: Mapping[str, Any] | None = None
    active_nodes_by_id: dict[Any, Mapping[str, Any]] = {}
    active_channels_in_list_order: list[Mapping[str, Any]] = []

    for node in nodes:
        if not isinstance(node, Mapping) or not _is_workflow_node_active(node):
            continue
        nid = node.get("id")
        if nid is not None:
            if not isinstance(nid, (int, str)) or isinstance(nid, bool):
                continue
            active_nodes_by_id[nid] = node
        ntype = node.get("type")
        values = node.get("widgets_values")
        if ntype == NODE_TYPE_SETTINGS and settings_node is None and isinstance(values, list):
            settings_node = node
        elif ntype == NODE_TYPE_CHANNEL and isinstance(values, list):
            active_channels_in_list_order.append(node)

    if settings_node is None:
        return None

    def merge_channel_node(acc: dict[str, dict[str, Any]], ch_node: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        vals = ch_node.get("widgets_values")
        if not isinstance(vals, list):
            return acc
        enabled = vals[2] if len(vals) >= 3 else True
        if not isinstance(enabled, bool) or not enabled:
            return acc
        raw_ns = vals[0] if len(vals) > 0 else ""
        raw_payload = vals[1] if len(vals) > 1 else "{}"
        if not isinstance(raw_ns, str) or (raw_payload is not None and not isinstance(raw_payload, str)):
            return acc
        try:
            ns = validate_channel_namespace(raw_ns.strip())
            payload = parse_single_channel_payload(raw_payload if isinstance(raw_payload, str) else "{}")
            return merge_channels(acc, {ns: payload})
        except ValueError:
            return acc

    raw_links = workflow.get("links")
    has_inputs_meta, first_link_id = _workflow_channels_in_link_id(settings_node)
    upstream_channels: dict[str, dict[str, Any]] = {}

    if isinstance(raw_links, list) or has_inputs_meta:
        link_origins: dict[Any, tuple[Any, Any]] = {}
        if isinstance(raw_links, list):
            for entry in raw_links:
                if (
                    isinstance(entry, list)
                    and len(entry) >= 3
                    and isinstance(entry[0], (int, str))
                    and not isinstance(entry[0], bool)
                ):
                    link_origins[entry[0]] = (entry[1], entry[2])
        chain_nodes: list[Mapping[str, Any]] = []
        visited_ids: set[Any] = set()
        cursor_link = first_link_id
        while (
            len(chain_nodes) < MAX_CHANNEL_CHAIN_HOPS
            and isinstance(cursor_link, (int, str))
            and not isinstance(cursor_link, bool)
        ):
            origin = link_origins.get(cursor_link)
            if origin is None:
                break
            origin_id, origin_slot = origin
            if (
                not isinstance(origin_id, (int, str))
                or isinstance(origin_id, bool)
                or isinstance(origin_slot, bool)
                or origin_slot != 0
                or origin_id in visited_ids
            ):
                break
            visited_ids.add(origin_id)
            ch_node = active_nodes_by_id.get(origin_id)
            if ch_node is None or ch_node.get("type") != NODE_TYPE_CHANNEL:
                break
            chain_nodes.append(ch_node)
            _, cursor_link = _workflow_channels_in_link_id(ch_node)
        for ch_node in reversed(chain_nodes):
            upstream_channels = merge_channel_node(upstream_channels, ch_node)
    else:
        for ch_node in active_channels_in_list_order:
            upstream_channels = merge_channel_node(upstream_channels, ch_node)

    values = settings_node.get("widgets_values")
    assert isinstance(values, list)
    mapped: dict[str, Any] = {}
    for idx, name in enumerate(SETTINGS_INPUT_FIELD_NAMES):
        if idx < len(values):
            mapped[name] = values[idx]

    return {
        "node_id": _validate_node_id(settings_node.get("id")),
        "inputs": mapped,
        "upstream_channels": upstream_channels,
    }


def extract_spatial_settings(
    prompt: Mapping[str, Any] | None = None,
    workflow: Mapping[str, Any] | None = None,
    extra_pnginfo: Mapping[str, Any] | None = None,
    *,
    comfy_output_dir: str | None = None,
    trust_extra_resources: bool = False,
    now: _dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Extract and validate canonical `spatial_settings` v1 from prompt/workflow/PNG metadata.

    When `trust_extra_resources` is False (the safe default for untrusted images),
    embedded `extra_pnginfo["spatial_settings"]` cannot forge `comfy_output_dir`
    or `resources` measurements — resources are recomputed from `prompt` and
    validated widget inputs instead.
    """
    node_id = ""
    inputs: dict[str, Any] | None = None
    upstream_channels: dict[str, dict[str, Any]] = {}

    if isinstance(prompt, Mapping):
        for nid in sorted((k for k in prompt if isinstance(k, str)), key=_node_sort_key):
            node = prompt.get(nid)
            if isinstance(node, Mapping) and node.get("class_type") == NODE_TYPE_SETTINGS:
                raw_inputs = node.get("inputs")
                if isinstance(raw_inputs, Mapping):
                    node_id = _validate_node_id(nid)
                    inputs = dict(raw_inputs)
                    upstream_channels = _collect_channel_chain_from_prompt(prompt, raw_inputs.get("channels_in"))
                    break

    if inputs is None and isinstance(workflow, Mapping):
        extracted = _extract_from_workflow_nodes(workflow)
        if extracted is not None:
            node_id = extracted["node_id"]
            inputs = extracted["inputs"]
            upstream_channels = extracted["upstream_channels"]

    extra_block: Mapping[str, Any] | None = None
    if isinstance(extra_pnginfo, Mapping) and (inputs is None or trust_extra_resources):
        raw_extra = extra_pnginfo.get(EXTRA_PNGINFO_KEY)
        if isinstance(raw_extra, str):
            if len(raw_extra) <= MAX_EXTRA_JSON_BYTES and len(raw_extra.encode("utf-8")) <= MAX_EXTRA_JSON_BYTES:
                try:
                    parsed = json.loads(raw_extra, parse_constant=_reject_non_finite)
                    if isinstance(parsed, Mapping):
                        extra_block = parsed
                except (ValueError, RecursionError):
                    extra_block = None
        elif isinstance(raw_extra, Mapping):
            extra_block = raw_extra

    if extra_block is not None and "schema_version" in extra_block:
        sv = extra_block.get("schema_version")
        if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
            extra_block = None

    if inputs is None and extra_block is None:
        return None

    if inputs is not None:
        base_folder = _str_input(inputs, "output_base_folder", "")
        subfolder = _str_input(inputs, "output_subfolder", "")
        prefix = _str_input(inputs, "filename_prefix", "spatial_live")
        ckpt_vram = _int_input(inputs, "ckpt_vram_mib", maximum=MAX_VRAM_MIB)
        peak_vram = _int_input(inputs, "workflow_peak_vram_mib", maximum=MAX_VRAM_MIB)
        ram_mib = _int_input(inputs, "ram_mib", maximum=MAX_RAM_MIB)
        gpu_exclusive = _bool_input(inputs, "gpu_exclusive")
        inline_channels = parse_channels_json(_str_input(inputs, "channels_json", "{}"))
        channels = merge_channels(upstream_channels, inline_channels)
    else:
        assert extra_block is not None
        out_raw = extra_block.get("output") if isinstance(extra_block.get("output"), Mapping) else {}
        res_raw = extra_block.get("resources") if isinstance(extra_block.get("resources"), Mapping) else {}
        node_id = _validate_node_id(extra_block.get("node_id"))
        base_folder = _str_input(out_raw, "base_folder", "")
        subfolder = _str_input(out_raw, "subfolder", "")
        prefix = _str_input(out_raw, "filename_prefix", "spatial_live")
        ckpt_vram = _int_input(res_raw, "ckpt_vram_mib", maximum=MAX_VRAM_MIB) if trust_extra_resources else 0
        peak_vram = _int_input(res_raw, "workflow_peak_vram_mib", maximum=MAX_VRAM_MIB) if trust_extra_resources else 0
        ram_mib = _int_input(res_raw, "ram_mib", maximum=MAX_RAM_MIB) if trust_extra_resources else 0
        gpu_exclusive = _bool_input(res_raw, "gpu_exclusive") if trust_extra_resources else False
        raw_channels = extra_block.get("channels")
        channels = validate_channels_map(raw_channels if isinstance(raw_channels, Mapping) else {})

    effective_comfy_dir = comfy_output_dir
    if effective_comfy_dir is None and trust_extra_resources and extra_block is not None:
        out_raw = extra_block.get("output")
        if isinstance(out_raw, Mapping) and isinstance(out_raw.get("comfy_output_dir"), str):
            effective_comfy_dir = out_raw["comfy_output_dir"]

    resolved_output = resolve_output_paths(
        output_base_folder=base_folder,
        output_subfolder=subfolder,
        filename_prefix=prefix,
        comfy_output_dir=effective_comfy_dir,
        now=now,
    )
    resources = estimate_workflow_resources(
        prompt,
        ckpt_vram_mib=ckpt_vram,
        workflow_peak_vram_mib=peak_vram,
        ram_mib=ram_mib,
        gpu_exclusive=gpu_exclusive,
    )

    if trust_extra_resources and extra_block is not None:
        extra_res = extra_block.get("resources")
        if isinstance(extra_res, Mapping) and extra_res.get("source") == "file_stat":
            if inputs is None:
                if ckpt_vram > 0 and peak_vram >= ckpt_vram:
                    resources = replace(resources, source="file_stat")
            elif ckpt_vram == 0:
                stat_ckpt = _int_input(extra_res, "ckpt_vram_mib", maximum=MAX_VRAM_MIB)
                stat_peak = _int_input(extra_res, "workflow_peak_vram_mib", maximum=MAX_VRAM_MIB)
                stat_ram = _int_input(extra_res, "ram_mib", maximum=MAX_RAM_MIB)
                if stat_ckpt > 0 and stat_peak >= stat_ckpt:
                    effective_peak = peak_vram if peak_vram > 0 else stat_peak
                    effective_ram = ram_mib if ram_mib > 0 else stat_ram
                    stat_est = estimate_workflow_resources(
                        prompt,
                        ckpt_vram_mib=stat_ckpt,
                        workflow_peak_vram_mib=effective_peak,
                        ram_mib=effective_ram,
                        gpu_exclusive=gpu_exclusive,
                    )
                    resources = replace(stat_est, source="file_stat")

    return {
        "schema_version": SCHEMA_VERSION,
        "node_id": node_id,
        "output": resolved_output.to_dict(),
        "resources": resources.to_dict(),
        "channels": channels,
    }
