"""ComfyUI nodes that declare parameter controls and a cache-flush barrier."""

from __future__ import annotations

import re

from .explorer_bridge import mark_flushed


class AnyType(str):
    def __ne__(self, other: object) -> bool:
        return False


ANY = AnyType("*")


class _ExploreValue:
    CATEGORY = "poi/explore"
    FUNCTION = "passthrough"


class PoiExploreFloat(_ExploreValue):
    RETURN_TYPES = ("FLOAT",)

    @classmethod
    def INPUT_TYPES(cls):
        bounds = {"min": -1e9, "max": 1e9, "step": 0.001, "round": False}
        return {"required": {
            "value": ("FLOAT", {**bounds, "default": 0.0}),
            "label": ("STRING", {"default": ""}),
            "min_value": ("FLOAT", {**bounds, "default": 0.0}),
            "max_value": ("FLOAT", {**bounds, "default": 1.0}),
            "step": ("FLOAT", {**bounds, "min": 0.0, "step": 0.0001, "default": 0.01}),
            "scale": (["linear", "log"],),
            "enabled": ("BOOLEAN", {"default": True}),
        }}

    def passthrough(self, value, label, min_value, max_value, step, scale, enabled):
        return (float(value),)


class PoiExploreInt(_ExploreValue):
    RETURN_TYPES = ("INT",)

    @classmethod
    def INPUT_TYPES(cls):
        limit = 2**53 - 1
        bounds = {"min": -limit, "max": limit, "step": 1}
        return {"required": {
            "value": ("INT", {**bounds, "default": 0}),
            "label": ("STRING", {"default": ""}),
            "min_value": ("INT", {**bounds, "default": 0}),
            "max_value": ("INT", {**bounds, "default": 100}),
            "step": ("INT", {**bounds, "min": 1, "default": 1}),
            "enabled": ("BOOLEAN", {"default": True}),
        }}

    def passthrough(self, value, label, min_value, max_value, step, enabled):
        return (int(value),)


class PoiExploreString(_ExploreValue):
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "value": ("STRING", {"default": ""}),
            "label": ("STRING", {"default": ""}),
            "choices_json": ("STRING", {"default": "[]"}),
            "enabled": ("BOOLEAN", {"default": True}),
        }}

    def passthrough(self, value, label, choices_json, enabled):
        return (str(value),)


class PoiExploreCombo(PoiExploreString):
    RETURN_TYPES = (ANY,)


class PoiExploreSeed(_ExploreValue):
    RETURN_TYPES = ("INT",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "value": ("STRING", {"default": "0"}),
            "label": ("STRING", {"default": ""}),
            "min_value": ("STRING", {"default": "0"}),
            "max_value": ("STRING", {"default": "18446744073709551615"}),
            "enabled": ("BOOLEAN", {"default": True}),
        }}

    def passthrough(self, value, label, min_value, max_value, enabled):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]+", value):
            raise ValueError("Seed value must be a non-negative decimal integer string")
        return (int(value, 10),)


class PoiExploreBarrier:
    CATEGORY = "poi/explore"
    FUNCTION = "flush"
    OUTPUT_NODE = True
    NOT_IDEMPOTENT = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {"optional": {"token": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, token=""):
        # NOT_IDEMPOTENT still allows cache hits at the same node ID.
        return float("nan")

    def flush(self, token=""):
        mark_flushed()
        return {"ui": {"flushed": [True]}}
