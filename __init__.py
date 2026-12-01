import logging

from .py.crop import Crop
from .py.explore_nodes import (
    PoiExploreBarrier,
    PoiExploreCombo,
    PoiExploreFloat,
    PoiExploreInt,
    PoiExploreSeed,
    PoiExploreString,
)
from .py.explorer_bridge import register_comfyui
from .py.paste import Paste
from .py.resize import Resize


NODE_CLASS_MAPPINGS = {
    "Crop": Crop,
    "Resize": Resize,
    "Paste": Paste,
    "PoiExploreFloat": PoiExploreFloat,
    "PoiExploreInt": PoiExploreInt,
    "PoiExploreString": PoiExploreString,
    "PoiExploreCombo": PoiExploreCombo,
    "PoiExploreSeed": PoiExploreSeed,
    "PoiExploreBarrier": PoiExploreBarrier,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Crop": "Crop",
    "Resize": "Resize",
    "Paste": "Paste",
    "PoiExploreFloat": "Explore Float",
    "PoiExploreInt": "Explore Int",
    "PoiExploreString": "Explore String",
    "PoiExploreCombo": "Explore Combo",
    "PoiExploreSeed": "Explore Seed",
    "PoiExploreBarrier": "Explore Barrier",
}
WEB_DIRECTORY = "./web"

try:
    register_comfyui()
except Exception:
    logging.exception("Could not register the POI Explorer bridge")
