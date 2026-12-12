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
from .py.resize import Resize
from .py.spatial_settings import PoiSpatialChannel, PoiSpatialSettings

try:
    from .py.paste import Paste
except ModuleNotFoundError as exc:
    if exc.name != "distmap":
        raise
    Paste = None
    logging.warning(
        "poi-nodes: skipping Paste node because optional dependency 'torch-distmap' (distmap) is not installed"
    )


NODE_CLASS_MAPPINGS = {
    "Crop": Crop,
    "Resize": Resize,
    "PoiExploreFloat": PoiExploreFloat,
    "PoiExploreInt": PoiExploreInt,
    "PoiExploreString": PoiExploreString,
    "PoiExploreCombo": PoiExploreCombo,
    "PoiExploreSeed": PoiExploreSeed,
    "PoiExploreBarrier": PoiExploreBarrier,
    "PoiSpatialSettings": PoiSpatialSettings,
    "PoiSpatialChannel": PoiSpatialChannel,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Crop": "Crop",
    "Resize": "Resize",
    "PoiExploreFloat": "Explore Float",
    "PoiExploreInt": "Explore Int",
    "PoiExploreString": "Explore String",
    "PoiExploreCombo": "Explore Combo",
    "PoiExploreSeed": "Explore Seed",
    "PoiExploreBarrier": "Explore Barrier",
    "PoiSpatialSettings": "Spatial Settings",
    "PoiSpatialChannel": "Spatial Channel",
}
if Paste is not None:
    NODE_CLASS_MAPPINGS["Paste"] = Paste
    NODE_DISPLAY_NAME_MAPPINGS["Paste"] = "Paste"
WEB_DIRECTORY = "./web"

try:
    register_comfyui()
except Exception:
    logging.exception("Could not register the POI Explorer bridge")
