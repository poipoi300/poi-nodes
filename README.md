# poi-nodes
Custom nodes for my personal use. No guarantees for support / updates. Mainly intended for the context of inpainting or img2img (same thing). I prefer to use krita to visually test the outputs of the nodes, I would recommend anyone else to test their workflows in the same way.

## Changelog 2025-10-14
- Added example workflow `tests/poi-nodes.json`
- Renamed Smart Resize to Resize
- Added Crop node (behavior explained in lower section)
- Added Paste node (behavior explained in lower section)
- Replaced code in tests with an example workflow, faster dev with hot-reloading

## Resize (Renamed from Smart Resize)
**You should probably not use this node right now and instead use someone else's. It works but it's scuffed.**
This node will resize an image so that it is within the two specified sizes, optionally resizing a mask alongside it. It's possible to provide an upscale model rather than using the pre-defined algorithmic methods. Will not resize an image that is within the specified sizes. This behavior should be changed in the future to account for divisibility.

## Crop
This node will crop an image to the specified dimensions, optionally cropping a mask alongside it. Allows for expanding the context (black padding on the mask, more image content for the model). Also allows playing with that context to fit the nearest image that is divisible by a specified factor. You should use two crop nodes if you use these parameters. One that can add padding and one that can crop it again.

Given the case that a fully black or white mask is passed, the crop node will return a white mask matching the image size, allowing the reuse of workflows for inpainting and img2img.

## Paste
This node will paste an image onto another image based on mask coordinates, It's expected to be used in conjuction with the original mask that was fed to the first crop node (refer to example workflow).

## Spatial Settings & Spatial Channel (`poi/spatial`)
Generalized workflow metadata nodes for external spatial viewers and plugin ecosystems:

- **Spatial Settings (`PoiSpatialSettings`)** declares:
  - **Output folder hints** (`output_base_folder`, `output_subfolder`, `filename_prefix`, supporting safe `%date:yyyy-MM-dd%` tokens expanded before path validation) and emits a safe `filename_prefix` string that can optionally be wired into `SaveImage`.
  - **Expected resource consumption** (`ckpt_vram_mib`, `workflow_peak_vram_mib`, `ram_mib`, `gpu_exclusive`; leave numeric values at `0` to auto-estimate from local model file sizes via ComfyUI's `folder_paths` or deterministic model-family heuristics).
  - **Plugin-namespaced channels** (`channels_json` and optional chained `channels_in`) so any external plugin can subscribe cleanly to its own namespace without hardcoding plugin-specific widgets into the node.
  - Marked `OUTPUT_NODE = True` and `IS_CHANGED = NaN`, so dropping it unwired onto a canvas still serializes into API prompts and executes on every run. Wire its `filename_prefix` output into `SaveImage` to guarantee `PoiSpatialSettings` executes before `SaveImage` writes `extra_pnginfo["spatial_settings"]` into the output file.
- **Spatial Channel (`PoiSpatialChannel`)** attaches a validated `{namespace: payload_json}` entry to a `POI_SPATIAL_CHANNELS` chain (`channels_in -> channels`), allowing multiple plugins' workflow settings or bindings to be composed visually and fed into `PoiSpatialSettings`.

### Canonical `spatial_settings` v1 Schema (`extra_pnginfo["spatial_settings"]`)
```json
{
  "schema_version": 1,
  "node_id": "42",
  "output": {
    "base_folder": "/path/to/output/spatial_live",
    "resolved_base_folder": "/path/to/output/spatial_live",
    "comfy_output_dir": "/path/to/output",
    "subfolder": "2026-12-12",
    "filename_prefix": "spatial_live",
    "outside_comfy_root": false
  },
  "resources": {
    "ckpt_vram_mib": 6848,
    "workflow_peak_vram_mib": 8960,
    "ram_mib": 8560,
    "gpu_exclusive": false,
    "source": "file_stat",
    "model_family": "SDXL"
  },
  "channels": {
    "spatial.bindings": {
      "positive_node_id": "6"
    }
  }
}
```

