# Explorer Server

Explorer Server connects the ComfyUI Explorer bridge to a spatial viewer. It
scans parameter lattices in cube space and uses frozen embedding PCA and local
Gaussian processes for workflows with more than three active parameters.

The package runs independently on Linux with Python 3.12 or later. ComfyUI
needs the `poi-nodes` v1 Explorer bridge. Media-index needs its v1 Unix socket.
The companion uses NVML on GPU 0, with `nvidia-smi` as a fallback. Run the
viewer, companion and media-index on hosts that share the companion's pixel
paths. The default listener binds to loopback.

## Start a session

From this directory, run:

```sh
uv sync --locked
uv run explorer-server serve --data ./explorer-data \
  --comfy-url http://127.0.0.1:8188 \
  --media-socket "$XDG_RUNTIME_DIR/media-index.sock"
```

Open a workflow in ComfyUI and connect a session-capable spatial viewer to
`http://127.0.0.1:8766`. By default the server takes enabled, literal
`PoiExplore*` controls from the workflow and uses its image outputs. Open a
new session to pick up a revised prompt. Existing sessions retain the prompt
and domain configuration they started with.

Use `--config explorer.json` to select native widgets or override the node
defaults. Keys displayed in the panel use the `node_id.input_name` form.

```json
{
  "outputs": ["9"],
  "parameters": [
    {"node": "3", "input": "cfg", "min": "1.0", "max": "12.0", "step": "0.25"},
    {"node": "3", "input": "steps", "min": 4, "max": 40, "step": 1}
  ],
  "frontier_radius": 2,
  "bootstrap": 16,
  "sobol_seed": 42
}
```

Use strings for decimal float bounds that need exact spelling. For bounded
string inputs, provide `choices`. For a logarithmic float domain, use
`"scale": "log"` and set `step` in base-10 decades. A step of `0.1`
multiplies the current value by `10^0.1` per cube. Both the lattice and
Sobol sampling use this grid, anchored at the current parameter value.
`frontier_radius` may be at most 256, and
`frontier_limit` controls the maximum number of nearby placeholders per
update. Bootstrap sizes are 16, 32, and 64. Literal seeds outside the active
dimensions stay fixed and are available for seed branching and replay.
`--initial-peak-mib` sets the first prompt's VRAM estimate. Size it from the
workflow's cold VRAM peak. Admission adds 1536 MiB of headroom and credits
resident weights when the same workflow runs again.

Request work around the camera through the viewport. The lattice places its
origin at the current parameter values, and each cube is one step. Choose
**Refine nearest lattice sample** for fractional steps on a float axis.
An offset of `5` moves up half a step.
In a surrogate session, the first request schedules the Sobol cohort, then
freezes the PCA frame if the cohort has usable spread. **Refit PCA** is an
explicit frame change. **Branch seeds** accepts a JSON object keyed by input
ID and retains the current frame. **Warm start** gives the preceding branch's
observations decaying weight.

Each requested output has its own cache signature. When a prompt produces
multiple images, the sample shows the first image, and the execution log
retains the complete result. The bridge pins schema and runtime metadata.
To invalidate cached outputs when a custom node changes implementation
without changing its schema, set `node_versions` in the config to a map of
custom node class names to release or commit IDs.

## Record and replay

Use **Record waypoint** after a viewport report. A ready sample binds the
waypoint to its parameters and seed values. A camera-only waypoint records
the pose in its current frame. A viewport session stores `session.json`,
`object_info.json`, and any recorded `trajectory.jsonl` in its session
directory. The first stream snapshot returns the session ID.

Before replay, stop the companion serving the same data directory. The
working directory lock gives one process ownership of its prompt journal and
session files. Provide distinct held-out seed bindings in `seeds.json`.
Every row binds the same nominal seed inputs. Use decimal strings, including
for seeds above the viewer's integer precision.

```json
{
  "eval": [{"3.seed": "107"}, {"3.seed": "9007199254741001"}],
  "confirm": [{"3.seed": "999"}]
}
```

```sh
uv run explorer-server replay --data ./explorer-data \
  --session SESSION_UUID --seeds seeds.json \
  --media-socket "$XDG_RUNTIME_DIR/media-index.sock"
```

Replay uses the same seed sets at each waypoint with the viewerless GPU
admission path. It prints and saves the paired report as `replay.json`.
Resume the session after restarting the server to select **Trajectory View**
or **Unrolled Validation Grid**. The report includes generation and score
coverage, mean, IQR, paired deltas, failed pairs, and cosine consistency
where at least two valid embeddings are available.

## Score images

Pass `--scorer my_plugin:MyScorer` to instantiate a Python plugin available
on the companion's Python path. The instance exposes a `calibration` string
and a synchronous or asynchronous `score(paths: list[Path]) -> list[float]`
method. Use
`--scorer-options file.json` to supply constructor arguments.

Pass `--scorer-url http://127.0.0.1:8090 --calibration prob_0_1` to call an
external scorer's `POST /score`. It receives `{"paths":["/abs/image.png"]}`
and returns `{"scores":[0.75],"calibration":"prob_0_1"}`. Run the scorer
with access to the same pixel paths. Use `raw` when scores have no common
0–1 calibration.

Run Aesthetic Shadow V2 in an environment that already contains
`poi-ai-img-tools` and its model dependencies. The classifier returns a
softmax probability for its high-quality class:

```python
from aesthetic_scorers import AestheticShadowV2Scorer
from explorer_server.scorers import AestheticShadowAdapter


class ShadowScorer(AestheticShadowAdapter):
    def __init__(self):
        super().__init__(AestheticShadowV2Scorer())
```

Expose `ShadowScorer.score` through the HTTP scorer contract or load it as a
plugin in that environment. The model defaults to CPU and the adapter uses
`prob_0_1` calibration.

## Development checks

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest -v
```

Tests use loopback mock ComfyUI, an isolated media-index Unix socket, and an
injected VRAM probe. The PCA and viewer wire fixtures are copied from the
viewer repository at `e4f9636c7a58c5db4941e3d0295b7ba5c78c7866`. The PCA
fixture manifest is pinned in the tests. For tied spectra, the tests compare
block projectors as specified by the viewer's PCA contract.

The bridge fixtures used by the mock come from the `poi-nodes` bridge at
`42a13d7`.
