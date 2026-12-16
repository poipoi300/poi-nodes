"""Bring the cache, ComfyUI queue, scorer, and embedding service together."""

import asyncio
import copy
import io
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import aiohttp
import numpy as np
from PIL import Image

from .cache import PASSTHROUGH, Cache, Json, canonicalize, input_spec, is_link, unwrap
from .comfy_client import ComfyClient
from .domains import SEED_NAMES, Domain, Value, exact_int, validate_dimensions
from .gpu_coordinator import GPUCoordinator, ViewerYield
from .scorers import ExplorerScorer, score_images, validate_scores
from .trajectories import SeedBinding

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Parameter:
    key: str
    node: str
    input: str
    domain: Domain
    origin: Value
    seed_widget: bool


class Workflow:
    def __init__(self, active: Json, schemas: Json, config: Json):
        self.id = active["workflow_id"]
        self.revision = active["revision"]
        self.prompt = active["api_prompt"]
        self.node_versions = config.get("node_versions", {})
        self.targets: list[str] = config.get(
            "outputs",
            [
                node_id
                for node_id, node in self.prompt.items()
                if schemas.get(node["class_type"], {}).get("output_node")
                and node["class_type"] != "PoiExploreBarrier"
            ],
        )
        if (
            not self.targets
            or len(set(self.targets)) != len(self.targets)
            or any(target not in self.prompt for target in self.targets)
        ):
            raise ValueError("Select one or more valid output nodes")
        explicit = config.get("parameters")
        specs = (
            explicit
            if explicit is not None
            else [
                {"node": node_id, "input": "value"}
                for node_id, node in self.prompt.items()
                if node["class_type"] in PASSTHROUGH
                and "value" in node["inputs"]
                and not is_link(node["inputs"]["value"])
                and node["inputs"].get("enabled", True)
            ]
        )
        self.parameters = [self.parameter(schemas, picked) for picked in specs]
        picked_keys = {p.key for p in self.parameters}
        if len(self.parameters) != len(picked_keys):
            raise ValueError("Parameter ids must be unique")
        validate_dimensions(self.domains)
        self.seed_parameters = {
            p.key: p for p in self.parameters if p.domain.kind == "nominal_int"
        }
        for node_id, node in self.prompt.items():
            kind = node["class_type"]
            for name, value in node["inputs"].items():
                if is_link(value) or f"{node_id}.{name}" in picked_keys:
                    continue
                spec = input_spec(schemas.get(kind, {}), name)
                opts = spec[1] if len(spec) > 1 else {}
                native_seed = bool(
                    spec and spec[0] == "INT" and exact_int(opts.get("max", 0)) >= 2**63
                )
                if spec and (
                    name in SEED_NAMES
                    or kind == "PoiExploreSeed"
                    and name == "value"
                    or native_seed
                ):
                    p = self.parameter(schemas, {"node": node_id, "input": name})
                    self.seed_parameters[p.key] = p

    def parameter(self, schemas: Json, picked: Json) -> Parameter:
        node_id, name = str(picked["node"]), picked["input"]
        node = self.prompt[node_id]
        raw = node["inputs"][name]
        if is_link(raw):
            raise ValueError("Explore parameters must name literal prompt inputs")
        kind = node["class_type"]
        spec = copy.deepcopy(input_spec(schemas.get(kind, {}), name))
        if not spec:
            raise ValueError(f"No object_info type for {node_id}.{name}")
        overrides = {}
        if kind in PASSTHROUGH and name == "value":
            inputs = node["inputs"]
            for source, target in (
                ("min_value", "min"),
                ("max_value", "max"),
                ("step", "step"),
                ("scale", "scale"),
            ):
                if source in inputs:
                    overrides[target] = inputs[source]
            if "choices_json" in inputs:
                overrides["choices"] = json.loads(inputs["choices_json"])
        overrides.update(
            {
                key: picked[key]
                for key in ("min", "max", "step", "scale", "choices")
                if key in picked
            }
        )
        if len(spec) == 1:
            spec.append({})
        if isinstance(spec[0], list) and "choices" in overrides:
            spec[0] = overrides["choices"]
        spec[1].update(overrides)
        domain = Domain.from_schema(kind, name, spec)
        origin = unwrap(raw)
        if domain.kind == "nominal_int":
            origin = domain.at(domain.index(origin))
        return Parameter(
            f"{node_id}.{name}",
            node_id,
            name,
            domain,
            origin,
            kind == "PoiExploreSeed" or spec[0] == "STRING",
        )

    @property
    def domains(self) -> list[Domain]:
        return [parameter.domain for parameter in self.parameters]

    @property
    def origin(self) -> tuple[Value, ...]:
        return tuple(parameter.origin for parameter in self.parameters)

    def theta(self, values: tuple[Value, ...]) -> dict[str, Value]:
        return {p.key: value for p, value in zip(self.parameters, values, strict=True)}

    def seeds(
        self, values: tuple[Value, ...], overrides: SeedBinding | None = None
    ) -> SeedBinding:
        theta = self.theta(values)
        binding = {
            key: str(theta.get(key, parameter.origin))
            for key, parameter in self.seed_parameters.items()
        }
        if overrides:
            binding.update(self.canonical_binding(overrides))
        return binding

    def canonical_binding(self, values: Mapping[str, Value]) -> SeedBinding:
        if values.keys() - self.seed_parameters.keys():
            raise ValueError("Seed binding must name nominal seed inputs")
        return {
            key: str(
                self.seed_parameters[key].domain.at(
                    self.seed_parameters[key].domain.index(value)
                )
            )
            for key, value in values.items()
        }

    def with_values(self, theta: dict[str, Value], seeds: SeedBinding) -> Json:
        prompt: Json = copy.deepcopy(self.prompt)
        for parameter in self.parameters:
            prompt[parameter.node]["inputs"][parameter.input] = theta[parameter.key]
        for key, parameter in self.seed_parameters.items():
            # Native Comfy widgets receive exact JSON integers. PoiExploreSeed takes a string.
            value = seeds[key] if parameter.seed_widget else int(seeds[key])
            prompt[parameter.node]["inputs"][parameter.input] = value
        return prompt


@dataclass(frozen=True)
class Generated:
    image: Json
    score: float | None
    vector: list[float] | None
    layout_space_id: str | None


class Engine:
    def __init__(
        self,
        comfy: ComfyClient,
        cache: Cache,
        gpu: GPUCoordinator,
        scorer: ExplorerScorer | None = None,
    ):
        self.comfy = comfy
        self.cache = cache
        self.gpu = gpu
        self.scorer = scorer
        self.calibration = scorer.calibration if scorer else None
        self.diffusion = asyncio.Lock()

    async def generate(
        self,
        workflow: Workflow,
        values: tuple[Value, ...],
        session_id: str,
        step: int,
        viewer: ViewerYield | None = None,
        *,
        embeddings: bool = False,
        seed_binding: SeedBinding | None = None,
    ) -> Generated:
        theta = workflow.theta(values)
        seeds = workflow.seeds(values, seed_binding)
        prompt = workflow.with_values(theta, seeds)
        images: list[Json] = []
        async with self.diffusion:
            schemas = await self.comfy.schemas()
            for target in workflow.targets:
                verdict = await self.comfy.fingerprint(prompt, [target])
                if workflow.node_versions:
                    verdict["env_pin_parts"]["custom_node_versions"] = (
                        workflow.node_versions
                    )
                signature = canonicalize(verdict, schemas, target)
                async with self.cache.reserve(signature):
                    output = self.cache.lookup(signature)
                    if output is None:
                        workflow_key = f"{workflow.id}:{workflow.revision}"
                        async with self.gpu.diffuse(workflow_key, viewer):
                            result = await self.comfy.run(prompt, [target])
                        output = {"images": []}
                        error = result.error
                        if result.succeeded:
                            # Keep partial provenance when a descriptor fails verification.
                            for descriptor in result.outputs[target].get("images", []):
                                try:
                                    encoded = await self.comfy.image(descriptor)
                                    output["images"].append(
                                        await asyncio.to_thread(self._decode, encoded)
                                    )
                                except (
                                    aiohttp.ClientError,
                                    OSError,
                                    TimeoutError,
                                    ValueError,
                                ) as exc:
                                    error = str(exc)
                        output["error"] = error
                        self.cache.record(
                            signature,
                            str(uuid4()),
                            session_id,
                            step,
                            result.prompt_id,
                            verdict["replaced_prompt"],
                            seeds,
                            theta,
                            output,
                            verified=result.succeeded and error is None,
                        )
                    images.extend(output["images"])
        if not images:
            raise RuntimeError("ComfyUI produced no verified images")
        image = images[0]
        path = image["path"]
        vector, space = None, None
        if embeddings or len(workflow.parameters) > 3:
            status = await self.gpu.media.status()
            space = status["backend"]["default_layout_space_id"]
            vector = self.cache.get_vector(image["pixel_sha256"], space)
            if vector is None:
                embedded = await self.gpu.embed([path])
                vector = embedded["vectors"].get(path)
                space = embedded["layout_space_id"]
                if vector is None or len(vector) != embedded["dim"]:
                    raise RuntimeError(
                        f"media-index could not embed the generated image: {embedded.get('errors', {})}"
                    )
                vector = np.asarray(vector, dtype=np.float32).tolist()
                self.cache.put_vector(image["pixel_sha256"], space, vector)
        score = None
        if self.scorer is not None:
            try:
                if self.calibration != self.scorer.calibration:
                    raise ValueError("Scorer calibration changed")
                scores = await score_images(self.scorer, [Path(path)])
                if self.calibration != self.scorer.calibration:
                    raise ValueError("Scorer calibration changed")
                score = validate_scores(scores, 1, self.scorer.calibration)[0]
            except Exception:
                LOG.warning("Scoring failed for %s", path, exc_info=True)
        return Generated(image, score, vector, space)

    def _decode(self, encoded: bytes) -> Json:
        with Image.open(io.BytesIO(encoded)) as image:
            return self.cache.store_pixels(image)
