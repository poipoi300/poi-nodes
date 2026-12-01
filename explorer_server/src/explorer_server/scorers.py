"""Optional scorer adapters. Model dependencies belong to the scorer host."""

import asyncio
import importlib
import inspect
from collections.abc import Awaitable
from math import isfinite
from pathlib import Path
from typing import Any, Protocol

import aiohttp
from PIL import Image


class ExplorerScorer(Protocol):
    calibration: str

    def score(self, paths: list[Path]) -> list[float] | Awaitable[list[float]]: ...


def load_scorer(spec: str, **options: Any) -> ExplorerScorer:
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError("Expected a scorer in module:ClassName form")
    scorer = getattr(importlib.import_module(module), name)(**options)
    if not callable(getattr(scorer, "score", None)) or not isinstance(
        getattr(scorer, "calibration", None), str
    ):
        raise ValueError(
            "Scorer must expose a callable score method and a calibration label"
        )
    return scorer


async def score_images(scorer: ExplorerScorer, paths: list[Path]) -> list[float]:
    if inspect.iscoroutinefunction(scorer.score):
        return await scorer.score(paths)
    result = await asyncio.to_thread(scorer.score, paths)
    if inspect.isawaitable(result):
        return await result
    return result


def validate_scores(scores: list[float], count: int, calibration: str) -> list[float]:
    if len(scores) != count or any(
        type(s) not in (float, int) or not isfinite(s) for s in scores
    ):
        raise ValueError("Scorer did not return one finite number per image")
    if calibration == "prob_0_1" and any(not 0 <= s <= 1 for s in scores):
        raise ValueError("Probability scores must be between zero and one")
    return [float(score) for score in scores]


class HTTPScorer:
    def __init__(self, http: aiohttp.ClientSession, url: str, calibration: str = "raw"):
        self.http = http
        self.url = url.rstrip("/") + "/score"
        self.calibration = calibration

    async def score(self, paths: list[Path]) -> list[float]:
        async with self.http.post(
            self.url, json={"paths": [str(p.resolve()) for p in paths]}
        ) as response:
            response.raise_for_status()
            result = await response.json()
        if result.get("calibration", self.calibration) != self.calibration:
            raise ValueError("Scorer calibration changed")
        return validate_scores(result["scores"], len(paths), self.calibration)


class AestheticShadowAdapter:
    calibration = "prob_0_1"

    def __init__(self, model: Any):
        self.model = model
        self.lock = asyncio.Lock()

    def _score(self, paths: list[Path]) -> list[float]:
        import torch  # type: ignore[import-not-found]

        transform = self.model.get_transform()
        arrays = []
        for path in paths:
            with Image.open(path) as image:
                arrays.append(transform(image.convert("RGB")))
        return [
            score
            for batch in range(0, len(arrays), self.model.batch_size)
            for score in self.model.predict_batch(
                torch.stack(arrays[batch : batch + self.model.batch_size]).to(
                    self.model.device
                )
            )
        ]

    async def score(self, paths: list[Path]) -> list[float]:
        async with self.lock:
            scores = await asyncio.to_thread(self._score, paths)
        return validate_scores(scores, len(paths), self.calibration)
