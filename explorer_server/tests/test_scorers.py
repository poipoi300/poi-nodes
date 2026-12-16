import asyncio
from pathlib import Path

import pytest

from explorer_server.scorers import load_scorer, score_images


class SyncScorer:
    calibration = "prob_0_1"

    def score(self, paths: list[Path]) -> list[float]:
        return [0.25 for _ in paths]


class AsyncScorer:
    calibration = "prob_0_1"

    async def score(self, paths: list[Path]) -> list[float]:
        await asyncio.sleep(0)
        return [0.25 for _ in paths]


class InvalidScorer:
    calibration = "raw"
    score = None


@pytest.mark.parametrize("name", ["SyncScorer", "AsyncScorer"])
async def test_load_scorer_accepts_sync_and_async(name):
    scorer = load_scorer(f"{__name__}:{name}")
    assert await score_images(scorer, [Path("image.png")]) == [0.25]


def test_load_scorer_rejects_noncallable_score():
    with pytest.raises(ValueError, match="callable score"):
        load_scorer(f"{__name__}:InvalidScorer")
