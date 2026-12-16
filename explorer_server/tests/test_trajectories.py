from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from explorer_server.scorers import HTTPScorer, load_scorer, score_images
from explorer_server.trajectories import (
    ReplaySample,
    TrajectoryStore,
    Waypoint,
    paired_replay,
    replay_positions,
)


class ScorerFixture:
    calibration = "prob_0_1"

    def __init__(self, score=0.75):
        self.value = score

    async def score(self, paths: list[Path]) -> list[float]:
        return [self.value] * len(paths)


async def test_plugin_and_http_score(tmp_path):
    plugin = load_scorer(f"{__name__}:ScorerFixture", score=0.43)
    image = tmp_path / "image.png"
    assert await score_images(plugin, [image]) == [0.43]

    async def score(request):
        assert await request.json() == {"paths": [str(image)]}
        return web.json_response({"scores": [0.43], "calibration": "prob_0_1"})

    app = web.Application()
    app.router.add_post("/score", score)
    async with TestServer(app) as server, aiohttp.ClientSession() as client:
        remote = HTTPScorer(client, str(server.make_url("/")), "prob_0_1")
        assert await remote.score([image]) == [0.43]
        with pytest.raises(ValueError, match="calibration"):
            await HTTPScorer(client, str(server.make_url("/")), "raw").score([image])


async def test_paired_held_out_replay_and_projection_persistence(tmp_path):
    store = TrajectoryStore(tmp_path)
    store.save_session({"workflow_id": "w", "seed_values": {"seed": str(2**64 - 1)}})
    w0 = Waypoint(
        "a", (2, 3, 4), 0, {"steps": 8}, {"seed": str(2**64 - 1)}, sample_key="sample"
    )
    w1 = Waypoint("b", (0, 2, 1), 0, {"steps": 16}, {"seed": "0"}, forward=(0, 0, 1))
    store.append(w0)
    with store.log.open("ab") as file:
        file.write(b'{"torn')
    assert store.waypoints() == [w0]
    store.append(w1)
    store = TrajectoryStore(tmp_path)
    assert store.load_session()["seed_values"] == {"seed": str(2**64 - 1)}
    waypoints = store.projected({"sample": (3, 4, 5)}, 1)
    assert waypoints[0].position == (3, 4, 5) and waypoints[0].coord_revision == 1
    assert waypoints[1] == w1

    async def evaluate(waypoint, binding):
        seed = int(binding["seed"])
        if waypoint.id == "b" and seed == 2:
            raise RuntimeError("failed prompt")
        return ReplaySample(
            f"/{waypoint.id}-{seed}.png",
            (seed + waypoint.theta["steps"]) / 20,
            [1, 2],
            0.5,
        )

    report = await paired_replay(
        waypoints,
        [{"seed": "1"}, {"seed": "2"}],
        evaluate,
        confirm=[{"seed": "3"}],
        calibration="prob_0_1",
    )
    assert report["calibration"] == "prob_0_1"
    cohort = report["eval"]
    assert cohort["waypoints"][0]["iqr"] == pytest.approx(0.025)
    assert cohort["waypoints"][0]["cosine_consistency"] == pytest.approx(1.0)
    assert cohort["waypoints"][1]["cosine_consistency"] is None
    assert cohort["waypoints"][1]["coverage"] == 0.5
    assert cohort["pairs"][0]["failed_seed_indices"] == [1]
    assert cohort["pairs"][0]["mean"] == pytest.approx(0.4)
    assert report["confirm"]["pairs"][0]["coverage"] == 1
    trajectory = replay_positions(waypoints, cohort, grid=False)
    grid = replay_positions(waypoints, cohort, grid=True)
    assert len(trajectory) == len(grid) == 4
    assert all(
        "group" not in point and point["mutable_position"]
        for point in trajectory + grid
    )
    assert grid[2]["position"] == (1, 0, pytest.approx(0.85))
    assert grid[3]["status"] == "failed"
    assert all(
        abs(axis - anchor) < 1
        for axis, anchor in zip(
            trajectory[0]["position"], waypoints[0].position, strict=True
        )
    )
    with pytest.raises(ValueError, match="held-out"):
        await paired_replay(waypoints, [{"seed": "0"}], evaluate)
