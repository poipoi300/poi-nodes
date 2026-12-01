import asyncio
import copy
import json
import math
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

from explorer_server.cache import Cache, Json, Signature, canonicalize

BRIDGE = Path(__file__).parent / "fixtures" / "bridge"


def fixture(name):
    return json.loads((BRIDGE / f"{name}.json").read_text())


INFO: Json = {
    "Source": {"input": {"required": {"value": ["FLOAT"], "mode": [["a", "b"], {}]}}},
    "PreviewImage": {
        "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}}
    },
    "PoiExploreFloat": {"input": {"required": {"value": ["FLOAT"]}}},
    "PoiExploreInt": {"input": {"required": {"value": ["INT"]}}},
}


def fingerprint(prompt, flags=None):
    result = fixture("fingerprint_response")
    result["replaced_prompt"] = prompt
    result["nodes"] = {
        key: {"cacheable": True, "id_sensitive": False, "reason": "ok"}
        for key in prompt
    }
    result["nodes"].update(flags or {})
    result["env_pin_parts"]["node_schemas"] = {
        node["class_type"]: "test-pin" for node in prompt.values()
    }
    return result


def workflow(value) -> Json:
    return {
        "1": {"class_type": "Source", "inputs": {"value": value, "mode": "a"}},
        "2": {
            "class_type": "PreviewImage",
            "inputs": {"images": ["1", 0], "filename_prefix": "irrelevant"},
        },
    }


def test_per_output_signature_ignores_selection_and_wrapper_controls():
    base = workflow(1.0)
    expected = canonicalize(fingerprint(base), INFO, "2")
    assert expected.cacheable
    wrapped = workflow(["9", 0])
    wrapped["9"] = {
        "class_type": "PoiExploreInt",
        "inputs": {
            "value": {"__value__": "1"},
            "label": "Slider",
            "min_value": 0,
            "max_value": 50,
            "step": 1,
            "enabled": True,
        },
    }
    wrapped["3"] = {"class_type": "PoiExploreFloat", "inputs": {"value": 3}}
    wrapped["2"]["inputs"]["filename_prefix"] = "different"
    wrapper_sig = canonicalize(fingerprint(wrapped), INFO, "2")
    assert wrapper_sig.cacheable and wrapper_sig.env_pin != expected.env_pin
    del wrapped["3"]
    wrapped["9"]["inputs"]["label"] = "Renamed slider"
    wrapped["9"]["inputs"]["value"] = 1
    assert canonicalize(fingerprint(wrapped), INFO, "2") == wrapper_sig
    assert canonicalize(fingerprint(workflow(1)), INFO, "2") == expected
    assert (
        canonicalize(fingerprint(workflow({"__value__": 1.0})), INFO, "2") == expected
    )

    wrapped["3"] = {"class_type": "PoiExploreFloat", "inputs": {"value": 3}}
    wrapped["9"]["inputs"]["value"] = ["3", 0]
    actual = canonicalize(fingerprint(wrapped), INFO, "2")
    assert actual.cacheable and actual.output_hash != expected.output_hash
    renumbered = {
        "77": wrapped["9"],
        "100": wrapped["1"],
        "101": wrapped["2"],
        "500": wrapped["3"],
    }
    renumbered = copy.deepcopy(renumbered)
    renumbered["101"]["inputs"]["images"] = ["100", 0]
    renumbered["100"]["inputs"]["value"] = ["77", 0]
    renumbered["77"]["inputs"]["value"] = ["500", 0]
    assert canonicalize(fingerprint(renumbered), INFO, "101") == actual


def test_hash_exact_float_asset_schema_and_id_sensitive_behavior():
    base = fingerprint(workflow(1.0))
    expected = canonicalize(base, INFO, "2")
    assert (
        canonicalize(fingerprint(workflow(math.nextafter(1.0, 2.0))), INFO, "2")
        != expected
    )
    assert canonicalize(fingerprint(workflow(0.0)), INFO, "2") != canonicalize(
        fingerprint(workflow(-0.0)), INFO, "2"
    )
    asset = copy.deepcopy(base)
    asset["assets"] = {"/comfy/input/source.png": "c" * 64}
    assert canonicalize(asset, INFO, "2") != expected
    changed_combo = copy.deepcopy(INFO)
    changed_combo["Source"]["input"]["required"]["mode"][0].append("c")
    assert canonicalize(base, changed_combo, "2") == expected
    changed_combo["Source"]["input"]["required"]["value"] = ["INT"]
    assert canonicalize(base, changed_combo, "2") != expected
    base["nodes"]["1"]["id_sensitive"] = True
    assert canonicalize(base, INFO, "2") != expected


@pytest.mark.parametrize("reason", ["NOT_IDEMPOTENT", "DYNPROMPT", "enable_expand"])
def test_unsafe_branches_bypass(reason):
    prompt = workflow(0.0)
    if reason == "enable_expand":
        prompt["1"]["inputs"]["enable_expand"] = True
        verdict = fingerprint(prompt)
    else:
        verdict = fingerprint(
            prompt, {"1": {"cacheable": False, "id_sensitive": True, "reason": reason}}
        )
    assert not canonicalize(verdict, INFO, "2").cacheable


def test_storage_separates_verified_index_from_immutable_executions_and_vectors(
    tmp_path,
):
    store = Cache(tmp_path)
    signature = Signature("key", "env", True)
    image = store.store_pixels(Image.new("RGBA", (2, 3), (4, 5, 6, 7)))
    assert store.store_pixels(Image.new("RGBA", (2, 3), (4, 5, 6, 7))) == image
    assert Path(image["path"]).read_bytes().startswith(b"\x89PNG")
    for i, verified in enumerate([False, True, False]):
        store.record(
            signature,
            str(i),
            "s",
            i,
            str(i),
            workflow(1),
            {},
            {},
            {"images": [image]},
            verified=verified,
        )
    with sqlite3.connect(store.database) as db:
        assert db.execute(
            "SELECT execution_id, cacheable FROM executions ORDER BY execution_id"
        ).fetchall() == [("0", 0), ("1", 1), ("2", 0)]
        assert db.execute("SELECT execution_id FROM cache_index").fetchall() == [("1",)]
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert store.lookup(signature) == {"images": [image]}
    assert store.lookup(Signature("key", "wrong", True)) is None
    pixels = image["pixel_sha256"]
    store.put_vector(pixels, "space-a", [0.0, 1.0])
    store.put_vector(pixels, "space-b", [2.0])
    assert store.get_vector(pixels, "space-a") == [0.0, 1.0]
    assert store.get_vector(pixels, "space-b") == [2.0]


async def test_single_flight_releases_after_error_and_cancel(tmp_path):
    cache = Cache(tmp_path)
    sig = Signature("key", "env", True)
    entered = asyncio.Event()
    blocked = asyncio.Event()

    async def leader():
        async with cache.reserve(sig):
            entered.set()
            await blocked.wait()
            raise RuntimeError("generation failed")

    async def follower():
        async with cache.reserve(sig):
            return "acquired"

    first = asyncio.create_task(leader())
    await entered.wait()
    abandoned = asyncio.create_task(follower())
    await asyncio.sleep(0)
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    next_in_line = asyncio.create_task(follower())
    blocked.set()
    with pytest.raises(RuntimeError, match="generation failed"):
        await first
    assert await asyncio.wait_for(next_in_line, 1) == "acquired"
    assert not cache.flights


def test_combo_keeps_runtime_string_and_pins_reachable_wrapper():
    info = copy.deepcopy(INFO)
    info["PoiExploreCombo"] = {"input": {"required": {"value": ["STRING"]}}}
    prompt = workflow(["9", 0])
    prompt["9"] = {"class_type": "PoiExploreCombo", "inputs": {"value": "01"}}
    wrapped = fingerprint(prompt)
    signature = canonicalize(wrapped, info, "2")
    prompt["9"]["inputs"]["value"] = "1"
    assert canonicalize(wrapped, info, "2").output_hash != signature.output_hash
    assert signature.cacheable
    wrapped["env_pin_parts"]["node_schemas"]["PoiExploreCombo"] = "updated-pin"
    assert canonicalize(wrapped, info, "2").env_pin != signature.env_pin
