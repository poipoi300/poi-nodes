import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import qmc

from explorer_server.domains import AXIS_MAX, Domain, Lattice, validate_dimensions
from explorer_server.pca import fit, quantile_type7
from explorer_server.surrogate import (
    LocalGP,
    Observation,
    Surrogate,
    kernel,
    select_candidates,
    warm_weight,
)

PCA = Path(__file__).parent / "fixtures" / "pca"


def test_pca_manifest():
    manifest = (PCA / "SHA256SUMS").read_bytes()
    expected_digest = "f7ba058f30a72372a4fd38ac15a0b50f80ccac42fd3224decf331dd6e5e196ed"
    assert hashlib.sha256(manifest).hexdigest() == expected_digest
    assert len(manifest.splitlines()) == 9
    for entry in manifest.decode().splitlines():
        digest, filename = entry.split()
        assert hashlib.sha256((PCA / filename).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("fixture", sorted(PCA.glob("*.json")), ids=lambda p: p.stem)
def test_pca_golden(fixture):
    case = json.loads(fixture.read_text())
    expected = case["expected"]
    if fixture.stem == "quantile_type7":
        np.testing.assert_allclose(
            [
                quantile_type7(samples, case["probability"])
                for samples in case["samples"]
            ],
            expected["quantiles"],
            atol=1e-12,
        )
        return
    space = case["layout_space_id"]["model_id"]
    vectors = case["vectors"]
    frame = fit(vectors, space)
    assert frame.rank == expected["rank"]
    for field in ("mean", "singular_values", "explained_variance_ratio"):
        np.testing.assert_allclose(getattr(frame, field), expected[field], atol=1e-10)
    if "projector_blocks" in case:
        for (start, end), expected_projector in zip(
            case["projector_blocks"], expected["projectors"], strict=True
        ):
            columns = frame.components[:, start:end]
            np.testing.assert_allclose(
                columns @ columns.T, expected_projector, rtol=0, atol=1e-5
            )
    else:
        np.testing.assert_allclose(
            frame.components, expected["components"], rtol=0, atol=1e-5
        )
        np.testing.assert_allclose(
            frame.transform(vectors, space), expected["coordinates"], rtol=0, atol=1e-5
        )
        assert frame.scale == pytest.approx(expected["scale"], abs=1e-10)
        assert frame.fit_baseline_residual == pytest.approx(
            expected["fit_baseline_residual"], abs=1e-10
        )
    for name, cohort in case.get("out_of_sample", {}).items():
        out = expected["out_of_sample"][name]
        np.testing.assert_allclose(
            frame.transform(cohort, space), out["coordinates"], rtol=0, atol=1e-5
        )
        np.testing.assert_allclose(
            frame.transform(cohort, space, tuple(case["selected_axes"])),
            out["selected_coordinates"],
            rtol=0,
            atol=1e-5,
        )
        assert frame.residual_energy(cohort, space) == pytest.approx(
            out["residual_energy"], abs=1e-10
        )
        assert frame.refit_recommended(cohort, space) is out["refit_recommended"]


def test_large_pca_sketch_and_exact_rank_fallback(monkeypatch):
    rng = np.random.default_rng(42)
    original = np.linalg.svd
    seen = []

    def observed(matrix, **kwargs):
        seen.append(matrix.shape)
        return original(matrix, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", observed)
    data = np.pad(rng.normal(size=(5001, 3)), ((0, 0), (0, 42)))
    frame = fit(data, "large-low-rank")
    assert frame.rank == 3 and seen == [(42, 45)]
    seen.clear()
    frame = fit(rng.normal(size=(5001, 45)), "large-full-rank")
    assert frame.rank == 45 and frame.components.shape == (45, 32)
    assert seen == [(42, 45), (5001, 45)]
    with pytest.raises(ValueError, match="differs"):
        frame.transform([[0.0] * 45], "other")


def test_domain_exactness_and_frontier():
    seed = Domain.from_schema(
        "PoiExploreSeed", "value", ["STRING", {"min": "0", "max": str(2**80 - 1)}]
    )
    assert seed.at(-1) == str(2**80 - 1)
    assert seed.at(2**80 + 7) == "7"
    assert seed.index(str(2**80 + 7)) == 7
    assert seed.index(str(2**80 - 1)) == 2**80 - 1
    integer = Domain.from_schema(
        "Other", "index", ["INT", {"min": 0, "max": 2**63 - 1, "step": 1}]
    )
    assert integer.at(2**53 + 1) == 2**53 + 1
    floating = Domain.from_schema(
        "Other",
        "width",
        ["FLOAT", {"min": "0.1", "max": "1.0", "step": "0.1", "scale": "log"}],
    )
    assert floating.low == Decimal("0.1")
    assert floating.at(2) == pytest.approx(0.1 * 10**0.2)
    assert floating.refine(0.3, "1") == pytest.approx(0.3 * 10**0.01)
    assert 0.2 <= float(floating.sample(0.5)) <= 0.4
    assert Domain.from_schema("Other", "fruit", [["kiwi", "plum"]]).at(1) == "plum"
    assert Domain.from_schema("Other", "flag", ["BOOLEAN"]).at(0) is False
    lattice = Lattice([integer, seed], [4, "0"], 2)
    assert lattice.values((0, 0)) == (4, "0")
    assert lattice.values((0, -1))[1] == str(2**80 - 1)
    assert list(lattice.frontier((AXIS_MAX, 0, 0)))[0] == (AXIS_MAX, 0)
    assert all(
        x <= AXIS_MAX and (x - AXIS_MAX) ** 2 + y**2 <= 4
        for x, y in lattice.frontier((AXIS_MAX, 0, 0))
    )
    with pytest.raises(ValueError):
        lattice.values((AXIS_MAX + 1, 0))
    with pytest.raises(ValueError):
        Lattice([integer], [4], 257)
    with pytest.raises(ValueError, match="non-seed"):
        validate_dimensions([seed] * 4)


@pytest.mark.parametrize(
    "spec",
    [
        ["STRING"],
        ["INT", {"min": 0, "max": 2, "step": 0}],
        ["FLOAT", {"min": 0, "max": 2, "scale": "log"}],
        ["INT", {"min": 2, "max": 2}],
    ],
)
def test_invalid_domains(spec):
    with pytest.raises(ValueError):
        Domain.from_schema("Other", "value", spec)


@pytest.mark.parametrize("size", [16, 32, 64])
def test_surrogate_bootstrap_degenerate_refit_and_seed_branch(size):
    integer = Domain.from_schema("Other", "value", ["INT", {"min": 0, "max": 255}])
    seed = Domain.from_schema("PoiExploreSeed", "value", ["STRING"])
    surrogate = Surrogate(
        [integer] * 3 + [seed], [0, 0, 0, "9007199254740993"], 11, size
    )
    bootstrap = surrogate.bootstrap()
    assert len(bootstrap) == size and all(
        row[-1] == "9007199254740993" for row in bootstrap
    )
    assert bootstrap == surrogate.bootstrap()
    assert len({surrogate.grid(i) for i in range(size)}) == size
    for i, theta in enumerate(bootstrap):
        surrogate.add(Observation(str(i), theta, [1, 0, 0]), "test")
    assert not surrogate.refit() and surrogate.warning and surrogate.coord_revision == 0
    surrogate.add(Observation("new", (0, 0, 0, "9007199254740993"), [0, 1, 0]), "test")
    assert surrogate.refit() and surrogate.coord_revision == 1
    assert len(surrogate.positions) == size + 1
    assert surrogate.refit() and surrogate.coord_revision == 2
    branch = surrogate.branch({3: "9007199254740995"}, warm_start=True)
    assert branch.frame is surrogate.frame and branch.coord_revision == 2
    assert len(branch.projected()) == size + 1
    assert branch.refit() and len(branch.projected()) == size + 1
    assert warm_weight(8) == pytest.approx(0.25 / np.e)
    assert all(row[-1] == "9007199254740995" for row in branch.propose([3, 0, 0], 5))


def test_four_point_binary_kernel_is_strictly_psd():
    features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    matrix = kernel(features, features, [0, 1], length=0.05)
    assert np.all(np.linalg.eigvalsh(matrix) > 0)
    assert np.linalg.cholesky(matrix).shape == (4, 4)
    positions = np.column_stack([features, features[:, 0] + features[:, 1]])
    gp = LocalGP(features, positions, [0, 1])
    mean, var = gp.predict(features)
    np.testing.assert_allclose(mean, positions, atol=0.004)
    assert np.all(var > 0)


def test_equal_budget_target_region_hit_rate():
    # Predefined 12 landscapes, 64 shared observations, 20 new evaluations, 20% exploration.
    # Report only the synthetic hit rate. Count each proposal once, including misses.
    gp_rates: list[float] = []
    baseline_rates: list[float] = []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        basis = np.linalg.qr(rng.normal(size=(5, 3)))[0]

        def landscape(theta):
            centered = (theta - 0.5) @ basis
            return 20 * (centered + 0.10 * np.sin(np.pi * centered))

        train = qmc.Sobol(5, seed=200 + seed).random_base2(6)
        positions = landscape(train)
        target = landscape(rng.uniform(0.25, 0.75, size=(1, 5)))[0]
        candidate_pool = qmc.Sobol(5, seed=300 + seed).random_base2(10)
        chosen = select_candidates(train, positions, target, candidate_pool, (), 20)
        gp_theta = candidate_pool[chosen]
        nearest = np.argsort(np.linalg.norm(positions - target, axis=1))[:4]
        baseline_theta = np.concatenate(
            [
                np.clip(
                    np.repeat(train[nearest], 4, axis=0)
                    + rng.normal(0, 0.09, size=(16, 5)),
                    0,
                    1,
                ),
                rng.uniform(size=(4, 5)),
            ]
        )
        assert gp_theta.shape == baseline_theta.shape == (20, 5)
        assert (
            len(np.unique(gp_theta, axis=0))
            == len(np.unique(baseline_theta, axis=0))
            == 20
        )
        for theta, rates in ((gp_theta, gp_rates), (baseline_theta, baseline_rates)):
            actual = landscape(theta)
            assert np.isfinite(actual).all()
            rates.append(float(np.mean(np.linalg.norm(actual - target, axis=1) <= 1.8)))
    gp, baseline = float(np.mean(gp_rates)), float(np.mean(baseline_rates))
    print(
        f"12 × 20 candidates: GP {gp:.2%} (range {min(gp_rates):.0%}–{max(gp_rates):.0%}), "
        f"k-NN perturbation + random {baseline:.2%} (range {min(baseline_rates):.0%}–{max(baseline_rates):.0%})"
    )
    assert gp >= baseline + 0.05


def test_log_scale_requires_float():
    with pytest.raises(ValueError, match="FLOAT"):
        Domain.from_schema(
            "Other", "width", ["INT", {"min": 1, "max": 100, "scale": "log"}]
        )


def test_log_scale_sobol_decades_and_geometric_lattice():
    domain = Domain.from_schema(
        "Other",
        "width",
        ["FLOAT", {"min": 1e-4, "max": 1.0, "step": "0.1", "scale": "log"}],
    )
    surrogate = Surrogate([domain] * 4, [0.0125] * 4, seed=31, bootstrap=64)
    values = np.asarray(surrogate.bootstrap())[:, 0]
    counts, _ = np.histogram(values, bins=[1e-4, 1e-3, 1e-2, 1e-1, 1])
    assert np.all(counts >= 12)
    assert np.count_nonzero(values == 1e-4) <= 2

    lattice = Lattice([domain], [0.0125])
    points = [float(lattice.values((i,))[0]) for i in (-1, 0, 1)]
    assert points[1] == 0.0125
    assert points[2] / points[1] == pytest.approx(10**0.1)
    assert points[1] / points[0] == pytest.approx(10**0.1)
    interior = values[(1e-4 < values) & (values < 1)]
    np.testing.assert_allclose(
        np.log10(interior / points[1]) / 0.1,
        np.round(np.log10(interior / points[1]) / 0.1),
        atol=1e-10,
    )


def test_linear_lattice_uses_exact_origin_and_half_step_refinement():
    domain = Domain.from_schema(
        "Other", "width", ["FLOAT", {"min": 0, "max": 1, "step": "0.01"}]
    )
    lattice = Lattice([domain], [0.125])
    grid = lattice.grids[0]
    assert grid is not None and grid.at(0) == Decimal("0.125")
    assert lattice.values((0,)) == (0.125,)
    assert lattice.values((1,)) == (0.135,)
    assert domain.refine(0.125, "5") == 0.13
    assert domain.refine(0.125, "-5") == 0.12
    with pytest.raises(ValueError, match="step"):
        domain.refine(0.125, "11")


def test_gp_variance_uses_per_axis_target_units():
    features = np.array([[0], [0.5], [1]])
    positions = np.column_stack([features[:, 0], 10 * features[:, 0], np.zeros(3)])
    gp = LocalGP(features, positions, [])
    _, variance = gp.predict(np.array([[0.2], [0.7]]))
    assert variance.shape == (2, 3)
    np.testing.assert_allclose(variance[:, 1], 100 * variance[:, 0])
    np.testing.assert_allclose(
        variance[:, 2], 1e-4 / np.var(positions[:, 0]) * variance[:, 0]
    )
