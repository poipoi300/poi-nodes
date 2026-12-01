"""Frozen embedding layouts and per-center mixed-domain Gaussian processes."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import ceil, exp

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from .domains import Domain, Value, validate_dimensions
from .pca import Matrix, PCAFrame, fit

NOISE = 1e-3
BETA = 0.35


def distance(
    a: Matrix, b: Matrix, categorical: Sequence[int], length: float = 1.0
) -> Matrix:
    continuous = [i for i in range(a.shape[1]) if i not in categorical]
    cont = (
        cdist(a[:, continuous], b[:, continuous], metric="sqeuclidean")
        if continuous
        else np.zeros((len(a), len(b)))
    )
    categories = (a[:, None, categorical] != b[None, :, categorical]).sum(axis=2)
    return (cont / (2 * length**2) + categories / (2 * 0.5**2)) / a.shape[1]


def kernel(a: Matrix, b: Matrix, categorical: Sequence[int], length: float) -> Matrix:
    return np.exp(-distance(a, b, categorical, length))


class LocalGP:
    def __init__(
        self,
        features: Matrix,
        positions: Matrix,
        categorical: Sequence[int],
        weights: Matrix | None = None,
    ):
        continuous = [i for i in range(features.shape[1]) if i not in categorical]
        self.features = features
        self.categorical = tuple(categorical)
        self.mean = positions.mean(axis=0)
        self.target_variance = np.maximum(positions.var(axis=0), 1e-4)
        self.length = 0.05
        if continuous and len(features) > 1:
            pairwise = cdist(features[:, continuous], features[:, continuous])
            np.fill_diagonal(pairwise, np.inf)
            self.length = float(np.clip(np.median(pairwise.min(axis=1)), 0.05, 1.0))
        covariance = kernel(features, features, categorical, self.length)
        covariance.flat[:: len(features) + 1] += (
            NOISE if weights is None else NOISE / weights
        )
        self.factor = cho_factor(covariance, lower=True)
        self.alpha = cho_solve(self.factor, positions - self.mean)

    def predict(self, candidates: Matrix) -> tuple[Matrix, Matrix]:
        cross = kernel(self.features, candidates, self.categorical, self.length)
        variance = np.maximum(
            0.0, 1.0 - np.sum(cross * cho_solve(self.factor, cross), axis=0)
        )
        return self.mean + cross.T @ self.alpha, variance[
            :, None
        ] * self.target_variance


def select_candidates(
    features: Matrix,
    positions: Matrix,
    target: Matrix,
    candidates: Matrix,
    categorical: Sequence[int],
    budget: int,
    weights: Matrix | None = None,
) -> list[int]:
    if budget <= 0 or len(candidates) == 0:
        return []
    count = min(budget, len(candidates))
    quota = ceil(count * 0.2)
    centers = np.argsort(np.linalg.norm(positions - target, axis=1), kind="stable")[:4]
    scores = np.full(len(candidates), -np.inf)
    for center in centers:
        neighbors = np.argsort(
            distance(features[center : center + 1], features, categorical)[0],
            kind="stable",
        )[:32]
        gp = LocalGP(
            features[neighbors],
            positions[neighbors],
            categorical,
            None if weights is None else weights[neighbors],
        )
        means, variance = gp.predict(candidates)
        ranks = -np.linalg.norm(means - target, axis=1) + BETA * np.sqrt(
            variance.sum(axis=1)
        )
        np.maximum(scores, ranks, out=scores)
    chosen = np.argsort(-scores, kind="stable")[: count - quota].tolist()
    separation = distance(candidates, features, categorical).min(axis=1)
    if chosen:
        np.minimum(
            separation,
            distance(candidates, candidates[chosen], categorical).min(axis=1),
            out=separation,
        )
    for _ in range(quota):
        separation[chosen] = -np.inf
        index = int(np.argmax(separation))
        chosen.append(index)
        np.minimum(
            separation,
            distance(candidates, candidates[index : index + 1], categorical)[:, 0],
            out=separation,
        )
    return chosen


@dataclass(frozen=True)
class Observation:
    key: str
    theta: tuple[Value, ...]
    vector: Sequence[float]


class Surrogate:
    def __init__(
        self,
        domains: Sequence[Domain],
        origin: Sequence[Value],
        seed: int,
        bootstrap: int = 16,
    ):
        validate_dimensions(domains)
        if (
            len(domains) <= 3
            or len(domains) != len(origin)
            or bootstrap not in {16, 32, 64}
        ):
            raise ValueError("Invalid surrogate dimension or bootstrap size")
        self.domains = tuple(domains)
        self.origin = tuple(origin)
        self.log_grids = {
            index: domain.float_grid(Decimal(str(value)))
            for index, (domain, value) in enumerate(
                zip(self.domains, origin, strict=True)
            )
            if domain.log
        }
        self.active = tuple(i for i, d in enumerate(domains) if d.kind != "nominal_int")
        self.categorical = tuple(
            j for j, i in enumerate(self.active) if domains[i].choices
        )
        self.seed = seed
        self.bootstrap_size = bootstrap
        self.batch = 0
        self.observed: list[Observation] = []
        self.history: list[Observation] = []
        self.prior: list[Observation] = []
        self.positions: Matrix = np.empty((0, 3))
        self.coord_revision = 0
        self.layout_space_id: str | None = None
        self.frame: PCAFrame | None = None
        self.warning: str | None = None

    def _sobol(self, power: int, seed: int) -> list[tuple[Value, ...]]:
        points = qmc.Sobol(len(self.active), scramble=True, seed=seed).random_base2(
            power
        )
        rows = []
        for point in points:
            values = list(self.origin)
            for i, unit in zip(self.active, point, strict=True):
                grid = self.log_grids.get(i)
                values[i] = (
                    grid.sample(float(unit))
                    if grid
                    else self.domains[i].sample(float(unit))
                )
            rows.append(tuple(values))
        return rows

    def bootstrap(self) -> list[tuple[Value, ...]]:
        return self._sobol(self.bootstrap_size.bit_length() - 1, self.seed)

    @staticmethod
    def grid(index: int) -> tuple[float, float, float]:
        return float(index % 8), 0.0, float(index // 8)

    def add(self, observation: Observation, layout_space_id: str) -> None:
        if self.layout_space_id not in {None, layout_space_id}:
            raise ValueError("Cannot mix embedding layout spaces")
        self.layout_space_id = layout_space_id
        self.observed.append(observation)
        if self.frame is not None:
            self._project()

    def projected(self) -> dict[str, Matrix]:
        cohort = self.history + self.observed
        if not self.frame or not cohort:
            return {}
        positions = self.frame.transform(
            [obs.vector for obs in cohort], self.frame.layout_space_id
        )
        return {obs.key: pos for obs, pos in zip(cohort, positions, strict=True)}

    def _project(self) -> None:
        cohort = self.observed + self.prior
        if self.frame and cohort:
            self.positions = self.frame.transform(
                [obs.vector for obs in cohort], self.frame.layout_space_id
            )

    def refit(self) -> bool:
        if not self.layout_space_id or not (self.history or self.observed):
            return False
        vectors = [observation.vector for observation in self.history + self.observed]
        frame = fit(vectors, self.layout_space_id)
        if (
            frame.rank == 0
            or np.linalg.norm(
                frame.transform(vectors, self.layout_space_id), axis=1
            ).max()
            < 1e-9
        ):
            self.warning = "Embeddings have no usable spread. Samples remain in the current layout."
            return False
        self.frame = frame
        self.coord_revision += 1
        self.warning = None
        self._project()
        return True

    def features(self, rows: Sequence[Sequence[Value]]) -> Matrix:
        return np.array(
            [
                [
                    self.log_grids[i].feature(row[i])
                    if i in self.log_grids
                    else self.domains[i].feature(row[i])
                    for i in self.active
                ]
                for row in rows
            ],
            dtype=np.float64,
        )

    def propose(
        self,
        target: Sequence[float],
        budget: int,
        seen: Sequence[tuple[Value, ...]] = (),
    ) -> list[tuple[Value, ...]]:
        self.batch += 1
        used = set(seen) | {o.theta for o in self.observed}
        rows = [
            row
            for row in dict.fromkeys(self._sobol(10, self.seed + self.batch))
            if row not in used
        ]
        cohort = self.observed + self.prior
        if not self.frame or not cohort or not rows:
            return rows[:budget]
        axes = min(self.frame.rank, 3)
        weights = np.array(
            [1.0] * len(self.observed)
            + [warm_weight(len(self.observed))] * len(self.prior)
        )
        picks = select_candidates(
            self.features([o.theta for o in cohort]),
            self.positions[:, :axes],
            np.asarray(target, dtype=np.float64)[:axes],
            self.features(rows),
            self.categorical,
            budget,
            weights,
        )
        return [rows[i] for i in picks]

    def branch(
        self, binding: dict[int, Value], warm_start: bool = False
    ) -> "Surrogate":
        origin = list(self.origin)
        for index, value in binding.items():
            domain = self.domains[index]
            if domain.kind != "nominal_int":
                raise ValueError("Only nominal seeds may change when branching")
            origin[index] = domain.at(domain.index(value))
        branch = Surrogate(self.domains, origin, self.seed, self.bootstrap_size)
        branch.history = self.history + self.observed
        branch.frame = self.frame
        branch.coord_revision = self.coord_revision
        branch.layout_space_id = self.layout_space_id
        if warm_start:
            branch.prior = self.observed.copy()
            branch._project()
        return branch


def warm_weight(n_new: int) -> float:
    return max(np.finfo(float).tiny, 0.25 * exp(-n_new / 8.0))
