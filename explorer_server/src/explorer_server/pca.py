"""Deterministic, float64 PCA frames in viewer cube units."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np
from numpy.typing import ArrayLike, NDArray

type Matrix = NDArray[np.float64]
Axes = tuple[int, int, int]


def normalized(vectors: ArrayLike) -> Matrix:
    data = np.asarray(vectors, dtype=np.float64)
    if data.ndim != 2 or min(data.shape) < 1 or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty finite matrix of layout vectors")
    largest = np.max(np.abs(data), axis=1, keepdims=True)
    scaled = data / np.where(largest == 0, 1.0, largest)
    lengths = np.linalg.norm(scaled, axis=1, keepdims=True)
    safe_lengths = np.where(lengths > 0, lengths, 1.0)
    tiny = largest < 1e-12 / safe_lengths
    result = scaled / safe_lengths
    np.divide(data, 1e-12, where=tiny, out=result)
    return result


def quantile_type7(values: ArrayLike, probability: float) -> float:
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    h = (len(ordered) - 1) * probability
    fraction = h - floor(h)
    return float((1 - fraction) * ordered[floor(h)] + fraction * ordered[ceil(h)])


def splitmix_sketch(rows: int, width: int) -> Matrix:
    state = 42
    mask = (1 << 64) - 1

    def words():
        nonlocal state
        for _ in range(rows * width):
            state = (state + 0x9E3779B97F4A7C15) & mask
            word = state
            word = ((word ^ (word >> 30)) * 0xBF58476D1CE4E5B9) & mask
            word = ((word ^ (word >> 27)) * 0x94D049BB133111EB) & mask
            yield ((word ^ (word >> 31)) >> 11) * 2.0**-52 - 1.0

    return np.fromiter(words(), dtype=np.float64).reshape((rows, width), order="F")


def threshold(largest: float) -> float:
    return max(1e-6 * largest, 1e-9)


def decompose(centered: Matrix) -> tuple[Matrix, Matrix]:
    rows, dim = centered.shape
    if rows > 5000:
        width = min(42, rows, dim)
        q, _ = np.linalg.qr(centered @ splitmix_sketch(dim, width), mode="reduced")
        for _ in range(4):
            inner, _ = np.linalg.qr(centered.T @ q, mode="reduced")
            q, _ = np.linalg.qr(centered @ inner, mode="reduced")
        small = q.T @ centered
        _, singular, vt = np.linalg.svd(small, full_matrices=False)
        if width == min(rows, dim):
            return singular, vt
        error = np.linalg.norm(centered - q @ small)
        lower = threshold(singular[0])
        upper = threshold(np.hypot(singular[0], error))
        rank = int(np.count_nonzero(singular > lower))
        next_singular = singular[rank] if rank < width else 0.0
        if (rank == 0 or singular[rank - 1] > upper) and np.hypot(
            next_singular, error
        ) <= lower:
            return singular, vt
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    return singular, vt


@dataclass(frozen=True)
class PCAFrame:
    layout_space_id: str
    mean: Matrix
    components: Matrix
    rank: int
    singular_values: Matrix
    explained_variance_ratio: Matrix
    scale: float
    fit_baseline_residual: float

    def center(self, vectors: ArrayLike, layout_space_id: str) -> Matrix:
        data = normalized(vectors)
        if layout_space_id != self.layout_space_id or data.shape[1] != len(self.mean):
            raise ValueError("Vector layout space differs from the fitted frame")
        return data - self.mean

    def transform(
        self, vectors: ArrayLike, layout_space_id: str, axes: Axes = (0, 1, 2)
    ) -> Matrix:
        centered = self.center(vectors, layout_space_id)
        if axes == (0, 1, 2):
            return default_projection(centered, self.components) * self.scale
        if len(axes) != 3 or any(
            not 0 <= axis < self.components.shape[1] for axis in axes
        ):
            raise ValueError("Requested PCA axes are not retained")
        return (centered @ self.components[:, axes]) * self.scale

    def residual_energy(self, vectors: ArrayLike, layout_space_id: str) -> float:
        return residual(self.center(vectors, layout_space_id), self.components)

    def refit_recommended(self, vectors: ArrayLike, layout_space_id: str) -> bool:
        return (
            self.residual_energy(vectors, layout_space_id)
            > self.fit_baseline_residual + 0.15
        )


def default_projection(centered: Matrix, components: Matrix) -> Matrix:
    projected = centered @ components[:, :3]
    return np.pad(projected, ((0, 0), (0, 3 - projected.shape[1])))


def residual(centered: Matrix, components: Matrix) -> float:
    basis = components[:, :3]
    error = centered - (centered @ basis) @ basis.T
    return float(
        np.mean(
            np.sum(error**2, axis=1) / np.maximum(np.sum(centered**2, axis=1), 1e-12)
        )
    )


def fit(vectors: ArrayLike, layout_space_id: str) -> PCAFrame:
    data = normalized(vectors)
    mean = data.mean(axis=0)
    centered = data - mean
    singular, vt = decompose(centered)
    rank = int(np.count_nonzero(singular > threshold(singular[0])))
    retained = min(rank, 32)
    components = vt[:retained].T.copy()
    for column in components.T:
        magnitudes = np.abs(column)
        anchor = np.flatnonzero(magnitudes >= magnitudes.max() - 1e-6)[0]
        if column[anchor] < 0:
            column *= -1
    s = singular[:retained]
    radii = np.linalg.norm(default_projection(centered, components), axis=1)
    q95 = quantile_type7(radii, 0.95)
    return PCAFrame(
        layout_space_id,
        mean,
        components,
        rank,
        s,
        s**2 / np.sum(centered**2) if rank else s.copy(),
        12.0 / q95 if rank and q95 >= 1e-9 else 1.0,
        residual(centered, components),
    )
