"""Exact parameter domains and cube lattice coordinates."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cached_property
from heapq import heappop, heappush
from math import ceil, dist, floor
from typing import Any

AXIS_MAX = 1 << 20
SEED_NAMES = {"seed", "noise_seed", "control_after_generate"}
type Value = str | int | float | bool
type Position = tuple[float, float, float]


def exact_int(value: Any) -> int:
    if type(value) is int:
        return value
    if (
        isinstance(value, str)
        and value.removeprefix("-").isascii()
        and value.removeprefix("-").isdecimal()
    ):
        return int(value)
    raise ValueError(f"Expected a decimal integer, got {value!r}")


@dataclass(frozen=True)
class FloatGrid:
    """An origin-anchored grid. For log grids, step is in base-10 decades."""

    low: Decimal
    high: Decimal
    step: Decimal
    origin: Decimal
    log: bool

    @cached_property
    def log_origin(self) -> Decimal:
        return self.origin.log10()

    def coordinate(self, value: Decimal) -> Fraction:
        if self.log:
            return Fraction(value.log10() - self.log_origin) / Fraction(self.step)
        return (Fraction(value) - Fraction(self.origin)) / Fraction(self.step)

    @cached_property
    def span(self) -> tuple[Fraction, Fraction]:
        return self.coordinate(self.low), self.coordinate(self.high)

    @cached_property
    def bounds(self) -> tuple[int, int]:
        return floor(self.span[0]), ceil(self.span[1])

    def snap(self, coordinate: Fraction) -> int:
        low, high = self.span
        lower, upper = self.bounds
        # A clipped edge step ends at the real bound, shortening its cell.
        if coordinate <= (low + lower + 1) / 2:
            return lower
        if coordinate >= (high + upper - 1) / 2:
            return upper
        return round(coordinate)

    def sample(self, unit: float) -> float:
        low, high = self.span
        return float(self.at(self.snap(low + Fraction(unit) * (high - low))))

    def feature(self, value: Value) -> float:
        point = min(self.high, max(self.low, Decimal(str(value))))
        low, high = self.span
        return float((self.coordinate(point) - low) / (high - low))

    def at(self, index: int | Decimal) -> Decimal:
        if index == 0:
            return self.origin
        with localcontext() as ctx:
            if self.log:
                low, high = self.span
                coordinate = Fraction(index)
                if coordinate <= low:
                    return self.low
                if coordinate >= high:
                    return self.high
                return ctx.power(Decimal(10), self.log_origin + self.step * index)
            ctx.prec = max(
                ctx.prec,
                self.origin.adjusted()
                - min(
                    int(self.origin.as_tuple().exponent),
                    int(self.step.as_tuple().exponent),
                )
                + 12,
            )
            return min(self.high, max(self.low, self.origin + index * self.step))


@dataclass(frozen=True)
class Domain:
    kind: str
    low: Decimal | int = 0
    high: Decimal | int = 1
    step: Decimal | int = 1
    choices: tuple[Value, ...] = ()
    log: bool = False

    def __post_init__(self) -> None:
        if self.log and self.kind != "FLOAT":
            raise ValueError("Log scale requires a FLOAT domain")

    @classmethod
    def from_schema(cls, node: str, name: str, spec: Sequence[Any]) -> "Domain":
        kind = spec[0]
        opts = spec[1] if len(spec) > 1 else {}
        if isinstance(kind, list):
            opts, kind = opts | {"choices": kind}, "COMBO"
        log = opts.get("scale") == "log" or opts.get("log") is True
        if log and (kind != "FLOAT" or node == "PoiExploreSeed" or name in SEED_NAMES):
            raise ValueError("Log scale requires a FLOAT domain")
        if kind == "BOOLEAN":
            return cls("BOOLEAN", choices=(False, True))
        if (
            node == "PoiExploreSeed"
            or name in SEED_NAMES
            or (kind == "INT" and exact_int(opts.get("max", 0)) >= 2**63)
        ):
            seed_low, seed_high, seed_step = (
                exact_int(opts.get(k, default))
                for k, default in (("min", 0), ("max", 2**64 - 1), ("step", 1))
            )
            domain = cls("nominal_int", seed_low, seed_high, seed_step)
        elif kind in {"COMBO", "STRING"}:
            choices = tuple(opts.get("choices", opts.get("options", ())))
            if len(choices) < 2 or len(set(choices)) != len(choices):
                raise ValueError("Categorical domains require distinct bounded choices")
            return cls("categorical", choices=choices)
        elif kind in {"FLOAT", "INT"}:
            if "min" not in opts or "max" not in opts:
                raise ValueError("Numeric domains require min and max")
            convert = (lambda v: Decimal(str(v))) if kind == "FLOAT" else exact_int
            lo, hi, step = (
                convert(opts["min"]),
                convert(opts["max"]),
                convert(opts.get("step", 1)),
            )
            domain = cls(
                kind,
                lo,
                hi,
                step,
                log=log,
            )
        else:
            raise ValueError(f"Unsupported domain {kind!r}")
        if any(
            isinstance(v, Decimal) and not v.is_finite()
            for v in (domain.low, domain.high, domain.step)
        ):
            raise ValueError("Domain bounds and step must be finite")
        if (
            domain.low >= domain.high
            or domain.step <= 0
            or (domain.log and domain.low <= 0)
        ):
            raise ValueError("Invalid domain bounds, step or log origin")
        if domain.count < 2:
            raise ValueError("Domain has fewer than two steps")
        return domain

    def float_grid(self, origin: Decimal) -> FloatGrid:
        low, high = Decimal(self.low), Decimal(self.high)
        if not origin.is_finite() or not low <= origin <= high:
            raise ValueError("Lattice origin is outside its domain")
        return FloatGrid(low, high, Decimal(self.step), origin, self.log)

    @cached_property
    def log_grid(self) -> FloatGrid:
        return self.float_grid(Decimal(self.low))

    @cached_property
    def count(self) -> int:
        if self.choices:
            return len(self.choices)
        if self.log:
            return self.log_grid.bounds[1] + 1
        if self.kind in {"INT", "nominal_int"}:
            return (int(self.high) - int(self.low)) // int(self.step) + 1
        return (Fraction(self.high) - Fraction(self.low)) // Fraction(self.step) + 1

    def at(self, index: int) -> Value:
        if self.kind == "nominal_int":
            return str(int(self.low) + index % self.count * int(self.step))
        if not 0 <= index < self.count:
            raise ValueError("Parameter index is outside its domain")
        if self.choices:
            return self.choices[index]
        if self.log:
            return float(self.log_grid.at(index))
        if self.kind == "FLOAT":
            return float(Fraction(self.low) + Fraction(self.step) * index)
        return int(self.low) + int(self.step) * index

    def index(self, value: Value) -> int:
        if self.choices:
            return self.choices.index(value)
        if self.kind in {"INT", "nominal_int"}:
            quotient, remainder = divmod(
                exact_int(value) - int(self.low), int(self.step)
            )
            index = quotient + (
                2 * remainder > self.step
                or (2 * remainder == self.step and quotient % 2 == 1)
            )
            return (
                index % self.count
                if self.kind == "nominal_int"
                else min(self.count - 1, max(0, index))
            )
        if self.log:
            point = min(Decimal(self.high), max(Decimal(self.low), Decimal(str(value))))
            return self.log_grid.snap(self.log_grid.coordinate(point))
        relative = (Fraction(str(value)) - Fraction(self.low)) / Fraction(self.step)
        return min(self.count - 1, max(0, round(relative)))

    def sample(self, unit: float) -> Value:
        if not 0 <= unit <= 1:
            raise ValueError("Expected a unit coordinate")
        if self.log:
            return self.log_grid.sample(unit)
        numerator, denominator = unit.as_integer_ratio()
        return self.at(min(self.count - 1, numerator * self.count // denominator))

    def feature(self, value: Value) -> float:
        if self.log:
            return self.log_grid.feature(value)
        index = self.index(value)
        if self.choices:
            return float(index)
        return index / (self.count - 1)

    def refine(self, value: Value, offset: str) -> float:
        if self.kind != "FLOAT":
            raise ValueError("Refinement requires a float domain")
        tenths = Decimal(offset)
        if not tenths.is_finite() or abs(tenths) > 10:
            raise ValueError(
                "Refinement must stay within one local step (-10 to 10 tenths)"
            )
        return float(self.float_grid(Decimal(str(value))).at(tenths / Decimal(10)))

    def refinement_distance(self, value: Value, refined: float) -> float:
        grid = self.float_grid(Decimal(str(value)))
        return float(grid.coordinate(Decimal(str(refined))))


def validate_dimensions(domains: Sequence[Domain]) -> None:
    if len(domains) > 3 and all(domain.kind == "nominal_int" for domain in domains):
        raise ValueError("Surrogate exploration needs at least one non-seed parameter")


class Lattice:
    def __init__(
        self, domains: Sequence[Domain], origins: Sequence[Value], radius: int = 2
    ):
        if (
            not 0 <= radius <= 256
            or not 1 <= len(domains) <= 3
            or len(origins) != len(domains)
        ):
            raise ValueError("Invalid lattice shape or frontier radius")
        self.domains = tuple(domains)
        self.origin = tuple(origins)
        self.grids = tuple(
            d.float_grid(Decimal(str(value))) if d.kind == "FLOAT" else None
            for d, value in zip(domains, origins, strict=True)
        )
        bounds = []
        for domain, origin, grid in zip(
            self.domains, self.origin, self.grids, strict=True
        ):
            if grid is not None:
                bound = grid.bounds
            elif domain.kind == "INT":
                step = int(domain.step)
                point = exact_int(origin)
                if not domain.low <= point <= domain.high:
                    raise ValueError("Lattice origin is outside its domain")
                bound = (
                    (int(domain.low) - point) // step,
                    -((point - int(domain.high)) // step),
                )
            elif domain.kind == "nominal_int":
                bound = -AXIS_MAX, AXIS_MAX
            else:
                index = domain.index(origin)
                bound = -index, domain.count - 1 - index
            bounds.append((max(-AXIS_MAX, bound[0]), min(AXIS_MAX, bound[1])))
        self.bounds = tuple(bounds)
        self.radius = radius

    def matches_legacy_frame(self) -> bool:
        return all(
            not domain.log and origin == domain.at(domain.index(origin))
            for domain, origin in zip(self.domains, self.origin, strict=True)
        )

    def remap_position(self, values: Sequence[Value], previous: Position) -> Position:
        coords = list(previous)
        for axis, (domain, origin, grid, value) in enumerate(
            zip(self.domains, self.origin, self.grids, values, strict=True)
        ):
            if grid is not None:
                coords[axis] = float(grid.coordinate(Decimal(str(value))))
            elif domain.kind == "INT":
                coords[axis] = (exact_int(value) - exact_int(origin)) / int(domain.step)
        return coords[0], coords[1], coords[2]

    def values(self, indices: Sequence[int]) -> tuple[Value, ...]:
        if len(indices) != len(self.domains):
            raise ValueError("Invalid lattice index dimension")
        return tuple(self._value(axis, index) for axis, index in enumerate(indices))

    def _value(self, axis: int, index: int) -> Value:
        low, high = self.bounds[axis]
        if not low <= index <= high:
            raise ValueError("Lattice index outside supported range")
        domain, origin, grid = self.domains[axis], self.origin[axis], self.grids[axis]
        if grid is not None:
            return float(grid.at(index))
        if domain.kind == "INT":
            step = int(domain.step)
            return min(
                int(domain.high), max(int(domain.low), exact_int(origin) + index * step)
            )
        return domain.at(domain.index(origin) + index)

    def frontier(self, position: Sequence[float]) -> Iterator[tuple[int, ...]]:
        center = tuple(position[: len(self.domains)])
        nearest = tuple(
            min(high, max(low, round(v)))
            for (low, high), v in zip(self.bounds, center, strict=True)
        )
        queue = [(dist(center, nearest), nearest)]
        visited = {nearest}
        while queue:
            distance, indices = heappop(queue)
            if distance > self.radius:
                break
            yield indices
            for axis, (low, high) in enumerate(self.bounds):
                for step in (-1, 1):
                    value = indices[axis] + step
                    if low <= value <= high:
                        neighbor = (*indices[:axis], value, *indices[axis + 1 :])
                        if neighbor not in visited:
                            visited.add(neighbor)
                            heappush(queue, (dist(center, neighbor), neighbor))
