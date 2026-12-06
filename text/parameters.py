"""Parameter registry: typed components of theta, their metrics, moves and prompt rendering."""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SpaceConfig:
    scalar_step: float = 0.05
    simplex_step: float = 0.05
    simplex_min_move: float = 0.10
    simplex_extra_support: int = 2
    root_scalar_mean: float = 0.5
    root_scalar_std: float = 0.18
    root_scalar_margin: float = 0.10
    root_simplex_alpha: float = 0.8
    root_binary_p: float = 0.5

    @classmethod
    def from_settings(cls, s) -> "SpaceConfig":
        return cls(
            scalar_step=s.SCALAR_QUANTIZATION_STEP,
            simplex_step=s.SIMPLEX_QUANTIZATION_STEP,
            simplex_min_move=s.SIMPLEX_MIN_MOVE,
            simplex_extra_support=s.SIMPLEX_EXTRA_SUPPORT,
            root_scalar_mean=s.ROOT_SCALAR_MEAN,
            root_scalar_std=s.ROOT_SCALAR_STD,
            root_scalar_margin=s.ROOT_SCALAR_MARGIN,
            root_simplex_alpha=s.ROOT_SIMPLEX_ALPHA,
            root_binary_p=s.ROOT_BINARY_P,
        )


class ParameterSpec(ABC):
    kind = ""
    is_discrete = False

    def __init__(self, entry: dict, cfg: SpaceConfig):
        self.name: str = entry["name"]
        self.group: str = entry.get("group", "misc")
        self.raw_weight = float(entry.get("weight", 1.0))
        self.weight = self.raw_weight  # normalized by ParameterSpace
        self.description: str = entry.get("description", "")
        self.cfg = cfg

    @abstractmethod
    def sample_root(self, rng: np.random.Generator) -> Any: ...

    @abstractmethod
    def distance(self, a: Any, b: Any) -> float:
        """Component distance in [0, 1]."""

    def min_move(self) -> float:
        return 0.0

    def move(self, value: Any, step: float, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    def jump(self, value: Any, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    @abstractmethod
    def to_json(self, value: Any) -> Any: ...

    @abstractmethod
    def from_json(self, data: Any) -> Any: ...

    @abstractmethod
    def prompt_value(self, value: Any) -> Any: ...

    @abstractmethod
    def legend(self) -> str: ...

    @abstractmethod
    def flatten(self, value: Any) -> dict[str, Any]: ...

    def columns(self) -> list[str]:
        return list(self.flatten(self.sample_root(np.random.default_rng(0))).keys())


class ScalarSpec(ParameterSpec):
    """Scalar in [0, 1] between two textual anchors; optionally log-scaled onto a real range."""

    kind = "scalar"

    def __init__(self, entry: dict, cfg: SpaceConfig):
        super().__init__(entry, cfg)
        self.step = float(entry.get("step", cfg.scalar_step))
        self.transform = entry.get("transform", "linear")
        if self.transform not in ("linear", "log"):
            raise ValueError(f"{self.name}: unknown transform {self.transform!r}")
        if self.transform == "log":
            lo, hi = entry["range"]
            self.lo, self.hi = float(lo), float(hi)
            self.unit = entry.get("unit", "")
            self.round_to = float(entry.get("round_to", 1))
        else:
            self.low_anchor = entry["low"]
            self.high_anchor = entry["high"]

    def quantize(self, u: float) -> float:
        q = round(float(u) / self.step) * self.step
        return float(min(1.0, max(0.0, round(q, 6))))

    def sample_root(self, rng):
        c = self.cfg
        lo, hi = c.root_scalar_margin, 1.0 - c.root_scalar_margin
        for _ in range(1000):
            x = rng.normal(c.root_scalar_mean, c.root_scalar_std)
            if lo <= x <= hi:
                return self.quantize(x)
        return self.quantize(min(hi, max(lo, c.root_scalar_mean)))

    def distance(self, a, b):
        return abs(float(a) - float(b))

    def min_move(self):
        return self.step

    def move(self, value, step, rng):
        direction = 1.0 if rng.random() < 0.5 else -1.0
        target = value + direction * step
        if not 0.0 <= target <= 1.0:
            alt = value - direction * step
            target = alt if 0.0 <= alt <= 1.0 else min(1.0, max(0.0, target))
        return self.quantize(target)

    def to_json(self, value):
        return float(value)

    def from_json(self, data):
        return float(data)

    def real_value(self, u: float):
        x = self.lo * (self.hi / self.lo) ** u
        x = round(x / self.round_to) * self.round_to
        return int(x) if float(x).is_integer() else round(x, 2)

    def prompt_value(self, value):
        if self.transform == "log":
            return self.real_value(value)
        return round(float(value), 2)

    def legend(self):
        if self.transform == "log":
            return f"- {self.name} (a number, in {self.unit}): {self.description}"
        return f"- {self.name} (0.0 to 1.0): 0.0 = {self.low_anchor}; 1.0 = {self.high_anchor}."

    def flatten(self, value):
        return {self.name: self.prompt_value(value)}


class SimplexSpec(ParameterSpec):
    """Mixture over labels. Distance is the Hellinger angle, moves are rotations of sqrt(p)."""

    kind = "simplex"

    def __init__(self, entry: dict, cfg: SpaceConfig):
        super().__init__(entry, cfg)
        labels = entry["labels"]
        if isinstance(labels, dict):
            self.labels = list(labels.keys())
            self.label_desc = dict(labels)
        else:
            self.labels = list(labels)
            self.label_desc = {}
        self.step = float(entry.get("step", cfg.simplex_step))
        self.alpha = float(entry.get("alpha", cfg.root_simplex_alpha))
        self._min_move = float(entry.get("min_move", cfg.simplex_min_move))

    def quantize(self, p):
        p = np.clip(np.asarray(p, dtype=float), 0.0, None)
        total = p.sum()
        p = p / total if total > 0 else np.full(len(p), 1.0 / len(p))
        units = int(round(1.0 / self.step))
        scaled = p * units
        base = np.floor(scaled + 1e-9).astype(int)
        rem = units - int(base.sum())
        if rem > 0:
            order = np.argsort(-(scaled - base))[:rem]
            base[order] += 1
        return np.round(base / units, 6)

    def sample_root(self, rng):
        return self.quantize(rng.dirichlet(np.full(len(self.labels), self.alpha)))

    def distance(self, a, b):
        bc = float(np.sum(np.sqrt(np.asarray(a)) * np.sqrt(np.asarray(b))))
        return math.acos(min(1.0, max(-1.0, bc))) / (math.pi / 2.0)

    def min_move(self):
        return self._min_move

    def move(self, value, step, rng):
        p = np.asarray(value, dtype=float)
        n = len(p)
        u = np.sqrt(p)
        phi = step * math.pi / 2.0
        support = np.flatnonzero(u > 0)
        others = np.flatnonzero(u == 0)
        allowed = np.zeros(n, dtype=bool)
        allowed[support] = True
        k = min(len(others), self.cfg.simplex_extra_support)
        if k > 0:
            allowed[rng.choice(others, size=k, replace=False)] = True
        g = rng.normal(size=n) * allowed
        fresh = (u == 0) & allowed
        g[fresh] = np.abs(g[fresh])
        g -= float(g @ u) * u
        norm = float(np.linalg.norm(g))
        if norm < 1e-12:
            return self.quantize(p)
        t = g / norm
        v = np.abs(math.cos(phi) * u + math.sin(phi) * t)
        q = v**2
        return self.quantize(q / q.sum())

    def to_json(self, value):
        return {label: float(x) for label, x in zip(self.labels, value)}

    def from_json(self, data):
        return np.array([float(data[label]) for label in self.labels])

    def prompt_value(self, value):
        pairs = [(l, round(float(x), 2)) for l, x in zip(self.labels, value) if x > 0]
        pairs.sort(key=lambda kv: -kv[1])
        return dict(pairs)

    def legend(self):
        parts = []
        for label in self.labels:
            desc = self.label_desc.get(label, "")
            parts.append(f"{label} ({desc})" if desc else label)
        return (
            f"- {self.name} (proportions that sum to 1.0; labels not listed have share 0): "
            f"{self.description} Labels: {'; '.join(parts)}."
        )

    def flatten(self, value):
        return {f"{self.name}.{label}": round(float(x), 4) for label, x in zip(self.labels, value)}


class BinarySpec(ParameterSpec):
    kind = "binary"
    is_discrete = True

    def __init__(self, entry: dict, cfg: SpaceConfig):
        super().__init__(entry, cfg)
        self.p = float(entry.get("p", cfg.root_binary_p))

    def sample_root(self, rng):
        return bool(rng.random() < self.p)

    def distance(self, a, b):
        return float(bool(a) != bool(b))

    def jump(self, value, rng):
        return not bool(value)

    def to_json(self, value):
        return bool(value)

    def from_json(self, data):
        return bool(data)

    def prompt_value(self, value):
        return bool(value)

    def legend(self):
        return f"- {self.name} (true/false): {self.description}"

    def flatten(self, value):
        return {self.name: bool(value)}


class CategoricalSpec(ParameterSpec):
    kind = "categorical"
    is_discrete = True

    def __init__(self, entry: dict, cfg: SpaceConfig):
        super().__init__(entry, cfg)
        self.choices = list(entry["choices"])
        if len(self.choices) < 2:
            raise ValueError(f"{self.name}: categorical needs at least two choices")

    def sample_root(self, rng):
        return self.choices[int(rng.integers(len(self.choices)))]

    def distance(self, a, b):
        return float(a != b)

    def jump(self, value, rng):
        options = [c for c in self.choices if c != value]
        return options[int(rng.integers(len(options)))]

    def to_json(self, value):
        return str(value)

    def from_json(self, data):
        return str(data)

    def prompt_value(self, value):
        return str(value)

    def legend(self):
        return f"- {self.name} (one of: {', '.join(self.choices)}): {self.description}"

    def flatten(self, value):
        return {self.name: str(value)}


_KINDS: dict[str, type[ParameterSpec]] = {
    "scalar": ScalarSpec,
    "simplex": SimplexSpec,
    "binary": BinarySpec,
    "categorical": CategoricalSpec,
}


class ParameterSpace:
    """Product space of all components with the metric d = sqrt(sum_k w_k d_k^2), sum_k w_k = 1."""

    def __init__(self, specs: list[ParameterSpec], source_sha256: str = ""):
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate parameter names in parameter file.")
        total = sum(s.raw_weight for s in specs)
        if total <= 0:
            raise ValueError("Parameter weights must sum to a positive number.")
        for s in specs:
            s.weight = s.raw_weight / total
        self.specs = specs
        self.by_name = {s.name: s for s in specs}
        self.source_sha256 = source_sha256
        self.discrete_specs = [s for s in specs if s.is_discrete]
        self.continuous_specs = [s for s in specs if not s.is_discrete]
        self.continuous_groups: list[str] = []
        self.continuous_group_sizes: dict[str, int] = {}
        for s in self.continuous_specs:
            if s.group not in self.continuous_group_sizes:
                self.continuous_groups.append(s.group)
                self.continuous_group_sizes[s.group] = 0
            self.continuous_group_sizes[s.group] += 1
        self._legend: str | None = None

    @classmethod
    def from_file(cls, path: Path, cfg: SpaceConfig) -> "ParameterSpace":
        raw = Path(path).read_bytes()
        entries = json.loads(raw.decode("utf-8"))
        specs = []
        for entry in entries:
            kind = entry.get("type")
            if kind not in _KINDS:
                raise ValueError(f"Parameter {entry.get('name')!r}: unknown type {kind!r}")
            specs.append(_KINDS[kind](entry, cfg))
        return cls(specs, hashlib.sha256(raw).hexdigest())

    def sample_root(self, rng) -> dict[str, Any]:
        return {s.name: s.sample_root(rng) for s in self.specs}

    def distance(self, a: dict, b: dict) -> float:
        total = 0.0
        for s in self.specs:
            d = s.distance(a[s.name], b[s.name])
            total += s.weight * d * d
        return math.sqrt(total)

    def to_json(self, values: dict) -> dict:
        return {s.name: s.to_json(values[s.name]) for s in self.specs}

    def from_json(self, data: dict) -> dict:
        return {s.name: s.from_json(data[s.name]) for s in self.specs}

    def prompt_values(self, values: dict) -> dict:
        return {s.name: s.prompt_value(values[s.name]) for s in self.specs}

    def legend_text(self) -> str:
        if self._legend is None:
            self._legend = "\n".join(s.legend() for s in self.specs)
        return self._legend

    def columns(self) -> list[str]:
        cols: list[str] = []
        for s in self.specs:
            cols.extend(s.columns())
        return cols

    def flatten(self, values: dict) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s in self.specs:
            out.update(s.flatten(values[s.name]))
        return out
