"""Concrete Distribution: text distribution induced by a prompt parameterized by theta."""

from __future__ import annotations

import json
import math
from collections import Counter  # noqa: F401
from dataclasses import dataclass
from typing import Any, Callable, Self

import numpy as np

from framework import Distribution
from parameters import ParameterSpace
from prompting import Nuisance, PromptBuilder


@dataclass(frozen=True)
class KernelConfig:
    discrete_budget_fraction: float = 0.4
    discrete_jump_prob: float = 0.6
    group_alpha: float = 0.5
    component_alpha: float = 2.0
    reference_step: float = 0.35
    extra_active: int = 2

    @classmethod
    def from_settings(cls, s) -> "KernelConfig":
        return cls(
            discrete_budget_fraction=s.KERNEL_DISCRETE_BUDGET_FRACTION,
            discrete_jump_prob=s.KERNEL_DISCRETE_JUMP_PROB,
            group_alpha=s.KERNEL_GROUP_ALPHA,
            component_alpha=s.KERNEL_COMPONENT_ALPHA,
            reference_step=s.KERNEL_REFERENCE_STEP,
            extra_active=s.KERNEL_EXTRA_ACTIVE,
        )


@dataclass(frozen=True)
class GeneratedSample:
    prompt: str
    text: str | None


class TextDistribution(Distribution):
    """theta -> prompt(theta) -> LLM. Sampling the LLM output is sampling from this distribution."""

    def __init__(self, space: ParameterSpace, kernel: KernelConfig, values: dict[str, Any]):
        self.space = space
        self.kernel = kernel
        self.values = values

    # -- element 2
    @classmethod
    def get_random_distribution(cls, rng: np.random.Generator, *, space: ParameterSpace,
                                kernel: KernelConfig) -> Self:
        return cls(space, kernel, space.sample_root(rng))

    # -- element 3
    def derivate(self, distance_scale: float, rng: np.random.Generator) -> Self:
        """Spend the budget B = scale^2 of the weighted squared distance.

        1. Discrete components jump only if they are cheap (weight <= fraction * B), so coarse
           changes appear at high scales and freeze at low scales.
        2. The remaining budget goes to a small active set of continuous components, chosen
           group-sparsely, so each child differs from its parent along a few interpretable axes.
        """
        k, space = self.kernel, self.space
        budget = distance_scale**2
        new = dict(self.values)
        spent = 0.0

        discrete = list(space.discrete_specs)
        rng.shuffle(discrete)
        for spec in discrete:
            if spent + spec.weight <= k.discrete_budget_fraction * budget and rng.random() < k.discrete_jump_prob:
                new[spec.name] = spec.jump(self.values[spec.name], rng)
                spent += spec.weight

        remaining = budget - spent
        if remaining > 1e-12 and space.continuous_specs:
            for spec, step in self._allocate_steps(remaining, rng).items():
                new[spec.name] = spec.move(self.values[spec.name], step, rng)
        return type(self)(space, k, new)

    def _allocate_steps(self, remaining: float, rng: np.random.Generator) -> dict:
        k = self.kernel
        cont = self.space.continuous_specs
        mean_w = float(np.mean([s.weight for s in cont]))
        n_ref = remaining / (mean_w * k.reference_step**2)
        n = int(min(len(cont), max(1, math.ceil(n_ref) + int(rng.integers(0, k.extra_active + 1)))))

        groups = self.space.continuous_groups
        sizes = self.space.continuous_group_sizes
        g_w = dict(zip(groups, rng.dirichlet(np.full(len(groups), k.group_alpha))))
        p = np.array([g_w[s.group] / sizes[s.group] for s in cont]) + 1e-9
        p /= p.sum()
        chosen = rng.choice(len(cont), size=n, replace=False, p=p)
        active = [cont[int(i)] for i in chosen]

        rho = rng.dirichlet(np.full(len(active), k.component_alpha))
        idx = list(range(len(active)))
        while True:
            r = rho[idx] / rho[idx].sum()
            d = np.array([math.sqrt(ri * remaining / active[i].weight) for ri, i in zip(r, idx)])
            small = [j for j, i in enumerate(idx) if d[j] < active[i].min_move()]
            if not small:
                break
            if len(small) == len(idx):
                best = idx[int(np.argmax(d))]
                idx = [best]
                d = np.array([math.sqrt(remaining / active[best].weight)])
                break
            idx = [i for j, i in enumerate(idx) if j not in small]
        return {active[i]: min(1.0, float(di)) for i, di in zip(idx, d)}

    # -- element 1
    def build_prompt(self, nuisance: Nuisance) -> str:
        return PromptBuilder(self.space).build(self.values, nuisance)

    def generate_sample(self, *, nuisance: Nuisance, llm: Callable[[str], str | None]) -> GeneratedSample:
        prompt = self.build_prompt(nuisance)
        return GeneratedSample(prompt=prompt, text=llm(prompt))

    # -- misc
    def distance_to(self, other: "TextDistribution") -> float:
        return self.space.distance(self.values, other.values)

    def to_json(self) -> dict:
        return self.space.to_json(self.values)

    @classmethod
    def from_json(cls, space: ParameterSpace, kernel: KernelConfig, data: dict) -> "TextDistribution":
        return cls(space, kernel, space.from_json(data))

    def describe(self) -> str:
        return json.dumps(self.space.prompt_values(self.values), ensure_ascii=False)
