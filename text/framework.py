"""Domain-independent four-element framework for hierarchical data generation.

Element 1: Distribution.generate_sample   - parametric sampling function (represents the distribution)
Element 2: Distribution.get_random_distribution - parameter sampler for the root (no input theta)
Element 3: Distribution.derivate          - stochastic child sampler (parent theta + scale -> child theta)
Element 4: next_scale                     - deterministic scale of the next level

The tree is a Markov process over theta with level-dependent kernels. Sibling separation is enforced by
rejection sampling and the parent-child distance contract is checked against the abstract divergence
exposed by Distribution.distance_to.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np

log = logging.getLogger(__name__)


class TreeBuildError(RuntimeError):
    pass


class Distribution(ABC):
    @classmethod
    @abstractmethod
    def get_random_distribution(cls, rng: np.random.Generator, **kwargs) -> Self:
        """Element 2: sample the root parameters without any input."""

    @abstractmethod
    def derivate(self, distance_scale: float, rng: np.random.Generator) -> Self:
        """Element 3: sample a child distribution at the given scale."""

    @abstractmethod
    def generate_sample(self, **kwargs) -> Any:
        """Element 1: draw one sample from this distribution."""

    @abstractmethod
    def distance_to(self, other: Self) -> float:
        """Abstract divergence D between two distributions."""

    @abstractmethod
    def describe(self) -> str: ...

    def __repr__(self) -> str:
        return self.describe()


def next_scale(scale: float, decay_factor: float) -> float:
    """Element 4: deterministic scale of the next level."""
    return scale / decay_factor


@dataclass
class Node:
    node_id: str
    parent_id: str | None
    level: int
    child_index: int | None
    scale: float | None
    distance_to_parent: float | None
    attempts: int
    distribution: Distribution
    is_leaf: bool = False
    children_ids: list[str] = field(default_factory=list)


@dataclass
class Tree:
    depth: int
    branching: int
    scales: list[float]
    nodes: dict[str, Node]
    root_id: str = "root"

    def leaves(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.is_leaf]

    def siblings_of(self, node: Node) -> list[Node]:
        if node.parent_id is None:
            return []
        return [self.nodes[c] for c in self.nodes[node.parent_id].children_ids if c != node.node_id]


def lca_level(id_a: str, id_b: str) -> int:
    """Level of the lowest common ancestor of two node ids (root has level 0)."""
    common = 0
    for x, y in zip(id_a.split("."), id_b.split(".")):
        if x != y:
            break
        common += 1
    return common - 1


class TreeBuilder:
    def __init__(
        self,
        distribution_cls: type[Distribution],
        *,
        depth: int,
        branching: int,
        root_scale: float,
        decay_factor: float,
        distance_tolerance: float,
        min_sibling_ratio: float,
        max_attempts: int,
    ):
        self.distribution_cls = distribution_cls
        self.depth = depth
        self.branching = branching
        self.root_scale = root_scale
        self.decay_factor = decay_factor
        self.tol = distance_tolerance
        self.min_sibling_ratio = min_sibling_ratio
        self.max_attempts = max_attempts

    def scales(self) -> list[float]:
        out, s = [], self.root_scale
        for _ in range(self.depth):
            out.append(s)
            s = next_scale(s, self.decay_factor)
        return out

    def build(self, rng: np.random.Generator, **root_kwargs) -> Tree:
        scales = self.scales()
        root_dist = self.distribution_cls.get_random_distribution(rng, **root_kwargs)
        root = Node("root", None, 0, None, None, None, 0, root_dist, is_leaf=self.depth == 0)
        tree = Tree(self.depth, self.branching, scales, {"root": root})
        frontier = [root]
        for level, scale in enumerate(scales):
            next_frontier: list[Node] = []
            for parent in frontier:
                made: list[Node] = []
                for idx in range(1, self.branching + 1):
                    dist, d, attempts = self._derive_child(parent, scale, made, rng, idx)
                    node = Node(
                        node_id=f"{parent.node_id}.#{idx}",
                        parent_id=parent.node_id,
                        level=level + 1,
                        child_index=idx,
                        scale=scale,
                        distance_to_parent=d,
                        attempts=attempts,
                        distribution=dist,
                        is_leaf=(level + 1 == self.depth),
                    )
                    made.append(node)
                    parent.children_ids.append(node.node_id)
                    tree.nodes[node.node_id] = node
                next_frontier.extend(made)
            frontier = next_frontier
        return tree

    def _derive_child(self, parent: Node, scale: float, siblings: list[Node], rng, idx: int):
        low, high = scale * (1 - self.tol), scale * (1 + self.tol)
        min_sib = self.min_sibling_ratio * scale
        rej_dist = rej_sib = 0
        for attempt in range(1, self.max_attempts + 1):
            cand = parent.distribution.derivate(scale, rng)
            d = parent.distribution.distance_to(cand)
            if not low <= d <= high:
                rej_dist += 1
                continue
            if any(cand.distance_to(s.distribution) < min_sib for s in siblings):
                rej_sib += 1
                continue
            return cand, d, attempt
        raise TreeBuildError(
            f"Could not derive child #{idx} of {parent.node_id} at scale {scale:.5f} within "
            f"{self.max_attempts} attempts (rejected: {rej_dist} by parent distance, {rej_sib} by "
            f"sibling distance). Try a larger scale, a finer quantization step, a larger "
            f"DISTANCE_TOLERANCE or a smaller MIN_SIBLING_DISTANCE_RATIO."
        )
