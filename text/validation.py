"""Tree validation without any LLM calls: distance contract, sibling separation, LCA ordering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from framework import Tree, lca_level


@dataclass
class ValidationReport:
    checks: list[dict] = field(default_factory=list)
    lca_violation_rate: float = 0.0
    leaf_ids: list[str] = field(default_factory=list)
    distance_matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    lca_matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=int))
    level_stats: list[dict] = field(default_factory=list)
    level_pair_violations: list[dict] = field(default_factory=list)
    worst_case_margins: list[dict] = field(default_factory=list)
    worst_case_guarantee: bool = False

    @property
    def passed(self) -> bool:
        return all(c["passed"] for c in self.checks)

    def summary(self) -> dict:
        return {
            "passed": self.passed,
            "lca_violation_rate": self.lca_violation_rate,
            "worst_case_lca_guarantee": self.worst_case_guarantee,
            "checks": self.checks,
            "level_stats": self.level_stats,
            "level_pair_violations": self.level_pair_violations,
        }


def validate_tree(tree: Tree, *, tolerance: float, min_sibling_ratio: float,
                  max_violation_rate: float) -> ValidationReport:
    rep = ValidationReport()
    nodes = tree.nodes

    expected_leaves = tree.branching**tree.depth
    leaves = tree.leaves()
    rep.checks.append({"check": "leaf_count", "passed": len(leaves) == expected_leaves,
                       "detail": f"{len(leaves)} leaves, expected {expected_leaves}"})
    rep.checks.append({"check": "internal_nodes_have_children",
                       "passed": all(len(n.children_ids) == tree.branching for n in nodes.values() if not n.is_leaf),
                       "detail": f"every internal node has {tree.branching} children"})

    worst_dev = 0.0
    for n in nodes.values():
        if n.parent_id is None:
            continue
        d = nodes[n.parent_id].distribution.distance_to(n.distribution)
        worst_dev = max(worst_dev, abs(d / n.scale - 1.0))
    rep.checks.append({"check": "parent_child_distance", "passed": worst_dev <= tolerance + 1e-9,
                       "detail": f"max relative deviation from scale = {worst_dev:.4f} (tolerance {tolerance})"})

    min_ratio = float("inf")
    for n in nodes.values():
        if n.is_leaf and tree.depth == 0:
            continue
        kids = [nodes[c] for c in n.children_ids]
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                min_ratio = min(min_ratio, kids[i].distribution.distance_to(kids[j].distribution) / kids[i].scale)
    if min_ratio == float("inf"):
        min_ratio = float("nan")
    rep.checks.append({"check": "sibling_distance", "passed": bool(min_ratio >= min_sibling_ratio - 1e-9 or min_ratio != min_ratio),
                       "detail": f"min sibling distance / scale = {min_ratio:.4f} (required {min_sibling_ratio})"})

    ids = [l.node_id for l in leaves]
    n_leaves = len(ids)
    dm = np.zeros((n_leaves, n_leaves))
    lm = np.full((n_leaves, n_leaves), -1, dtype=int)
    for i in range(n_leaves):
        for j in range(n_leaves):
            if i != j:
                dm[i, j] = leaves[i].distribution.distance_to(leaves[j].distribution)
                lm[i, j] = lca_level(ids[i], ids[j])
    rep.leaf_ids, rep.distance_matrix, rep.lca_matrix = ids, dm, lm

    iu = np.triu_indices(n_leaves, k=1)
    pair_d, pair_l = dm[iu], lm[iu]
    per_level: dict[int, np.ndarray] = {}
    for lvl in range(tree.depth):
        vals = pair_d[pair_l == lvl]
        if len(vals):
            per_level[lvl] = vals
            rep.level_stats.append({"lca_level": lvl, "n_pairs": int(len(vals)), "min": float(vals.min()),
                                    "mean": float(vals.mean()), "max": float(vals.max())})
    viol = total = 0
    for a in sorted(per_level):
        for b in sorted(per_level):
            if a < b:  # LCA at level a is shallower -> pairs should be farther apart than at level b
                v = int(np.sum(per_level[a][:, None] <= per_level[b][None, :]))
                t = len(per_level[a]) * len(per_level[b])
                viol, total = viol + v, total + t
                rep.level_pair_violations.append({"shallower_lca_level": a, "deeper_lca_level": b,
                                                  "violations": v, "comparisons": t, "rate": v / t})
    rep.lca_violation_rate = viol / total if total else 0.0
    rep.checks.append({"check": "lca_order", "passed": rep.lca_violation_rate <= max_violation_rate + 1e-12,
                       "detail": f"violation rate = {rep.lca_violation_rate:.4f} (allowed {max_violation_rate})"})

    # Worst-case guarantee: delta_l > 4 * R_{l+1}, R = sum of (inflated) scales below level l.
    ok = True
    for lvl in range(tree.depth - 1):
        delta = min_sibling_ratio * tree.scales[lvl]
        radius = sum(tree.scales[j] * (1 + tolerance) for j in range(lvl + 1, tree.depth))
        margin = delta - 4 * radius
        ok &= margin > 0
        rep.worst_case_margins.append({"level": lvl, "delta": delta, "4R": 4 * radius, "margin": margin})
    rep.worst_case_guarantee = ok
    return rep
