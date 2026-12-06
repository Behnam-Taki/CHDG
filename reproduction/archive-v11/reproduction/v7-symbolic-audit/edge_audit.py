"""Audit the frozen Experiment 1 parent and child parameters, without rederiving them."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import rel_entr

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent
SCREEN = INPUTS / "outputs" / "rev14_screen"
sys.path.insert(0, str(SCREEN))
from decode import load_state


def edges(parent, depth=0):
    for child in parent.derivations:
        yield parent, child, depth
        yield from edges(child, depth + 1)


def poisson(parent, child):
    a, b = parent.lam, child.lam
    return b - a + a * (math.log(a) - math.log(b))


def normal(parent, child):
    p, q = parent.variance, child.variance
    mean_difference = parent.mean - child.mean
    return 0.5 * (math.log(q / p) + (p + mean_difference ** 2) / q - 1)


def categorical(parent, child):
    p, q = parent.probabilities, child.probabilities
    assert p.size == q.size
    for values in (p, q):
        assert np.all(values > 0) and np.isclose(values.sum(), 1, rtol=0, atol=2e-12)
    return float(rel_entr(p, q).sum())


def components(parent, child):
    p, q = parent.text_distribution, child.text_distribution
    s, t = p.text_distribution, q.text_distribution
    yield "poisson", "paragraph_count", poisson(parent.length_dist, child.length_dist)
    yield "poisson", "sentence_count", poisson(p.length_dist, q.length_dist)
    mixture1 = s.length_dist.gaussian_dist_distribution
    mixture2 = t.length_dist.gaussian_dist_distribution
    # The constructor copies the initial component order and pos/bank state order.
    for i, (first, second) in enumerate(zip(mixture1.states, mixture2.states, strict=True)):
        yield "gaussian", f"sentence_length_{i}", normal(first, second)
    yield "categorical", "mixture_weights", categorical(mixture1, mixture2)
    assert s.wordpos_dist_distribution.states == t.wordpos_dist_distribution.states
    yield "categorical", "bank_weights", categorical(s.wordpos_dist_distribution, t.wordpos_dist_distribution)
    z, w = s.pos_markov_dist, t.pos_markov_dist
    assert z.states == w.states and z.final_state_index == w.final_state_index
    assert z.initial_distribution.states == w.initial_distribution.states
    yield "categorical", "pos_initial", categorical(z.initial_distribution, w.initial_distribution)
    for i, (first, second) in enumerate(zip(z.transition_distributions, w.transition_distributions, strict=True)):
        assert first.states == second.states
        key = "pos_row_final" if i == z.final_state_index else f"pos_row_{i}"
        yield "categorical", key, categorical(first, second)


def main():
    settings = json.loads((SCREEN / "protocol.json").read_text())
    multipliers = {"gaussian": 0.5, "poisson": 1, "categorical": 0.3}
    rows = []
    for mid in settings["models"]:
        manifest = json.loads((SCREEN / "results" / str(mid) / "state.json").read_text())
        raw = (INPUTS / "upload" / f"model_#{mid}").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest["sha256"]
        model, cache = load_state(raw)
        assert all(cache[key] == manifest[key] for key in cache)
        paths = manifest["evaluated_leaves"]
        edge_count = 0
        for p, q, depth in edges(model.root_document_distribution):
            edge_count += 1
            evaluated = any(path == q.name or path.startswith(q.name + ".") for path in paths)
            scale = manifest["initial_scale"] / manifest["decay"] ** depth
            for family, component, observed in components(p, q):
                assert observed >= -1e-13 and np.isfinite(observed), (mid, p.name, q.name, family, component, observed)
                target = scale * multipliers[family]
                error = abs(observed - target)
                rows.append((mid, p.name, q.name, depth, evaluated, family, component, scale,
                             target, observed, error, error / target))
        assert edge_count == sum(manifest["arity"] ** k for k in range(1, manifest["depth"] + 1))

    data = pd.DataFrame(rows, columns=["model_id", "parent", "child", "parent_depth", "in_evaluated_subtree",
                                       "family", "component", "edge_scale", "target_nats", "realised_kl_nats",
                                       "absolute_error_nats", "relative_error"])
    data.to_csv(HERE / "all_edge_components.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    summaries = []
    for scope, table in (("all_edges", data), ("evaluated_subtrees", data[data.in_evaluated_subtree])):
        for family, group in table.groupby("family", sort=True):
            group = group.copy()
            outliers = group[group.relative_error > .1]
            summaries.append(dict(scope=scope, family=family, edges=group[["model_id","child"]].drop_duplicates().shape[0],
                                  components=len(group), maximum_absolute_error_nats=group.absolute_error_nats.max(),
                                  median_absolute_error_nats=group.absolute_error_nats.median(),
                                  above_1e_4_nats=int((group.absolute_error_nats > 1e-4).sum()),
                                  above_1_percent=int((group.relative_error > .01).sum()),
                                  above_10_percent=len(outliers),
                                  edges_above_10_percent=outliers[["model_id","child"]].drop_duplicates().shape[0],
                                  trees_above_10_percent=outliers.model_id.nunique()))
    pd.DataFrame(summaries).to_csv(HERE / "kl_summary.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
