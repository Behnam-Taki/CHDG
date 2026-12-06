"""Hierarchical retrieval experiment.

For every text (query) all other texts are ranked by cosine similarity. Ground truth is the tree itself:
two texts belong to the same class at level l iff the level of their lowest common ancestor is >= l.
Metrics (all per level l = 1..depth, where depth = leaf level):
  - Precision@k and R-precision (k = number of other members of the class), plus chance and lift
  - graded nDCG with relevance = LCA level
  - mean LCA level of the neighbour at each rank, and the LCA-level mix of the top-k neighbours
Uncertainty: bootstrap over leaves (texts of one leaf are not independent) and two permutation tests:
leaf positions shuffled in the tree (hierarchy beyond leaf cohesion) and texts shuffled between leaves.
Variants: raw embeddings, mean-centered embeddings, and a TF-IDF lexical baseline.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import settings
from export import _format
from framework import lca_level

log = logging.getLogger(__name__)

_LEVEL_NAMES = ["leaf", "parent", "grandparent", "great_grandparent"]


def level_name(level: int, depth: int) -> str:
    k = depth - level
    return _LEVEL_NAMES[k] if k < len(_LEVEL_NAMES) else f"ancestor_{k}"


# ---------------------------------------------------------------- similarity matrices
def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cosine_matrix(vectors: np.ndarray, center: bool = False) -> np.ndarray:
    x = np.asarray(vectors, dtype=float)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    x = _normalize(x)
    return x @ x.T


def tfidf_matrix(texts: list[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer  # optional dependency

    x = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2).fit_transform(texts)
    return (x @ x.T).toarray()


# ---------------------------------------------------------------- tree structure
class Structure:
    """Leaf positions and LCA levels derived from node ids such as root.#1.#2.#1.#2."""

    def __init__(self, node_ids: list[str]):
        depths = {len(n.split(".")) - 1 for n in node_ids}
        if len(depths) != 1:
            raise ValueError("All texts must belong to leaves of the same depth.")
        self.depth = depths.pop()
        self.leaves: list[str] = list(dict.fromkeys(node_ids))
        pos = {leaf: i for i, leaf in enumerate(self.leaves)}
        self.leaf_idx = np.array([pos[n] for n in node_ids])
        m = len(self.leaves)
        self.leaf_lca = np.array([[lca_level(a, b) for b in self.leaves] for a in self.leaves])
        self.n = len(node_ids)
        self.levels = np.arange(1, self.depth + 1)

    def relevance(self, perm: np.ndarray | None = None, leaf_of_text: np.ndarray | None = None) -> np.ndarray:
        """n x n matrix of LCA levels between texts.

        perm shuffles the leaf positions in the tree (hierarchy null); leaf_of_text overrides which
        leaf each text belongs to (text-shuffle null).
        """
        idx = self.leaf_idx if leaf_of_text is None else leaf_of_text
        if perm is not None:
            idx = perm[idx]
        return self.leaf_lca[idx[:, None], idx[None, :]]

    def class_stats(self, level: int) -> tuple[int, float]:
        prefixes = {".".join(l.split(".")[: level + 1]) for l in self.leaves}
        return len(prefixes), self.n / len(prefixes)


# ---------------------------------------------------------------- metrics
def rank_neighbors(sim: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Indices of the other texts sorted by decreasing similarity (self excluded).

    Ties are broken randomly: a plain stable sort would order tied texts by index, and indices follow the
    leaf order, which would leak the tree structure into the ranking.
    """
    rng = rng or np.random.default_rng(0)
    s = np.array(sim, dtype=float)
    np.fill_diagonal(s, -np.inf)
    perm = rng.permutation(s.shape[0])
    order = np.argsort(-s[:, perm], axis=1, kind="stable")[:, : s.shape[0] - 1]
    return perm[order]


def query_metrics(rel_sorted: np.ndarray, levels: np.ndarray, ks: tuple[int, ...] = ()) -> dict:
    """Per-query metrics from the LCA levels of the neighbours in ranked order (n x (n-1))."""
    n, m = rel_sorted.shape
    hit = rel_sorted[:, :, None] >= levels[None, None, :]
    cum = np.cumsum(hit, axis=1, dtype=np.int32)
    rsize = cum[:, -1, :]
    idx = np.clip(rsize - 1, 0, None)
    at_r = np.take_along_axis(cum, idx[:, None, :], axis=1)[:, 0, :]
    rprec = np.where(rsize > 0, at_r / np.maximum(rsize, 1), np.nan)
    chance = rsize / m
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.where(chance < 1, (rprec - chance) / (1 - chance), np.nan)
    disc = 1.0 / np.log2(np.arange(2, m + 2))
    dcg = (rel_sorted * disc).sum(axis=1)
    idcg = (np.sort(rel_sorted, axis=1)[:, ::-1] * disc).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndcg = np.where(idcg > 0, dcg / idcg, np.nan)
    out = {"rprec": rprec, "chance": chance, "norm": norm, "ndcg": ndcg}
    for k in ks:
        out[f"p@{k}"] = cum[:, k - 1, :] / k
    return out


def leaf_means(values: np.ndarray, leaf_idx: np.ndarray, n_leaves: int) -> np.ndarray:
    out = np.empty((n_leaves,) + values.shape[1:])
    for l in range(n_leaves):
        out[l] = np.nanmean(values[leaf_idx == l], axis=0)
    return out


def bootstrap_ci(lm: np.ndarray, rng: np.random.Generator, iters: int) -> tuple[np.ndarray, np.ndarray]:
    """Percentile CI of the mean over leaves; lm has shape (n_leaves, ...)."""
    draws = rng.integers(0, lm.shape[0], size=(iters, lm.shape[0]))
    means = np.nanmean(lm[draws], axis=1)
    return np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def permutation_nulls(order: np.ndarray, st: Structure, rng: np.random.Generator, iters: int) -> dict:
    """Two nulls, each with the per-level normalized R-precision and the nDCG.

    hierarchy: leaf positions are shuffled in the tree. Leaf cohesion is kept, so this tests whether the
               levels above the leaves are recovered beyond what leaf cohesion alone gives (undefined at leaf level).
    text:      texts are shuffled between leaves (sizes kept). Tests every level against "no structure".
    """
    out = {kind: {"norm": [], "ndcg": []} for kind in ("hierarchy", "text")}
    for _ in range(iters):
        rels = {
            "hierarchy": st.relevance(perm=rng.permutation(len(st.leaves))),
            "text": st.relevance(leaf_of_text=rng.permutation(st.leaf_idx)),
        }
        for kind, rel in rels.items():
            qm = query_metrics(np.take_along_axis(rel, order, axis=1), st.levels)
            out[kind]["norm"].append(np.nanmean(qm["norm"], axis=0))
            out[kind]["ndcg"].append(np.nanmean(qm["ndcg"]))
    return {k: {m: np.array(v) for m, v in d.items()} for k, d in out.items()}


def p_value(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    return (1 + (null >= observed).sum(axis=0)) / (null.shape[0] + 1)


# ---------------------------------------------------------------- evaluation of all variants
def evaluate_variants(node_ids: list[str], sims: dict[str, np.ndarray], *, ks: tuple[int, ...],
                      bootstrap_iters: int, permutation_iters: int, seed: int) -> dict[str, pd.DataFrame]:
    st = Structure(node_ids)
    n, depth = st.n, st.depth
    ks = tuple(k for k in ks if k <= n - 1)
    rng = np.random.default_rng(seed)
    tie_rng = np.random.default_rng(seed + 1)
    rel_true = st.relevance()
    by_level, ndcg_rows, rank_cols, topk_rows, leaf_rows = [], [], {}, [], []

    for name, sim in sims.items():
        order = rank_neighbors(sim, tie_rng)
        rel_sorted = np.take_along_axis(rel_true, order, axis=1)
        qm = query_metrics(rel_sorted, st.levels, ks)
        lm = {key: leaf_means(val, st.leaf_idx, len(st.leaves)) for key, val in qm.items()}
        nulls = permutation_nulls(order, st, rng, permutation_iters)
        obs_norm = np.nanmean(qm["norm"], axis=0)
        p_hier = p_value(obs_norm, nulls["hierarchy"]["norm"])
        p_hier[-1] = np.nan  # leaf level is invariant to shuffling leaf positions
        p_text = p_value(obs_norm, nulls["text"]["norm"])
        ci = {key: bootstrap_ci(lmv, rng, bootstrap_iters) for key, lmv in lm.items()}

        for j, level in enumerate(st.levels):
            n_classes, size = st.class_stats(int(level))
            chance = float(np.nanmean(qm["chance"][:, j]))
            rprec = float(np.nanmean(qm["rprec"][:, j]))
            row = {"variant": name, "level": int(level), "class_type": level_name(int(level), depth),
                   "n_classes": n_classes, "class_size": size, "chance": chance,
                   "r_precision": rprec, "r_precision_ci_low": ci["rprec"][0][j], "r_precision_ci_high": ci["rprec"][1][j],
                   "lift": rprec / chance if chance > 0 else np.nan,
                   "normalized": float(obs_norm[j]), "normalized_ci_low": ci["norm"][0][j],
                   "normalized_ci_high": ci["norm"][1][j], "p_hierarchy_permutation": float(p_hier[j]),
                   "p_text_permutation": float(p_text[j]),
                   "null_mean_text_permutation": float(nulls["text"]["norm"][:, j].mean())}
            for k in ks:
                row[f"p@{k}"] = float(np.nanmean(qm[f"p@{k}"][:, j]))
                row[f"p@{k}_ci_low"], row[f"p@{k}_ci_high"] = ci[f"p@{k}"][0][j], ci[f"p@{k}"][1][j]
            by_level.append(row)
            for l_i, leaf in enumerate(st.leaves):
                leaf_rows.append({"variant": name, "leaf": leaf, "level": int(level),
                                  "class_type": level_name(int(level), depth), "r_precision": lm["rprec"][l_i, j],
                                  "normalized": lm["norm"][l_i, j]})

        obs_ndcg = float(np.nanmean(qm["ndcg"]))
        lo, hi = ci["ndcg"]
        nh, nt = nulls["hierarchy"]["ndcg"], nulls["text"]["ndcg"]
        ndcg_rows.append({"variant": name, "ndcg": obs_ndcg, "ci_low": float(lo), "ci_high": float(hi),
                          "null_mean_hierarchy_permutation": float(nh.mean()),
                          "p_hierarchy_permutation": float((1 + (nh >= obs_ndcg).sum()) / (len(nh) + 1)),
                          "null_mean_text_permutation": float(nt.mean()),
                          "p_text_permutation": float((1 + (nt >= obs_ndcg).sum()) / (len(nt) + 1))})
        rank_cols[name] = rel_sorted.mean(axis=0)
        for k in ks:
            for c in range(depth + 1):
                topk_rows.append({"variant": name, "k": k, "lca_level": c,
                                  "share_in_top_k": float((rel_sorted[:, :k] == c).mean()),
                                  "share_among_all_others": float((rel_sorted == c).mean())})

    ranks = pd.DataFrame({"rank": np.arange(1, n)})
    for name, col in rank_cols.items():
        ranks[f"mean_lca_level_{name}"] = col
    ranks["random_expectation"] = float(rel_true[~np.eye(n, dtype=bool)].mean())
    return {"by_level": pd.DataFrame(by_level), "ndcg": pd.DataFrame(ndcg_rows), "lca_by_rank": ranks,
            "topk_lca_mix": pd.DataFrame(topk_rows), "per_leaf": pd.DataFrame(leaf_rows)}


# ---------------------------------------------------------------- pipeline entry point
def run() -> dict[str, pd.DataFrame]:
    import embedding_stage as es

    tree, tree_id, recs = es.load_items()
    qdrant = es._qdrant()
    if not qdrant.collection_exists(settings.QDRANT_COLLECTION):
        raise SystemExit("Qdrant collection not found. Run `embed` first.")
    ids = [es.point_id(tree_id, r["key"], r["text"]) for r in recs]
    try:
        vectors = es.fetch_vectors(qdrant, ids)
    except RuntimeError as exc:
        raise SystemExit(f"{exc} Run `embed` to store the missing embeddings.") from exc

    expected = len(tree.leaves()) * settings.TEXTS_PER_LEAF
    if len(recs) < expected:
        log.warning("Only %d of %d expected texts are available; chance levels use the actual class sizes.",
                    len(recs), expected)
    node_ids = [r["node_id"] for r in recs]
    sims = {"embedding_raw": cosine_matrix(vectors), "embedding_centered": cosine_matrix(vectors, center=True)}
    if settings.RETRIEVAL_TFIDF_BASELINE:
        try:
            sims["tfidf_baseline"] = tfidf_matrix([r["text"] for r in recs])
        except ImportError:
            log.warning("scikit-learn is not installed; skipping the TF-IDF baseline.")

    result = evaluate_variants(node_ids, sims, ks=tuple(settings.RETRIEVAL_KS),
                               bootstrap_iters=settings.RETRIEVAL_BOOTSTRAP_ITERATIONS,
                               permutation_iters=settings.RETRIEVAL_PERMUTATION_ITERATIONS,
                               seed=settings.RANDOM_SEED)
    meta = pd.DataFrame([
        {"key": "tree_id", "value": tree_id}, {"key": "n_texts", "value": len(recs)},
        {"key": "embedding_model", "value": settings.EMBEDDING_MODEL},
        {"key": "ks", "value": str(settings.RETRIEVAL_KS)},
        {"key": "bootstrap_iterations", "value": settings.RETRIEVAL_BOOTSTRAP_ITERATIONS},
        {"key": "permutation_iterations", "value": settings.RETRIEVAL_PERMUTATION_ITERATIONS},
        {"key": "class_definition", "value": "same class at level l <=> LCA level of the two texts >= l"},
        {"key": "normalized", "value": "(R-precision - chance) / (1 - chance); 0 = chance, 1 = perfect"},
        {"key": "ci", "value": "95% percentile bootstrap over leaves (queries of one leaf are not independent)"},
        {"key": "p_hierarchy_permutation", "value": "one-sided; null = leaf positions shuffled in the tree (leaf cohesion kept); NaN at leaf level"},
        {"key": "p_text_permutation", "value": "one-sided; null = texts shuffled between leaves (no structure at all)"},
        {"key": "p@k note", "value": "p@k cannot reach 1 at levels whose class has fewer than k other members"},
    ])
    settings.RETRIEVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(settings.RETRIEVAL_FILE, engine="openpyxl") as writer:
        for sheet, df in {**result, "meta": meta}.items():
            df.to_excel(writer, sheet_name=sheet, index=False)
        _format(writer, {})
    view = result["by_level"][["variant", "class_type", "chance", "r_precision", "normalized",
                               "p_hierarchy_permutation", "p_text_permutation"]].round(3)
    log.info("Hierarchical retrieval results:\n%s", view.to_string(index=False))
    log.info("nDCG:\n%s", result["ndcg"].round(3).to_string(index=False))
    log.info("Written to %s", settings.RETRIEVAL_FILE)
    return result
