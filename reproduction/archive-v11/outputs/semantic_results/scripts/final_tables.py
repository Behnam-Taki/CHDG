"""Final tables per geometry variant: LCA order (text and leaf-pair level), separability, and Mantel correlation."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/output")
PAIRS = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "pairwise_distances.xlsx"
N_PERM = 10000
rng = np.random.default_rng(0)

# ---- data: current texts, matching vectors, leaf theta distances
recs = {}
for line in (OUT / "texts.jsonl").open(encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    recs[r["key"]] = r
tree_id = Counter(r["tree_id"] for r in recs.values()).most_common(1)[0][0]
recs = {k: r for k, r in recs.items() if r["tree_id"] == tree_id}

data = np.load(OUT / "embeddings.npz", allow_pickle=False)
idx = {}
for i, (k, t) in enumerate(zip(data["keys"], data["texts"])):
    r = recs.get(str(k))
    if r is not None and str(t).strip() == r["text"].strip():
        idx[str(k)] = i
keys = sorted(idx)
V = data["vecs"][[idx[k] for k in keys]].astype(np.float64)
nodes = np.array([recs[k]["node_id"] for k in keys])
texts = [recs[k]["text"] for k in keys]
leaves = sorted(set(nodes))
L, N = len(leaves), len(keys)
pos = {n: i for i, n in enumerate(leaves)}
leaf_of = np.array([pos[n] for n in nodes])
onehot = np.zeros((N, L))
onehot[np.arange(N), leaf_of] = 1.0
counts = onehot.sum(axis=0)
print(N, "texts,", L, "leaves")

pairs = pd.read_excel(PAIRS, sheet_name="pairs", usecols=["node_a", "node_b", "theta_distance"])
pairs = pairs[pairs["node_a"] != pairs["node_b"]]
theta = np.zeros((L, L))
for (a, b), v in pairs.groupby(["node_a", "node_b"])["theta_distance"].mean().items():
    theta[pos[a], pos[b]] = theta[pos[b], pos[a]] = v


def lca_level(a, b):
    pa, pb = a.split("."), b.split(".")
    k = 0
    while k < min(len(pa), len(pb)) and pa[k] == pb[k]:
        k += 1
    return k - 1


lca_leaf = np.array([[lca_level(a, b) for b in leaves] for a in leaves])   # diagonal = 4
iu_leaf = np.triu_indices(L, 1)
iu_text = np.triu_indices(N, 1)
lca_text = lca_leaf[leaf_of][:, leaf_of][iu_text]
within_half = np.array([leaves[i].split(".")[1] == leaves[j].split(".")[1] for i, j in zip(*iu_leaf)])


def rank_matrix(d):
    out = np.zeros_like(d)
    out[iu_leaf] = pd.Series(d[iu_leaf]).rank().to_numpy()
    return out + out.T


rank_theta = rank_matrix(theta)


def mantel(leaf_dist, mask=None):
    sel = np.ones(len(iu_leaf[0]), bool) if mask is None else mask
    r_emb = rank_matrix(leaf_dist)
    x = rank_theta[iu_leaf][sel]
    obs = np.corrcoef(x, r_emb[iu_leaf][sel])[0, 1]
    ge = sum(np.corrcoef(x, r_emb[np.ix_(p, p)][iu_leaf][sel])[0, 1] >= obs
             for p in (rng.permutation(L) for _ in range(N_PERM)))
    return obs, (ge + 1) / (N_PERM + 1)


def auc(pos_vals, neg_vals):
    """P(random positive > random negative), ties count half."""
    ranks = pd.Series(np.r_[pos_vals, neg_vals]).rank().to_numpy()
    n1, n0 = len(pos_vals), len(neg_vals)
    return (ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ---- geometry variants (distance matrices between texts)
vn = unit(V)
xc = vn - vn.mean(axis=0)
variants = {"raw": 1.0 - vn @ vn.T, "centered": 1.0 - unit(xc) @ unit(xc).T}
z = xc / (xc.std(axis=0) + 1e-12)
variants["zscore_per_dim"] = 1.0 - unit(z) @ unit(z).T
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    x = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2).fit_transform(texts)
    variants["tfidf"] = 1.0 - (x @ x.T).toarray()
    xd = x.toarray()
    xd = xd - xd.mean(axis=0)
    variants["tfidf_centered"] = 1.0 - unit(xd) @ unit(xd).T
except ImportError:
    print("scikit-learn not installed; skipping the TF-IDF variants")

rows_means, rows_viol, rows_auc, rows_mantel = [], [], [], []
for name, D in variants.items():
    d_text = D[iu_text]
    # leaf-pair means (different leaves) and within-leaf means (excluding the diagonal)
    S = onehot.T @ D @ onehot
    leaf_mean = S / np.outer(counts, counts)
    within = np.diag(S) / (counts * (counts - 1))
    by_level = {lev: leaf_mean[iu_leaf][lca_leaf[iu_leaf] == lev] for lev in range(4)}
    by_level[4] = within

    rows_means.append({"variant": name, **{f"lca{l}": d_text[lca_text == l].mean() for l in range(5)}})

    viol = {}
    for a in range(4):
        va, vb = by_level[a], by_level[a + 1]
        viol[f"{a}/{a + 1}"] = (va[:, None] <= vb[None, :]).mean()
    far = [(by_level[a][:, None] <= by_level[b][None, :]).mean() for a in range(4) for b in range(a + 2, 5)]
    rows_viol.append({"variant": name, **viol, "non_adjacent_mean": float(np.mean(far))})

    a_adj = {f"{a}/{a + 1}": auc(d_text[lca_text == a], d_text[lca_text == a + 1]) for a in range(4)}
    a_same = {f"{a}_vs_same": auc(d_text[lca_text == a], d_text[lca_text == 4]) for a in range(4)}
    rows_auc.append({"variant": name, **a_adj, **a_same})

    r_all, p_all = mantel(leaf_mean)
    r_in, p_in = mantel(leaf_mean, mask=within_half)
    rows_mantel.append({"variant": name, "rho_all": r_all, "p_all": p_all,
                        "rho_within_half": r_in, "p_within_half": p_in})

tables = {
    "level_means": pd.DataFrame(rows_means),
    "leaf_pair_violations": pd.DataFrame(rows_viol),
    "auc": pd.DataFrame(rows_auc),
    "mantel": pd.DataFrame(rows_mantel),
}
titles = {
    "level_means": "[1] Mean distance by LCA level (text pairs; lca4 = same leaf)",
    "leaf_pair_violations": "[2] Share of leaf-pair comparisons where the shallower LCA is NOT farther (adjacent levels; 0 = perfect)",
    "auc": "[3] AUC: adjacent levels, and each level vs the same-leaf pairs (0.5 = indistinguishable)",
    "mantel": "[4] Spearman correlation with theta distance over leaf pairs (Mantel p)",
}
for key, t in tables.items():
    print("\n" + titles[key])
    print(t.round(4).to_string(index=False))
    t.to_csv(OUT / f"final_{key}.csv", index=False)
