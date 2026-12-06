"""Diagnose embedding anisotropy ("narrow cone") and test whether it limits fine-level retrieval."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/output")

# Current texts: last record per key, most common tree_id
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

# Keep only exported vectors whose text equals the current text (drops stale Qdrant points)
data = np.load(OUT / "embeddings.npz", allow_pickle=False)
idx = {}
for i, (k, t) in enumerate(zip(data["keys"], data["texts"])):
    r = recs.get(str(k))
    if r is not None and str(t).strip() == r["text"].strip():
        idx[str(k)] = i
keys = sorted(idx)
V = data["vecs"][[idx[k] for k in keys]].astype(np.float64)
nodes = np.array([recs[k]["node_id"] for k in keys])
print(len(keys), "current texts matched;", len(recs), "expected;", V.shape[1], "dimensions")


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def retrieval(x, depths=(1, 2, 3, 4)):
    """Normalized R-precision (0 = chance, 1 = perfect), same definition as the evaluation stage."""
    xn = unit(x)
    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)
    n = len(x)
    res = {}
    for d in depths:
        cls = np.array([".".join(s.split(".")[: d + 1]) for s in nodes])
        _, inv, counts = np.unique(cls, return_inverse=True, return_counts=True)
        k = counts[inv] - 1
        r = np.array([(cls[order[i, : k[i]]] == cls[i]).mean() for i in range(n)])
        chance = (k / (n - 1)).mean()
        res[d] = (r.mean() - chance) / (1 - chance)
    return res


# 1. Anisotropy statistics
vn = unit(V)
n = len(vn)
mean_vec = vn.mean(axis=0)
mean_pair_sim = (np.linalg.norm(vn.sum(axis=0)) ** 2 - n) / (n * (n - 1))
xc = vn - mean_vec
_, s, vt = np.linalg.svd(xc, full_matrices=False)
ev = s ** 2 / (s ** 2).sum()
participation = (s ** 2).sum() ** 2 / (s ** 4).sum()
print("\n[1] Anisotropy statistics")
print(f"mean cosine similarity between all text pairs: {mean_pair_sim:.3f}")
print(f"norm of the mean unit vector (0 = isotropic, 1 = all identical): {np.linalg.norm(mean_vec):.3f}")
print(f"variance share (after centering): PC1 {ev[0]:.3f} | top 5 {ev[:5].sum():.3f} | "
      f"top 10 {ev[:10].sum():.3f} | top 50 {ev[:50].sum():.3f}")
print(f"effective dimensionality (participation ratio): {participation:.1f} of {min(V.shape)}")

# 2. Retrieval after removing common directions
variants = {"raw": vn, "centered": xc}
for k in (1, 3, 10, 30):
    p = vt[:k]
    variants[f"centered_minus_top{k}_PCs"] = xc - (xc @ p.T) @ p
variants["zscore_per_dim"] = xc / (xc.std(axis=0) + 1e-12)

rows = []
for name, x in variants.items():
    res = retrieval(x)
    rows.append({"variant": name, **{f"level{d}": v for d, v in res.items()}})
table = pd.DataFrame(rows)
print("\n[2] Normalized R-precision by level (1 = half of the tree ... 4 = leaf):")
print(table.round(3).to_string(index=False))
table.to_csv(OUT / "anisotropy_check.csv", index=False)
print("\nWritten to", OUT / "anisotropy_check.csv")