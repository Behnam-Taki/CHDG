"""S4: hierarchical text classification on the generated dataset (flat vs top-down), with error-distance analysis.

Usage: python s4_hier_classification.py [OUT_DIR] [--repeats 3] [--C 10] [--jobs -1]
Needs OUT_DIR/texts.jsonl and OUT_DIR/embeddings.npz (from dump_embeddings.py).
"""
import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="/app/output")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--C", type=float, default=10.0)
ap.add_argument("--jobs", type=int, default=-1)
args = ap.parse_args()
OUT = Path(args.out)

# ---------------------------------------------------------------- data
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
texts = [recs[k]["text"] for k in keys]
y = np.array([recs[k]["node_id"] for k in keys])
leaves = sorted(set(y))
N = len(keys)
print(f"tree {tree_id}: {N} texts, {len(leaves)} leaves, C={args.C}, repeats={args.repeats}")

# tree structure from node ids ("root.#1.#2.#1.#1")
DEPTH = 4
def prefix(node, d):
    return ".".join(node.split(".")[: d + 1])
def depth_of(node):
    return node.count(".")
internal = sorted({prefix(l, d) for l in leaves for d in range(DEPTH)}, key=lambda n: (depth_of(n), n))
LEAF_ID = {l: i for i, l in enumerate(leaves)}

# ---------------------------------------------------------------- features and models
def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def make_features(kind, tr, te):
    if kind == "embedding_centered":
        a, b = unit(V[tr]), unit(V[te])
        mu = a.mean(axis=0)
        return unit(a - mu), unit(b - mu)
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2)
    return vec.fit_transform([texts[i] for i in tr]), vec.transform([texts[i] for i in te])

def new_lr():
    return LogisticRegression(C=args.C, max_iter=1000)

def run_split(kind, rep, tr, te):
    xtr, xte = make_features(kind, tr, te)
    ytr = y[tr]
    flat = new_lr().fit(xtr, ytr)
    flat_pred = flat.predict(xte)
    # top-down local classifiers: one per internal node, trained on the training texts below that node
    models = {}
    for node in internal:
        d = depth_of(node)
        below = np.array([l == node or l.startswith(node + ".") for l in ytr])
        target = np.array([prefix(l, d + 1) for l in ytr[below]])
        models[node] = new_lr().fit(xtr[np.where(below)[0]], target)
    current = np.array(["root"] * len(te), dtype=object)
    for d in range(DEPTH):
        for node in sorted(set(current)):
            sel = np.where(current == node)[0]
            current[sel] = models[node].predict(xte[sel])
    rows = []
    for j, i in enumerate(te):
        rows.append((kind, "flat", rep, i, y[i], flat_pred[j]))
        rows.append((kind, "top-down", rep, i, y[i], current[j]))
    return rows

jobs = []
for rep in range(args.repeats):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
    for tr, te in skf.split(np.zeros(N), y):
        for kind in ("embedding_centered", "tfidf"):
            jobs.append((kind, rep, tr, te))
print(f"{len(jobs)} training jobs ...")
res = Parallel(n_jobs=args.jobs)(delayed(run_split)(*j) for j in jobs)
pred = pd.DataFrame([r for rows in res for r in rows], columns=["features", "method", "rep", "i", "true", "pred"])

# ---------------------------------------------------------------- metrics
def shared_depth(a, b):
    s = 0
    for d in range(1, DEPTH + 1):
        if prefix(a, d) == prefix(b, d):
            s = d
        else:
            break
    return s

pred["shared"] = [shared_depth(a, b) for a, b in zip(pred["true"], pred["pred"])]
for d in range(1, DEPTH + 1):
    pred[f"acc_d{d}"] = pred["shared"] >= d
pred["h"] = DEPTH - pred["shared"]          # paper orientation: 1 = siblings ... 4 = split at the root
pred["hF1"] = pred["shared"] / DEPTH         # leaf predictions: hP = hR = shared prefix / path length
CHANCE_ERR = np.array([1, 2, 4, 8]) / 15.0
rng = np.random.default_rng(0)

rows = []
for (kind, method), g in pred.groupby(["features", "method"]):
    per_rep = g.groupby("rep")[["acc_d1", "acc_d2", "acc_d3", "acc_d4", "hF1"]].mean()
    rows.append({"features": kind, "method": method,
                 **{f"depth{d}_acc": per_rep[f"acc_d{d}"].mean() for d in range(1, DEPTH + 1)},
                 "leaf_acc_sd_over_repeats": per_rep["acc_d4"].std(), "hF1": per_rep["hF1"].mean()})
summary = pd.DataFrame(rows)
print("\n[1] Accuracy at each depth (depth 4 = leaf; chance 0.50 / 0.25 / 0.125 / 0.0625) and hierarchical F1:")
print(summary.round(3).to_string(index=False))
summary.to_csv(OUT / "s4_summary.csv", index=False)

try:
    from scipy.stats import binomtest, chisquare
except ImportError:
    binomtest = chisquare = None

rows = []
for (kind, method), g in pred.groupby(["features", "method"]):
    wrong = g[g["h"] > 0]
    share = np.array([(wrong["h"] == h).mean() for h in range(1, DEPTH + 1)])
    r0 = g[g["rep"] == 0]
    w0 = r0[r0["h"] > 0]
    counts = np.array([(w0["h"] == h).sum() for h in range(1, DEPTH + 1)])
    boot = []
    for _ in range(2000):
        s = w0.iloc[rng.integers(0, len(w0), len(w0))]
        boot.append((s["h"] == 1).mean())
    row = {"features": kind, "method": method, "n_errors_all_repeats": len(wrong),
           **{f"share_h{h}": share[h - 1] for h in range(1, DEPTH + 1)},
           "mean_h": wrong["h"].mean(), "sibling_share_ci_low": np.percentile(boot, 2.5),
           "sibling_share_ci_high": np.percentile(boot, 97.5)}
    if binomtest is not None and len(w0) > 0:
        row["p_sibling_binom"] = binomtest(int(counts[0]), int(counts.sum()), 1 / 15, alternative="greater").pvalue
        row["p_distribution_chi2"] = chisquare(counts, f_exp=CHANCE_ERR * counts.sum()).pvalue
    rows.append(row)
err = pd.DataFrame(rows)
print("\n[2] Where do errors go? Share of wrong predictions by LCA level h (1 = sibling leaf, 4 = other half of the tree).")
print(f"    Chance if a wrong leaf were picked uniformly: h1={CHANCE_ERR[0]:.3f}, h2={CHANCE_ERR[1]:.3f}, "
      f"h3={CHANCE_ERR[2]:.3f}, h4={CHANCE_ERR[3]:.3f}; mean h = {float((CHANCE_ERR * np.arange(1, 5)).sum()):.2f}")
print(err.round(4).to_string(index=False))
print("    p-values use repeat 0 only (each text predicted once); they ignore dependence among errors.")
err.to_csv(OUT / "s4_error_distance.csv", index=False)

print("\n[3] Top-down minus flat (leaf accuracy, difference over repeats):")
for kind in ("embedding_centered", "tfidf"):
    a = pred[(pred["features"] == kind) & (pred["method"] == "top-down")].groupby("rep")["acc_d4"].mean()
    b = pred[(pred["features"] == kind) & (pred["method"] == "flat")].groupby("rep")["acc_d4"].mean()
    d = a - b
    print(f"    {kind}: {d.mean():+.4f} (sd {d.std():.4f}, repeats {len(d)})")

# confusion matrices (row-normalized) for the embedding classifiers
for method in ("flat", "top-down"):
    g = pred[(pred["features"] == "embedding_centered") & (pred["method"] == method)]
    cm = pd.crosstab(g["true"], g["pred"]).reindex(index=leaves, columns=leaves, fill_value=0)
    (cm.div(cm.sum(axis=1), axis=0)).to_csv(OUT / f"s4_confusion_embedding_{method}.csv")
print("\nWritten: s4_summary.csv, s4_error_distance.csv, s4_confusion_embedding_*.csv in", OUT)
