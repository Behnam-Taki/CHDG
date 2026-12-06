"""Compare text observers on complete leaf distance matrices of three archived trees."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

TREE_FOLDERS = {"default42": ".", "default43": "default-43", "cfgA": "config-A"}
FEATURES = ("n_words", "avg_sentence_len", "sentence_len_cv", "n_paragraphs",
            "mean_word_len", "punct_density", "question_share", "formatting_share")
LOG_FEATURES = ("n_words", "avg_sentence_len", "n_paragraphs")
OBSERVERS = ("embedding", "length_structure")
N_LEAVES = 16


def unit_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    assert np.all(norms > 0)
    return values / norms


def document_geometry(values, leaf_indices, selected_leaves, structural=False):
    mask = np.isin(leaf_indices, selected_leaves)
    vec = values[mask]
    labels = leaf_indices[mask]
    if structural:
        scale = vec.std(axis=0)
        assert np.all(scale > 0)
        vec = (vec - vec.mean(axis=0)) / scale
    unit = unit_rows(vec)
    centred = unit_rows(unit - unit.mean(axis=0))
    means = np.stack([centred[labels == leaf].mean(axis=0) for leaf in selected_leaves])
    return 1 - means @ means.T


def rank_residual(values, levels):
    ranks = rankdata(values)
    for level in np.unique(levels):
        mask = levels == level
        ranks[mask] -= ranks[mask].mean()
    norm = np.linalg.norm(ranks)
    if norm == 0:
        return np.full(values.shape, np.nan)
    return ranks / norm


def upper(matrix, selected):
    sub = matrix[np.ix_(selected, selected)]
    return sub[np.triu_indices(len(selected), 1)]


def compute_estimates(parameters, observer_values, doc_leaf, chosen):
    levels = upper(LEVELS, chosen)
    x = {k: rank_residual(upper(m, chosen).round(10), levels) for k, m in parameters.items()}
    y = {}
    raw_dist = {}
    for name, data in observer_values.items():
        matrix = document_geometry(data, doc_leaf, chosen, structural=(name == "length_structure"))
        raw_dist[name] = matrix[np.triu_indices(len(chosen), 1)]
        y[name] = rank_residual(raw_dist[name], levels)
    est = {(name,k): float(r.dot(x[k])) for name,r in y.items() for k in x}
    for name in y:
        est[name, "difference"] = est[name,"topic"] - est[name,"full"]
    return est, x, y, raw_dist


ID = np.arange(N_LEAVES)
LEVELS = np.ceil(np.log2(1 + (ID[:, None] ^ ID[None, :]))).astype(int)
I, J = np.triu_indices(N_LEAVES, 1)


def exact_test(corpus, x, y, perms, null):
    index = np.empty((N_LEAVES,N_LEAVES), dtype=int)
    index[I,J] = index[J,I] = np.arange(len(I))
    remapped = index[perms[:,I],perms[:,J]]
    assert np.all(LEVELS[perms[:,I],perms[:,J]] == LEVELS[I,J])
    contrast = x["topic"] - x["full"]
    results = []
    for obs, profile in y.items():
        permuted = profile[remapped]
        for label, predictor in [("full", x["full"]), ("topic", x["topic"]),
                                 ("difference", contrast)]:
            values = permuted @ predictor
            observed = profile @ predictor
            null_mean = values.mean()
            # A restricted group need not have mean zero. Centre symmetrically about
            # its full orbit mean, invariant to the observed orientation.
            p = np.mean(np.abs(values-null_mean) >= abs(observed-null_mean)-1e-12)
            results.append(dict(corpus=corpus,observer=obs,predictor=label,null=null,
                                permutations=len(perms),estimate=observed,orbit_mean=null_mean,p_exact=p))
    return results


def load_tree(folder, space, feature_fn):
    tree = json.loads((folder/"tree.json").read_text())
    leaves = sorted(n["node_id"] for n in tree["nodes"] if n["is_leaf"])
    nodes = {n["node_id"]: space.from_json(n["theta"]) for n in tree["nodes"] if n["is_leaf"]}
    assert len(leaves)==N_LEAVES and [tuple(int(a[1:])-1 for a in leaf.split(".")[1:]) for leaf in leaves] == [tuple(map(int,f"{i:04b}")) for i in ID]
    docs = [json.loads(s) for s in (folder/"texts.jsonl").read_text().splitlines()]
    by_key = {d["key"]:d for d in docs}
    with np.load(folder/"embeddings.npz",allow_pickle=False) as z:
        keys = list(z["keys"])
        assert len(keys)==len(set(keys))==len(docs)==len(by_key)==800 and set(keys)==set(by_key)
        assert set(z["tree_ids"])=={tree["tree_id"]}
        docs = [by_key[k] for k in keys]
        assert all(doc["text"]==text and doc["tree_id"]==tree["tree_id"] for doc,text in zip(docs,z["texts"],strict=True))
        vectors = z["vecs"].astype(float)
    assert vectors.shape==(800,3072) and np.isfinite(vectors).all()
    leaf_index = {v:i for i,v in enumerate(leaves)}
    doc_leaf = np.array([leaf_index[d["node_id"]] for d in docs])
    assert np.all(np.bincount(doc_leaf, minlength=16)==50)
    late_counts = np.bincount(doc_leaf, weights=[d["generated_at"][:10]=="2026-11-15" for d in docs], minlength=16)
    frame = pd.DataFrame([feature_fn(d["text"]) for d in docs], columns=FEATURES)
    frame[list(LOG_FEATURES)] = np.log1p(frame.loc[:,list(LOG_FEATURES)])
    obs = dict(embedding=vectors, length_structure=frame.to_numpy(float))
    group_specs = {group:[s for s in space.specs if s.group == group] for group in dict.fromkeys(s.group for s in space.specs)}
    assert len(group_specs)==6 and sum(map(len,group_specs.values()))==60 and len(group_specs["topic"])==8
    param = {group:np.zeros((16,16)) for group in ["full",*group_specs]}
    for i,j in zip(I,J,strict=True):
        a,b = nodes[leaves[i]],nodes[leaves[j]]
        param["full"][i,j] = param["full"][j,i] = space.distance(a,b)
        for name,specs in group_specs.items():
            ds = [(s.weight, 0.0 if np.array_equal(a[s.name],b[s.name]) else s.distance(a[s.name],b[s.name])) for s in specs]
            v = np.sqrt(sum(w*d*d for w,d in ds) / sum(w for w,d in ds))
            param[name][i,j] = param[name][j,i] = v
    return leaves, tree["tree_id"], doc_leaf, late_counts, obs, param


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    data = args.manuscript/"chdg-text"
    v7 = args.manuscript/"reproduction/v7-semantic-analysis"
    sys.path[:0] = [str(data),str(v7)]
    from parameters import ParameterSpace, SpaceConfig
    from proxy_features import features
    from semantic_sensitivity import automorphisms, holm

    space = ParameterSpace.from_file(data/"parameters.json",SpaceConfig())
    group = automorphisms(16)
    assert group.shape==(32768,16) and len(np.unique(group,axis=0))==32768
    old = pd.read_csv(v7/"projected_leaf_pairs.csv")
    old_corr = pd.read_csv(v7/"distance_summary.csv")
    values, tests, pair_ledgers, deletions = [], [], [], []
    for corpus, subdir in TREE_FOLDERS.items():
        leaves, tid, doc_leaf, late_counts, obs, param = load_tree(data/subdir,space,features)
        estimates, x, y, raw = compute_estimates(param,obs,doc_leaf,ID)
        legacy = old[old.corpus==corpus].sort_values(["leaf_a","leaf_b"])
        assert legacy.tree_id.unique().tolist()==[tid] and len(legacy)==120
        assert legacy.leaf_a.tolist()==[leaves[i] for i in I] and legacy.leaf_b.tolist()==[leaves[i] for i in J]
        for name in ["topic","full"]:
            assert np.allclose(legacy[name+"_distance"],param[name][I,J],rtol=0,atol=1e-10)
            r = old_corr[(old_corr.corpus==corpus)&(old_corr.predictor==name+"_distance")]
            assert len(r)==1 and np.isclose(r.within_level.iloc[0],estimates["embedding",name],atol=1e-10)
        assert np.allclose(raw["embedding"],legacy.text_distance,atol=1e-8,rtol=0)
        ledger = pd.DataFrame(dict(corpus=corpus,tree_id=tid,leaf_a=[leaves[i] for i in I],
                                leaf_b=[leaves[i] for i in J],level=LEVELS[I,J],**raw))
        for name,mat in param.items():
            ledger[name]=mat[I,J]
        pair_ledgers.append(ledger)
        for (observer,pred),value in estimates.items():
            values.append(dict(corpus=corpus,observer=observer,predictor=pred,within_level_rho=value))
        tests += exact_test(corpus,x,y,group,"tree")
        if corpus=="default42":
            restricted = group[np.all(late_counts[group]==late_counts,axis=1)]
            assert late_counts.sum()==380 and len(restricted)==512
            tests += exact_test(corpus,x,y,restricted,"tree_and_batch")
        for i in range(0,16,2):
            keep = ID[(ID!=i)&(ID!=i+1)]
            e,_,_,_ = compute_estimates(param,obs,doc_leaf,keep)
            for (observer,pred),value in e.items():
                if pred in ("topic","full","difference"):
                    deletions.append(dict(corpus=corpus,observer=observer,predictor=pred,
                                      omitted_parent=leaves[i].rsplit(".",1)[0],rho_or_difference=value))

    args.out.mkdir(exist_ok=True,parents=True)
    pd.concat(pair_ledgers,ignore_index=True).to_csv(args.out/"leaf_pair_distances.csv",index=False)
    scores=pd.DataFrame(values)
    scores.to_csv(args.out/"group_observer_matrix.csv",index=False)
    stats=pd.DataFrame(tests)
    stats['primary_null']=(stats.corpus=="default42")==(stats.null=="tree_and_batch")
    mask=stats.primary_null & (stats.predictor=="difference")
    assert mask.sum()==6
    stats.loc[mask,"p_holm_six"]=holm(stats.loc[mask,"p_exact"])
    stats.to_csv(args.out/"leaf_permutation_tests.csv",index=False)
    influence=pd.DataFrame(deletions)
    influence.to_csv(args.out/"omit_sibling_clade.csv",index=False)
    print(stats.loc[mask].to_string(index=False))
    print(scores.pivot(index=["corpus","predictor"],columns="observer",values="within_level_rho").round(3).to_string())
    print(influence.query("predictor=='difference'").groupby(["corpus","observer"]).rho_or_difference.agg(["min","max"]).round(3))

if __name__=="__main__":
    main()
