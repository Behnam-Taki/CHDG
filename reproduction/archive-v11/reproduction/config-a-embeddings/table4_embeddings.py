"""Reproduce the embedding rows of Table 4 and retain distances at every LCA level."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE.parents[1]
DATA = MANUSCRIPT / "chdg-text"
N_PERMUTATIONS = 10_000


def load_corpus(folder, name):
    tree = json.loads((folder / "tree.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (folder / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
    by_key = {row["key"]: row for row in records}
    path = folder / "embeddings.npz"
    with np.load(path, allow_pickle=False) as data:
        keys = data["keys"].tolist()
        texts = data["texts"].tolist()
        ids = data["tree_ids"].tolist()
        models = Counter(data["embedding_models"].tolist()) if "embedding_models" in data else {}
        vectors = data["vecs"].astype(np.float64)
    assert len(records) == len(by_key) == len(keys) == len(set(keys)) == len(set(texts)) == 800
    assert len(texts) == len(ids) == len(keys) and set(keys) == set(by_key)
    assert all(by_key[k]["text"] == t and by_key[k]["tree_id"] == i == tree["tree_id"]
               for k,t,i in zip(keys,texts,ids))
    assert vectors.shape == (800,3072) and np.isfinite(vectors).all()
    assert (np.linalg.norm(vectors,axis=1) > 0).all()
    if name == "configA":
        assert models == {"text-embedding-3-large":800}
    nodes = np.array([by_key[k]["node_id"] for k in keys])
    leaf_ids = sorted(node["node_id"] for node in tree["nodes"] if node["is_leaf"])
    assert set(nodes) == set(leaf_ids) and set(Counter(nodes).values()) == {50} and len(leaf_ids) == 16
    audit = dict(tree_id=tree["tree_id"],tree_seed=tree["meta"]["seed"],
                 root_scale=tree["scales"][0],decay=tree["scales"][0]/tree["scales"][1],
                 tree_attempt=tree["meta"]["attempt"],matched_records=len(keys),
                 dimensions=vectors.shape[1],leaf_count=len(leaf_ids),texts_per_leaf=50,
                 embedding_models_in_archive=dict(models),sha256=sha256(path.read_bytes()).hexdigest())
    return vectors, nodes, leaf_ids, audit


def distances_for_state(name, leaves):
    replication = MANUSCRIPT/"figure-data"/"three-tree-replication"
    if name == "default42":
        frame = pd.read_csv(MANUSCRIPT/"figure-data"/"figure_8_leaf_pairs.csv",float_precision="round_trip")
    elif name == "default43":
        frame = pd.read_excel(replication/"default43-leaf-pairs.xlsx",sheet_name="pairs")
    else:
        frame = pd.read_csv(HERE/"cfgA_parameter_distances.csv",float_precision="round_trip")
    row_idx,col_idx = np.triu_indices(len(leaves),1)
    ids = [(leaves[i],leaves[j]) for i,j in zip(row_idx,col_idx)]
    keyed = frame.set_index(["node_a","node_b"])["theta_distance"]
    assert len(keyed) == len(ids) == 120 and set(keyed.index) == set(ids)
    values = keyed.loc[ids].to_numpy()
    assert np.isfinite(values).all() and np.min(values) > 0
    return values


def lca_level(a,b):
    a_path,b_path = a.split("."),b.split(".")
    assert len(a_path) == len(b_path) == 5
    for index,(u,v) in enumerate(zip(a_path,b_path)):
        if u != v:
            return len(a_path)-index
    return 0


def mantel(theta, text_means, perms, upper):
    # Spearman's denominator is fixed under permutations of the entire upper triangle.
    x = rankdata(theta) - (len(theta)+1)/2
    y = rankdata(text_means) - (len(text_means)+1)/2
    n = perms.shape[1]
    ranks = np.zeros((n,n))
    ranks[upper] = y
    ranks[(upper[1],upper[0])] = y
    permuted = ranks[perms[:,upper[0]],perms[:,upper[1]]]
    exceedances = np.count_nonzero(permuted @ x >= x @ y)
    return float(spearmanr(theta,text_means).statistic), (1+exceedances)/(1+len(perms))


def analyze(name,folder,perms):
    vectors,nodes,leaves,audit = load_corpus(folder,name)
    theta = distances_for_state(name,leaves)
    leaf_index = {node:i for i,node in enumerate(leaves)}
    group = np.array([leaf_index[x] for x in nodes])
    leaf_upper = np.triu_indices(len(leaves),1)
    text_upper = np.triu_indices(len(vectors),1)
    levels = np.array([[lca_level(a,b) for b in leaves] for a in leaves])
    levels_text = levels[group[text_upper[0]],group[text_upper[1]]]
    leaf_rows = pd.DataFrame(dict(corpus=name,node_a=np.array(leaves)[leaf_upper[0]],node_b=np.array(leaves)[leaf_upper[1]],
                                  lca_level=levels[leaf_upper],theta_distance=theta))
    unit = vectors/np.linalg.norm(vectors,axis=1,keepdims=True)
    residuals = unit-unit.mean(axis=0)
    assert (np.linalg.norm(residuals,axis=1)>0).all()
    centered = residuals/np.linalg.norm(residuals,axis=1,keepdims=True)
    associations,comparisons = [],[]
    for variant,vecs in [("raw",unit),("centered",centered)]:
        pair_distances = (1-vecs @ vecs.T)[text_upper]
        # The cross-leaf mean cosine distance is 1 minus the dot product of the leaf means
        # of unit document vectors. Do not re-normalise those leaf means.
        leaf_centres = np.stack([vecs[group==i].mean(axis=0) for i in range(len(leaves))])
        means = (1-leaf_centres @ leaf_centres.T)[leaf_upper]
        leaf_rows[variant+"_mean"] = means
        rho,p = mantel(theta,means,perms,leaf_upper)
        associations.append(dict(corpus=name,variant=variant,n_leaf_pairs=len(theta),rho=rho,p_leaf_permutation=p))
        neg = np.sort(pair_distances[levels_text==0])
        for level,expected in enumerate([19600,20000,40000,80000,160000]):
            pos = pair_distances[levels_text==level]
            assert len(pos)==expected
            if level:
                less = np.searchsorted(neg,pos,side="left")
                less_or_equal = np.searchsorted(neg,pos,side="right")
                auc = (less.sum()+less_or_equal.sum())/(2*len(neg)*len(pos))
            else:
                auc = None
            comparisons.append(dict(corpus=name,variant=variant,lca_level=level,n_pairs=len(pos),
                                    mean_cosine_distance=pos.mean(),n_within_leaf=len(neg),auc_vs_within=auc))
    return audit, associations, comparisons, leaf_rows


def verify_author_workbook(path):
    """Optional crosscheck of the archived distance extract against the author's workbook."""
    folder = DATA / "config-A"
    tree = json.loads((folder / "tree.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = {(row["node_id"],row["sample_index"]): row["text"] for row in rows}
    meta = pd.read_excel(path,sheet_name="meta").set_index("key")["value"]
    assert meta["tree_id"] == tree["tree_id"]
    assert meta["parameters_sha256"] == tree["parameters_sha256"]
    work_texts = pd.read_excel(path,sheet_name="texts",usecols=["node_id","sample_index","text"])
    assert len(work_texts) == len(expected) == 800
    assert work_texts.set_index(["node_id","sample_index"]).text.to_dict() == expected
    leaves = sorted(node["node_id"] for node in tree["nodes"] if node["is_leaf"])
    matrix = pd.read_excel(path,sheet_name="leaf_distances",index_col="leaf_id")
    assert set(matrix.index) == set(matrix.columns) == set(leaves)
    values = matrix.loc[leaves,leaves].to_numpy()
    assert np.array_equal(values,values.T)
    assert np.array_equal(values[np.triu_indices(16,1)],distances_for_state("configA",leaves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-workbook",type=Path,help="Optionally verify the original Configuration A XLSX export")
    args = parser.parse_args()
    if args.author_workbook:
        verify_author_workbook(args.author_workbook)
    rng = np.random.default_rng(0)
    perms = np.array([rng.permutation(16) for _ in range(N_PERMUTATIONS)])
    manifest,associations,comparisons,leaf_tables = {},[],[],[]
    for name,folder in [("default42",DATA),("default43",DATA/"default-43"),("configA",DATA/"config-A")]:
        audit,rhos,aucs,leaf_pairs = analyze(name,folder,perms)
        manifest[name] = audit
        associations.extend(rhos)
        comparisons.extend(aucs)
        leaf_tables.append(leaf_pairs)
    assert len({row["tree_id"] for row in manifest.values()}) == 3
    rs,cs = pd.DataFrame(associations),pd.DataFrame(comparisons)
    for corpus,expected in [("default42",(.540,.903,.539)),("default43",(.671,.890,.521))]:
        actual = list(rs.loc[rs.corpus==corpus,'rho'])
        actual.append(cs.loc[(cs.corpus==corpus)&(cs.variant=="centered")&(cs.lca_level==1),"auc_vs_within"].item())
        assert tuple(round(x,3) for x in actual)==expected
    (HERE/"archive_audit.json").write_text(json.dumps(manifest,indent=2)+"\n")
    rs.to_csv(HERE/"leaf_associations.csv",index=False)
    cs.to_csv(HERE/"lca_distances.csv",index=False)
    pd.concat(leaf_tables,ignore_index=True).to_csv(HERE/"leaf_pairs.csv",index=False)
    print(rs.to_string(index=False))
    print(cs.query("corpus == 'configA' and variant == 'centered'").to_string(index=False))


if __name__ == "__main__":
    main()
