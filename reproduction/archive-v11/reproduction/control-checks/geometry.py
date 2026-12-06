"""Compare topology, topic controls and full parameter distance on each realised tree."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "chdg-text"
sys.path.insert(0, str(DATA))
from parameters import ParameterSpace, SpaceConfig


def rows_for_tree(corpus, folder):
    space = ParameterSpace.from_file(DATA / "parameters.json", SpaceConfig())
    topic = [spec for spec in space.specs if spec.group == "topic"]
    assert len(topic) == 8 and len(space.specs) == 60
    topic_weight = sum(spec.weight for spec in topic)

    tree = json.loads((folder / "tree.json").read_text())
    theta = {node["node_id"]: space.from_json(node["theta"])
             for node in tree["nodes"] if node["is_leaf"]}
    texts = [json.loads(line) for line in (folder / "texts.jsonl").read_text().splitlines()]
    records = {record["key"]: record for record in texts}
    with np.load(folder / "embeddings.npz", allow_pickle=False) as archive:
        keys = archive["keys"]
        assert len(texts) == len(records) == len(set(keys)) == len(keys) == 800
        assert set(keys) == set(records)
        assert set(archive["tree_ids"]) == {tree["tree_id"]}
        assert all(records[k]["text"] == t and records[k]["tree_id"] == i
                   for k, t, i in zip(keys, archive["texts"], archive["tree_ids"], strict=True))
        vectors = archive["vecs"].astype(float)

    assert vectors.shape == (800, 3072) and np.isfinite(vectors).all()
    assert np.all(np.linalg.norm(vectors, axis=1) > 0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors -= vectors.mean(axis=0)
    assert np.all(np.linalg.norm(vectors, axis=1) > 0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    groups = np.array([records[k]["node_id"] for k in keys])
    assert len(theta) == 16 and all(np.sum(groups == leaf) == 50 for leaf in theta)
    centroids = {leaf: vectors[groups == leaf].mean(axis=0) for leaf in theta}

    result = []
    for first, second in itertools.combinations(sorted(theta), 2):
        a, b = theta[first], theta[second]
        path_a = first.split(".")
        path_b = second.split(".")
        common = itertools.takewhile(lambda pair: pair[0] == pair[1], zip(path_a, path_b))
        level = len(path_a) - sum(1 for _ in common)
        distances = [0.0 if np.array_equal(a[s.name], b[s.name]) else s.distance(a[s.name], b[s.name])
                     for s in topic]
        topic_distance = np.sqrt(sum(s.weight * d**2 for s, d in zip(topic, distances)) / topic_weight)
        result.append(dict(corpus=corpus, tree_id=tree["tree_id"], seed=tree["meta"]["seed"],
                           leaf_a=first, leaf_b=second, level=level, topic_distance=topic_distance,
                           full_distance=space.distance(a,b), text_distance=1-np.dot(centroids[first],centroids[second])))
    return pd.DataFrame(result)


def summarise(frame):
    answer = []
    for (corpus, tree_id, seed), tree in frame.groupby(["corpus", "tree_id", "seed"], sort=False):
        for score in ["level", "topic_distance", "full_distance"]:
            scores = tree[score].round(10)
            texts = tree.text_distance
            row = dict(corpus=corpus, tree_id=tree_id, seed=seed, description=score,
                       leaf_pairs=len(tree), rho=spearmanr(scores,texts).statistic)
            if score != "level":
                row["indistinguishable_siblings"] = int((scores[tree.level == 1] == 0).sum())
                # Partial rank correlation with an intercept for each LCA level.
                ranks = pd.DataFrame(dict(x=rankdata(scores), y=rankdata(texts), level=tree.level.to_numpy()))
                residual = ranks[["x","y"]] - ranks.groupby("level")[["x","y"]].transform("mean")
                row["within_level_rank_correlation"] = residual.x.corr(residual.y)
            answer.append(row)
    return pd.DataFrame(answer)


if __name__ == "__main__":
    folders = {"default42": DATA, "default43": DATA / "default-43", "cfgA": DATA / "config-A"}
    pairs = pd.concat([rows_for_tree(corpus, folder) for corpus, folder in folders.items()], ignore_index=True)
    assert len(pairs) == 360 and pairs.tree_id.nunique() == 3
    pairs.to_csv(HERE / "semantic_leaf_pairs.csv", index=False)
    summary = summarise(pairs)
    summary.to_csv(HERE / "semantic_geometry.csv", index=False)
    print(summary.to_string(index=False))
