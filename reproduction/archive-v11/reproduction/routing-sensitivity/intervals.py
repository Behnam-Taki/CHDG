"""Paired percentile intervals with the true parent as resampling unit."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    folder = parser.parse_args().directory
    data = pd.read_csv(folder/"predictions.csv.gz", dtype={"doc_id":str})
    src = data.query("model == 'word_logistic'").set_index("doc_id")
    assert src.index.is_unique
    data["p"] = data.predicted_parent.eq(data.parent).astype(int)
    data["s"] = data.supplied_parent_leaf.eq(data.class_id).astype(int)
    data["r"] = data.routed_leaf.eq(data.class_id).astype(int)
    parents = sorted(data.parent.unique())
    assert len(parents) == 42
    rng = np.random.default_rng(45100)
    frequencies = rng.multinomial(len(parents), np.full(len(parents), 1/len(parents)), size=10000)
    rows = []
    metrics = ["parent", "supplied_leaf", "routed_leaf", "supplied_minus_routed"]
    boot = {}
    observed = {}
    for model, part in data.groupby("model", sort=False):
        assert set(part.doc_id) == set(src.index) and part.doc_id.is_unique
        assert np.array_equal(part.text_sha256, src.loc[part.doc_id,"text_sha256"])
        local = part.groupby("parent").agg(p=("p","sum"),s=("s","sum"),r=("r","sum"),
                                           n=("doc_id","size")).loc[parents]
        counts = local[["p","s","r"]].to_numpy()
        values = np.column_stack((counts, counts[:,1]-counts[:,2]))
        boot[model] = (frequencies @ values) / (frequencies @ local.n.to_numpy())[:,None]
        observed[model] = values.sum(axis=0)/local.n.sum()
    for model in boot:
        for comparison in ["absolute","minus_word_logistic"]:
            if model == "word_logistic" and comparison != "absolute":
                continue
            stats = boot[model] if comparison=="absolute" else boot[model]-boot["word_logistic"]
            obs = observed[model] if comparison=="absolute" else observed[model]-observed["word_logistic"]
            for j, metric in enumerate(metrics):
                lo, hi = np.quantile(stats[:,j],[.025,.975])
                rows.append(dict(model=model,comparison=comparison,metric=metric,
                                 estimate=obs[j],lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(folder/"parent_block_intervals.csv",index=False)


if __name__ == "__main__":
    main()
