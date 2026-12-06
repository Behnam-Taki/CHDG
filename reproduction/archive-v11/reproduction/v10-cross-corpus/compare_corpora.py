"""Fit the three CHDG corpora on the fixed Experiment 5 tasks and rebuild all profiles."""
import argparse
import csv
import gzip
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FOLDS = [f"fold_{n}_accuracy" for n in range(1, 6)]
TREES = {
    "semantic": ("", "73756e66c6783006"),
    "semantic_43": ("default-43", "606a95f376c57634"),
    "semantic_A": ("config-A", "c73f87b07f812ba0"),
}

def lca_level(a, b):
    assert len(a) == len(b)
    return next((len(a)-i for i,(x,y) in enumerate(zip(a,b)) if x!=y),0)

def fit_tree(condition, corpus, tasks, tree_id):
    tree = json.loads((corpus/"tree.json").read_text())
    rows = [json.loads(line) for line in (corpus/"texts.jsonl").read_text().splitlines() if line.strip()]
    assert tree["tree_id"]==tree_id and {r["tree_id"] for r in rows}=={tree_id}
    rows.sort(key=lambda r:(r["node_id"],r["key"]))
    assert len(rows)==len({r["key"] for r in rows})==len({r["text"].strip() for r in rows})==800
    nodes = defaultdict(list)
    for i, record in enumerate(rows):
        path = tuple(record["node_id"].split(".")[1:])
        nodes[path].append(i)
    assert len(nodes)==16 and {len(group) for group in nodes.values()}=={50}
    # Cache raw token counts only. The training fold alone determines the kept
    # columns (min_df=2), IDF, and model; held-out-only words never enter a fold.
    counts = CountVectorizer(stop_words="english").fit_transform(r["text"].strip() for r in rows)
    results = []
    for task in tasks:
        a,b = (tuple(json.loads(task[f"path_{s}"])) for s in ["a","b"])
        lvl = lca_level(a,b)
        assert lvl==task["level"]
        sides = [nodes[a],nodes[b]]
        if lvl==0:
            sides = [[side[i] for i in task[f"control_{label}"]] for side,label in zip(sides,["a","b"])]
        assert set(sides[0]).isdisjoint(sides[1])
        sample_counts = counts[sides[0]+sides[1]]
        y = np.repeat([0,1],list(map(len,sides)))
        folds = StratifiedKFold(5, shuffle=True, random_state=task["fold_seed"])
        scores = []
        for train, test in folds.split(y,y):
            train_counts = sample_counts[train]
            keep = np.asarray((train_counts>0).sum(axis=0)).ravel()>=2
            tfidf = TfidfTransformer(sublinear_tf=True)
            x_train = tfidf.fit_transform(train_counts[:,keep])
            x_test = tfidf.transform(sample_counts[test][:,keep])
            clf = LogisticRegression(C=10.0,max_iter=1000)
            clf.fit(x_train,y[train])
            scores.append(clf.score(x_test,y[test]))
        results.append(dict(condition=condition,pair_id=task["pair_id"],level=lvl,
                            path_a=task["path_a"],path_b=task["path_b"],
                            n_a=len(sides[0]),n_b=len(sides[1]),mean_accuracy=mean(scores), **dict(zip(FOLDS,scores))))
    assert len(results)==136
    return results

def load_folds(path):
    with gzip.open(path,"rt",newline="") as stream:
        return list(csv.DictReader(stream))

def write_profiles(all_rows, output):
    summaries = defaultdict(list)
    seen = set()
    for r in all_rows:
        a,b=json.loads(r["path_a"]),json.loads(r["path_b"])
        level=lca_level(a,b)
        assert level==int(r["level"]) and int(r["n_a"])==int(r["n_b"])==(50 if level else 25)
        key=(r["condition"],r["pair_id"])
        assert key not in seen
        seen.add(key)
        accuracy=mean(float(r[k]) for k in FOLDS)
        assert math.isclose(accuracy,float(r["mean_accuracy"]),rel_tol=0,abs_tol=1e-12)
        summaries[(r["condition"],len(a),level)].append(accuracy)
    all_profiles=[]
    for (name,depth,level),values in sorted(summaries.items()):
        all_profiles.append(dict(condition=name,path_depth=depth,lca_level=level,n_tasks=len(values),
                                 mean_accuracy=mean(values),sample_sd_across_tasks=stdev(values)))
    assert len(all_profiles)==37 and len(seen)==3490
    with (output/"figure_9_corpora.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_profiles[0]))
        writer.writeheader()
        writer.writerows(all_profiles)
    with gzip.open(output/"experiment_5_task_folds.csv.gz","wt",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    return all_profiles

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manuscript", type=Path, help="Root containing chdg-text and reproduction.")
    parser.add_argument("--output",type=Path,default=HERE)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    evidence=args.manuscript/"reproduction"/"outputs"
    reference=load_folds(evidence/"r18fig9"/"corpus_task_folds.csv.gz")
    reference_folds={r["pair_id"]:r for r in reference if r["condition"]=="semantic"}
    tasks=json.loads((evidence/"semantic_results"/"data"/"semantic_pair_selection.json").read_text())
    all_rows=[r for r in reference if r["condition"]!="semantic"]
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        for condition,(folder,tree_id) in TREES.items():
            rows=fit_tree(condition,args.manuscript/"chdg-text"/folder,tasks,tree_id)
            if condition=="semantic":
                assert {r["pair_id"] for r in rows}==set(reference_folds)
                for row in rows:
                    for col in FOLDS:
                        assert row[col]==float(reference_folds[row["pair_id"]][col])
            all_rows.extend(rows)
            print(f"{condition}: {len(rows)*5} fits",flush=True)
    profiles=write_profiles(all_rows,args.output)
    recorded={}
    with (evidence/"r18fig9"/"corpus_separability.csv").open() as stream:
        for r in csv.DictReader(stream):
            recorded[r["condition"],int(r["lca_level"])]=r
    for r in profiles:
        old=recorded.get((r["condition"],r["lca_level"]))
        if old:
            assert int(old["n_tasks"])==r["n_tasks"]
            for col in ["mean_accuracy","sample_sd_across_tasks"]:
                assert math.isclose(float(old[col]),r[col],rel_tol=0,abs_tol=2e-15)
    print(f"{len(profiles)} means verified over {len(all_rows)} tasks and {len(TREES)*5*len(tasks)} new fits.")

if __name__=="__main__":
    main()
