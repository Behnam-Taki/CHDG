"""Rebuild the supplementary count-observer summary from all unordered distinct pairs."""
import csv
import gzip
import json
from collections import defaultdict
from itertools import combinations
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "rev14_exp2"
PROTOCOL = json.loads((HERE/"protocol.json").read_text())

def main():
    rows = []
    total = 0
    for corpus in PROTOCOL["corpus_order"]:
        tree_means = defaultdict(list)
        sizes = {}
        leaves = 0
        for seed in PROTOCOL["tree_seeds"]:
            by_level = defaultdict(list)
            paths = {}
            with (SOURCE/"retained_paths.csv").open() as source:
                for record in csv.DictReader(source):
                    if record["corpus"] == corpus:
                        paths[int(record["class_id"])] = json.loads(record["class_path"])
            leaves = len(paths)
            expected = set(combinations(sorted(paths),2))
            with gzip.open(SOURCE/f"pairs_{corpus}_{seed}.csv.gz","rt",newline="") as source:
                for r in csv.DictReader(source):
                    i,j,h = int(r["class_i"]),int(r["class_j"]),int(r["lca_level"])
                    expected.remove((i,j))
                    left,right = paths[i],paths[j]
                    assert h == next(len(left)-k for k,(a,b) in enumerate(zip(left,right)) if a != b)
                    x = float(r["count_accuracy"])
                    assert .5-1e-12 <= x <= 1+1e-12
                    by_level[h].append(x)
            assert not expected
            means = [mean(by_level[h]) for h in sorted(by_level)]
            assert all(a<b for a,b in zip(means,means[1:]))
            for h,values in by_level.items():
                sizes[h] = len(values)
                tree_means[h].append(mean(values))
                total += len(values)
        ref = next(r for r in csv.DictReader((SOURCE/"topology_transfer_summary.csv").open()) if r["corpus"]==corpus)
        for h,seed_means in sorted(tree_means.items()):
            result = mean(seed_means)
            assert isclose(result,float(ref[f"level_{h}"]),rel_tol=0,abs_tol=2e-15)
            rows.append(dict(corpus=corpus,retained_leaves=leaves,lca_level=h,
                             distinct_pairs_per_tree=sizes[h],seeds=len(seed_means),
                             mean_count_bayes_accuracy=result))
    assert total == 136074
    with (HERE/"supplementary_count_observer.csv").open("w",newline="") as dest:
        w = csv.DictWriter(dest,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Verified",total,"pair-tree count accuracies, complete pair coverage and LCA levels.")

if __name__=="__main__":
    main()
