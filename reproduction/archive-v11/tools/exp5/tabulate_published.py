"""Recalculate Table 5 and Experiment 5 textual comparisons from archived folds."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

ORDER = ("wos","htc_area","htc_augmented","amazon","dbpedia","scihtc_depth4",
         "semantic","semantic_43","semantic_A")


def fmt(val,digits):
    return f"{val.quantize(D(10)**-digits,rounding=ROUND_HALF_UP):f}"


def moments(values):
    avg=sum(values)/len(values)
    sd=(sum((x-avg)**2 for x in values)/(len(values)-1)).sqrt()
    return avg,sd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    by_level=defaultdict(dict)
    with gzip.open(args.project/"figure-data/experiment_5_task_folds.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            k = (r["condition"],int(r["level"]))
            paths=tuple(tuple(json.loads(r[s])) for s in ("path_a","path_b"))
            if paths in by_level[k]:
                raise ValueError("Duplicate pair")
            by_level[k][paths] = sum(D(r[f"fold_{i}_accuracy"]) for i in range(1,6))/5
    with (args.project/"reproduction/outputs/rev14_exp2/retained_paths.csv").open() as f:
        paths=defaultdict(set)
        for row in csv.DictReader(f):paths[row["corpus"]].add(tuple(json.loads(row["class_path"])))
    rows=[]
    for c in ORDER:
        supported={"htc_area":"wos","htc_augmented":"wos","scihtc_depth4":"scihtc"}.get(c,c)
        n=len(paths[supported]) if supported in paths else len(by_level[c,0])
        h=max(level for condition,level in by_level if condition==c)
        sibling=by_level[c,1]; root=by_level[c,h]
        s,ss=moments(sibling.values()); r,rs=moments(root.values())
        rows.append(dict(corpus=c, paths=n, sibling_pct=fmt(100*s,2),sibling_sd_pp=fmt(100*ss,1),
                         root_pct=fmt(100*r,2),root_sd_pp=fmt(100*rs,1),gap_pp=fmt(100*(r-s),2),
                         sibling_tasks=len(sibling), sibling_tasks_below_60=sum(v<D("0.6") for v in sibling.values())))
    with (args.out/"table5.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    matches=[]
    for level in (1,2):
        ref=by_level["wos",level]
        for export in ("htc_area","htc_augmented"):
            scores=by_level[export,level]
            if set(ref)!=set(scores):
                raise ValueError("Unmatched WoS and HTC-GEN class pairs")
            matches.append(dict(level=level,corpus=export,
                                above=sum(v>ref[p] for p,v in scores.items()),
                                equal=sum(v==ref[p] for p,v in scores.items()),
                                below=sum(v<ref[p] for p,v in scores.items())))
    with (args.out/"wos_matched_pairs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(matches[0]));w.writeheader();w.writerows(matches)
    print(f"{sum(len(v) for v in by_level.values())} tasks, {len(rows)} Table 5 rows.")


if __name__ == "__main__":
    main()
