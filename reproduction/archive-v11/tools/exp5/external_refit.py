"""Reconstruct the six external Experiment 5 refits from supplied source data.

The archived leaf support and pair list are fixed. Sampling choices for which no
historical record survives are documented in the accompanying README.
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

CONDITIONS = ("wos", "htc_area", "htc_augmented", "amazon", "dbpedia", "scihtc_depth4")
FOLDS = [f"fold_{n}_accuracy" for n in range(1, 6)]


def rows(path, sheet=None):
    """Read one named workbook sheet or a delimited-text/JSONL export."""
    suffixes = path.suffixes
    if path.suffix.lower() == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            ws = wb[sheet] if sheet else wb.worksheets[0]
            values = iter(ws.values)
            names = list(next(values))
            for record in values:
                yield dict(zip(names, record))
        finally:
            wb.close()
        return
    with (gzip.open if suffixes[-1] == ".gz" else open)(
        path, "rt", encoding="utf-8-sig", errors="surrogateescape", newline=""
    ) as stream:
        if ".jsonl" in suffixes or ".ndjson" in suffixes:
            yield from (json.loads(line) for line in stream if line.strip())
        else:
            yield from csv.DictReader(stream, delimiter="\t" if ".tsv" in suffixes else ",")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def random_state(*fields):
    key = json.dumps(fields, ensure_ascii=False)
    return int(digest(key)[:16], 16)


def norm(values):
    # Match the manuscript's already established labels; retain their canonical
    # spelling and numeric types from the archived path in all output records.
    return tuple(" ".join(str(v).strip().casefold().split()) for v in values)


def official_sci_labels(path):
    choices = defaultdict(set)
    for row in rows(path):
        branch = [v.strip() for v in row["Category"].split("->")]
        if len(branch) >= 5 and branch[0] == "CCS" and all(v and "~" not in v for v in branch):
            choices[row["id"].strip()].add(norm(branch[1:5]))
    # The historical policy for ambiguous rows beyond the archived subset is unknown.
    return {k: next(iter(v)) for k, v in choices.items() if len(v) == 1}


def read_layout(project, condition):
    topology = "wos" if condition in ("wos", "htc_area", "htc_augmented") else condition
    if condition == "scihtc_depth4":
        topology = "scihtc"
    path = project / "reproduction/outputs/rev14_exp2/retained_paths.csv"
    support = [tuple(json.loads(r["class_path"])) for r in rows(path) if r["corpus"] == topology]
    tasks = [r for r in rows(project/"figure-data/experiment_5_task_folds.csv.gz")
             if r["condition"] == condition]
    if not support or not tasks:
        raise ValueError(f"Missing archived support or tasks for {condition}")
    for r in tasks:
        if any(tuple(json.loads(r[f"path_{side}"])) not in support for side in ("a","b")):
            raise ValueError("A stored task refers to a path outside its corpus support")
    return support, tasks


def sample(args, support):
    canonical = {norm(p): p for p in support}
    if len(canonical) != len(support):
        raise ValueError("Ambiguous normalised class labels")
    scipath = args.project/"reproduction/decision-rule/design"
    fixed = {}
    if args.condition == "scihtc_depth4" and args.scihtc_labels:
        fixed = {int(r["source_record_index0"]): r for r in rows(scipath/"scihtc_records.csv.gz")}
        official = official_sci_labels(args.scihtc_labels)
    frozen_paths = {tuple(json.loads(r["class_path"])) for r in fixed.values()}
    domain_map = json.loads(args.domain_map.read_text()) if args.domain_map else {}
    samples = defaultdict(list)
    count = Counter()
    rng = {p: random.Random(random_state(args.seed, args.condition, p)) for p in support}
    seen_ids = {r["id"] for r in fixed.values()}
    seen_text = {r["text_sha256"] for r in fixed.values()}
    seen_products = set()
    for i, row in enumerate(rows(args.input, args.sheet)):
        ident_value = row[args.id_field] if args.id_field else i
        ident = "" if ident_value is None else str(ident_value).strip()
        value = row[args.text_field]
        text = "" if value is None else str(value).strip()
        if not text or not ident:
            continue
        try:
            sha = digest(text)
        except UnicodeEncodeError:
            continue
        if i in fixed:
            f = fixed[i]
            path = tuple(json.loads(f["class_path"]))
            if ident != f["id"] or sha != f["text_sha256"]:
                raise ValueError(f"Historical SciHTC row {i} disagrees with the archived ID/hash.")
            samples[path].append((int(f["within_class_position"]), i, ident, sha, text))
            continue
        if args.scihtc_labels:
            key = official.get(ident, ())
        elif args.path_field:
            field = row[args.path_field]
            branch = json.loads(field) if isinstance(field, str) else field
            if not isinstance(branch, (tuple, list)):
                raise ValueError("The path field must contain a JSON array")
            key = norm(branch)
        else:
            branch = [row[col] for col in args.path_fields]
            if domain_map:
                branch[0] = domain_map.get(str(branch[0]), branch[0])
            key = norm(branch)
        path = canonical.get(key)
        if path is None or path in frozen_paths or ident in seen_ids or sha in seen_text:
            continue
        if args.condition == "amazon":
            value = row[args.product_field]
            product = "" if value is None else str(value).strip()
            if not product or product in seen_products:
                continue
            seen_products.add(product)
        seen_ids.add(ident)
        seen_text.add(sha)
        count[path] += 1
        item = (i, i, ident, sha, text)
        reservoir = samples[path]
        if len(reservoir)<50:
            reservoir.append(item)
        else:
            index = rng[path].randrange(count[path])
            if index<50:
                reservoir[index] = item
    invalid = [(p,len(samples[p])) for p in support if len(samples[p]) != 50]
    if invalid:
        raise ValueError(f"Expected 50 admissible rows per archived path. First gaps: {invalid[:3]}")
    for p in support:
        samples[p].sort()
        if p in frozen_paths and [r[0] for r in samples[p]] != list(range(50)):
            raise ValueError("Missing or repeated archived within-class position")
    return samples


def write_csv(path, data):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def fit_tasks(args, tasks, samples):
    frozen = {}
    if args.condition == "scihtc_depth4" and args.scihtc_labels:
        with (args.project/"reproduction/decision-rule/design/tasks.json").open() as f:
            frozen = {r["pair_id"]:r for r in json.load(f)["scihtc"]}
    output = []
    for task in tasks:
        paths = [tuple(json.loads(task[f"path_{s}"])) for s in ("a","b")]
        a,b = (samples[p] for p in paths)
        f = frozen.get(task["pair_id"])
        fold_seed = f["fold_seed"] if f else int(task["pair_id"].rsplit("_",1)[1])
        if a is b:
            indices = list(range(50))
            random.Random(random_state(args.seed, task["pair_id"],"control")).shuffle(indices)
            a,b = [a[k] for k in indices[:25]], [b[k] for k in indices[25:]]
        text = [r[-1] for r in a+b]
        if len(text) != len(set(text)):
            raise ValueError(f"Shared text in {task['pair_id']}")
        y = np.repeat([0,1], [len(a),len(b)])
        scores = []
        cv = StratifiedKFold(5,shuffle=True,random_state=fold_seed)
        for pos,(train,test) in enumerate(cv.split(text,y)):
            if f and test.tolist() != f["test_positions_by_fold"][pos]:
                raise ValueError("SciHTC fold does not match the stored indices")
            clf = make_pipeline(TfidfVectorizer(stop_words="english",sublinear_tf=True,min_df=2),
                                LogisticRegression(C=10,max_iter=1000))
            clf.fit([text[i] for i in train],y[train])
            scores.append(float(clf.score([text[i] for i in test],y[test])))
        match = all(abs(s-float(task[c]))<1e-12 for s,c in zip(scores,FOLDS))
        if f and not match:
            raise ValueError(f"Historical SciHTC sibling score mismatch: {task['pair_id']}")
        result = {k:task[k] for k in ("condition","pair_id","level","path_a","path_b","n_a","n_b")}
        result.update(dict(zip(FOLDS,scores)))
        result.update(mean_accuracy=mean(scores), fold_seed=fold_seed, all_scores_match_archive=match,
                      exact_scihtc_sibling_design=bool(f))
        output.append(result)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True,help="Archive root with reproduction/ and figure-data/")
    parser.add_argument("--condition",choices=CONDITIONS,required=True)
    parser.add_argument("--input",required=True,type=Path,help="CSV[.gz], TSV[.gz], JSONL[.gz] or XLSX")
    parser.add_argument("--sheet",help="XLSX worksheet; defaults to first sheet")
    parser.add_argument("--text-field",required=True)
    parser.add_argument("--id-field",help="Stable document identifier; default is input row index")
    parser.add_argument("--product-field",help="Amazon product identifier")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--path-fields",nargs="+",help="One source column per path level")
    group.add_argument("--path-field",help="One column containing a JSON path array")
    group.add_argument("--scihtc-labels",type=Path,help="Official train_ids_all_categories.csv")
    parser.add_argument("--domain-map",type=Path,help="Optional JSON map of source first-column labels to canonical domain IDs")
    parser.add_argument("--seed",type=int,default=8481,help="Reconstruction sampling seed")
    parser.add_argument("--out",type=Path,required=True,help="New, empty results directory")
    args=parser.parse_args()
    if args.condition=="amazon" and not args.product_field:
        parser.error("Amazon requires --product-field")
    if args.scihtc_labels and (args.condition!="scihtc_depth4" or not args.id_field):
        parser.error("--scihtc-labels requires the SciHTC condition and --id-field id")
    if args.domain_map and not args.path_fields:
        parser.error("--domain-map applies only when using --path-fields")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a new or empty output directory")
    args.out.mkdir(parents=True,exist_ok=True)
    support,tasks = read_layout(args.project,args.condition)
    selected = sample(args,support)
    manifest=[dict(path=json.dumps(p,ensure_ascii=False),position=i,source_index=r[1],id=r[2],text_sha256=r[3])
              for p, members in selected.items() for i,r in enumerate(members)]
    write_csv(args.out/"selected_records.csv",manifest)
    with threadpool_limits(limits=1):
        results = fit_tasks(args,tasks,selected)
    write_csv(args.out/"refit_task_folds.csv",results)
    print(f"Evaluated {len(tasks)} tasks; {sum(r['all_scores_match_archive'] for r in results)} match all archived folds.")


if __name__ == "__main__":
    main()
