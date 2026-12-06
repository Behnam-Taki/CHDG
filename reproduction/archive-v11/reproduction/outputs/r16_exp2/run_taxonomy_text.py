"""Run held-out generation and classification with the existing Experiment 1 estimator."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import random
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
sys.path.insert(0, str(OUTPUTS / "rev14_exp2"))
sys.path.insert(0, str(OUTPUTS / "exp1_revision_runs" / "code"))

import compare_trees as evaluator
import transfer
import numpy as np

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
CORPORA = PROTOCOL["corpus_order"]
SEEDS = PROTOCOL["tree_seeds"]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def sample_pairs():
    selected = []
    for index, corpus in enumerate(CORPORA):
        path_of = dict(transfer.fetch_paths(corpus))
        depth = len(next(iter(path_of.values())))
        pairs = {h: [] for h in range(depth + 1)}
        pairs[0] = [(i, i) for i in sorted(path_of)]
        for i, j in combinations(sorted(path_of), 2):
            level = next(depth - x for x, (a, b) in enumerate(zip(path_of[i], path_of[j])) if a != b)
            pairs[level].append((i, j))
        for level, candidates in pairs.items():
            selection_seed = 17000 + 10 * index + level
            n = PROTOCOL["pairs_per_level"] if level else PROTOCOL["control_leaves"]
            chosen = sorted(random.Random(selection_seed).sample(candidates, n))
            for a, b in chosen:
                selected.append(dict(corpus=corpus, lca_level=level, class_a=a, class_b=b,
                                     n_eligible=len(candidates), selection_seed=selection_seed))
    path = HERE / "pair_selection.csv"
    if path.is_file():
        actual = read_csv(path)
        assert [{k:str(v) for k,v in row.items()} for row in selected] == actual
    else:
        write_csv(path, selected)


def rebuild(corpus, seed):
    expected = read_csv(OUTPUTS / "rev14_exp2" / f"rates_{corpus}_{seed}.csv")
    audit = json.loads((OUTPUTS / "rev14_exp2" / f"audit_{corpus}_{seed}.json").read_text())
    path_of = dict(transfer.fetch_paths(corpus))
    children = defaultdict(set)
    depth = len(next(iter(path_of.values())))
    for path in path_of.values():
        for j in range(depth):
            children[path[:j]].add(path[:j+1])
    random.seed(seed)
    np.random.seed(seed)
    transfer.install()
    transfer.AUDIT.clear()
    with open(os.devnull, "w") as sink, redirect_stdout(sink):
        model = transfer.SyntheticGeneratorModel(["noun","adj","adv","verb"], 2)
        digest = evaluator.digest(model.describe())
        assert digest == audit["root_sha256"]
        nodes = {(): model.root_document_distribution}
        parents = [()]
        for j in range(depth):
            next_parents = []
            for parent in parents:
                for child in sorted(children[parent]):
                    nodes[child] = nodes[parent].derivate(distance_scale=2 / 4**j)
                    next_parents.append(child)
            parents = next_parents
    assert len(nodes) - 1 == audit["edges"]
    banks = {int(row["class_id"]): nodes[path_of[int(row["class_id"])]] for row in expected}
    assert len(banks) == len(expected) == audit["leaves"]
    for row in expected:
        node = banks[int(row["class_id"])]
        assert node.name == row["generator_leaf"]
        assert not node.derivations
        ref = float(row["paragraph_rate"]), float(row["sentence_rate"])
        np.testing.assert_allclose(transfer.rates(node), ref, rtol=5e-15, atol=1e-15)
    return banks, digest


def run(corpus, seed):
    start = time.monotonic()
    assert corpus in CORPORA and seed in SEEDS
    evaluator.load_original_evaluator()
    subset = [r for r in read_csv(HERE / "pair_selection.csv") if r["corpus"] == corpus]
    trials = [(int(r["lca_level"]), (int(r["class_a"]), 0),
               (int(r["class_b"]), int(r["class_a"] == r["class_b"]))) for r in subset]
    needed = Counter(key for _, a, b in trials for key in (a, b))
    leaves, root_hash = rebuild(corpus, seed)
    index = CORPORA.index(corpus)
    collections, store = [], {}
    extractor = evaluator.LanguageAgnosticFeatureExtractor()
    def fetch(key):
        if key not in store:
            leaf, group = key
            generation_seed = 100000000 + 1000000*(seed-SEEDS[0]) + 100000*index + 11*leaf + group
            random.seed(generation_seed)
            np.random.seed(generation_seed)
            node = leaves[leaf]
            texts = [node.generate_sample(node.name) for _ in range(100)]
            store[key] = evaluator.Collection(texts, extractor)
            collections.append(dict(corpus=corpus, seed=seed, class_id=leaf, group=group,
                                    collection_seed=generation_seed, generator_path=node.name,
                                    n_docs=len(texts), mean_characters=sum(map(len,texts))/len(texts),
                                    sha256=store[key].hash, n_unique=len(set(texts))))
        return store[key]
    rows = []
    checked = False
    all_warnings = Counter()
    for level, a, b in trials:
        validate = level > 0 and not checked
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score = evaluator.pair_eval(fetch(a), fetch(b), validate)
        for warning in caught:
            all_warnings[warning.category.__name__ + ": " + str(warning.message)] += 1
        checked |= validate
        rows.append(dict(corpus=corpus, seed=seed, lca_level=level, class_a=a[0], class_b=b[0],
                         validated_against_original=int(validate), **score))
        for key in (a,b):
            needed[key] -= 1
            if needed[key] == 0:
                del store[key]
    assert not store and checked
    dest = HERE / "runs"
    dest.mkdir(exist_ok=True)
    write_csv(dest / f"pairs_{corpus}_{seed}.csv", rows)
    write_csv(dest / f"collections_{corpus}_{seed}.csv", collections)
    status = dict(corpus=corpus,seed=seed,profile_root_sha256=root_hash,
                  leaves_with_verified_rates=len(leaves),n_tasks=len(rows),n_collections=len(collections),
                  n_documents=100*len(collections),elapsed_seconds=round(time.monotonic()-start,2),
                  exact_native_feature_and_score_check=True,warnings=dict(all_warnings))
    (dest / f"audit_{corpus}_{seed}.json").write_text(json.dumps(status,indent=2) + "\n")
    print(json.dumps(status),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choose-pairs", action="store_true")
    parser.add_argument("corpus", choices=CORPORA, nargs="?")
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    args = parser.parse_args()
    if args.choose_pairs:
        sample_pairs()
    else:
        run(args.corpus,args.seed)
