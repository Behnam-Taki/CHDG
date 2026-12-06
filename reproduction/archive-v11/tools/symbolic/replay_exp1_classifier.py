"""Replay the frozen Exp. 1 lexical classifier using its original code and saved input manifest.

The original launcher also checked a workbook and a second copy of each model
inside the historical author ZIP. Here the included bytes and the regenerated
document collections are checked against the archived per-tree SHA-256 values.
"""
import argparse
import csv
from hashlib import sha256
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
import random
import sys

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

def replay(root, model_id, selected, out):
    import numpy as np
    screen = root / "reproduction/outputs/rev14_screen"
    sys.path.insert(0, str(screen))
    from decode import load_state
    import compare_trees as evaluator

    source = screen / "results" / str(model_id)
    state = json.loads((source / "state.json").read_text())
    binary = (root / "reproduction/upload" / f"model_#{model_id}").read_bytes()
    if sha256(binary).hexdigest() != state["sha256"]:
        raise ValueError("Frozen model bytes differ from the archived fingerprint.")
    model, _ = load_state(binary)
    paths = state["evaluated_leaves"]
    schedule = list(combinations_with_replacement(range(len(paths)), 2))
    if selected:
        if tuple(selected) not in schedule:
            raise ValueError("Use two ordered, zero-based leaf indices within 0..15.")
        schedule = [tuple(selected)]
    needed = {(a, 0) for a, b in schedule} | {(b, int(a == b)) for a, b in schedule}
    evaluator.load_original_evaluator()
    extractor = evaluator.LanguageAgnosticFeatureExtractor()
    groups = {}
    for row in read_csv(source / "collections.csv"):
        key = int(row["slot"]), int(row["group"])
        if key not in needed:
            continue
        if row["path"] != paths[key[0]]:
            raise ValueError("Collection and frozen leaf manifests disagree.")
        random.seed(int(row["seed"]))
        np.random.seed(int(row["seed"]))
        docs = [model.root_document_distribution.generate_sample(row["path"]) for _ in range(int(row["documents"]))]
        group = evaluator.Collection(docs, extractor)
        if group.hash != row["sha256"]:
            raise ValueError(f"Document collection differs from its archived digest: {key}")
        groups[key] = group
    actual = []
    reference = {(r["a"], r["b"]): r for r in read_csv(source / "pairs.csv")}
    for a, b in schedule:
        score = evaluator.pair_eval(groups[a, 0], groups[b, int(a == b)], (a, b) == (0, 4))
        expected = reference[paths[a], paths[b]]
        for field in ["correct", "test_n", "label0_correct", "label1_correct"]:
            if int(expected[field]) != score[field]:
                raise ValueError(f"Recomputed {field} differs for {paths[a]}, {paths[b]}.")
        actual.append(dict(model_id=model_id, lca_level=expected["lca_level"],
                           a=paths[a], b=paths[b], **score))
    out.parent.mkdir(parents=True, exist_ok=True)
    evaluator.save_csv(out, actual)
    print(f"{model_id}: verified {len(needed)} regenerated collections and {len(actual)} task scores; wrote {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=int, choices=[1, 2, 4, 8, 16, 32, 64, 99])
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="Unpacked bundle root containing reproduction/. Defaults to current directory.")
    parser.add_argument("--pair", nargs=2, type=int, metavar=("A", "B"),
                        help="Run one slot pair. Without this option all 136 tasks are evaluated.")
    parser.add_argument("--out", type=Path, required=True, help="CSV output path for replay results.")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Set PYTHONHASHSEED=0 before starting Python.")
    replay(args.root.resolve(), args.model, args.pair, args.out)
