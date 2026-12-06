"""Out-of-fold leaf errors and fixed reporting depths on three CHDG text corpora.

Example:
    python fixed_resolution.py --output-dir results texts.jsonl 'texts(1).jsonl' 'texts(2).jsonl'

Fit one 16-class logistic model per training fold. A parent report uses the parent
of the leaf with the highest predicted probability. The five possibilities for
error_level are zero (correct leaf), one (sibling), two (first cousin), three
(same half but different quarter), and four (different half).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


TREE_NAMES = {
    "73756e66c6783006": "default_seed42",
    "606a95f376c57634": "default_seed43",
    "c73f87b07f812ba0": "configA_seed42",
}


def read_corpus(path):
    raw = path.read_bytes()
    records = sorted((json.loads(line) for line in raw.splitlines() if line.strip()),
                     key=lambda record: record["key"])
    tree_ids = {record["tree_id"] for record in records}
    if len(tree_ids) != 1 or not tree_ids <= TREE_NAMES.keys():
        raise ValueError("Expected one of the three recorded CHDG tree identifiers.")
    tree_id = next(iter(tree_ids))
    keys = [r["key"] for r in records]
    texts = np.array([r["text"] for r in records], dtype=object)
    labels = np.array([r["node_id"] for r in records])
    if len(keys) != len(set(keys)) or len(set(texts)) != 800:
        raise ValueError("Expected exactly 800 distinct documents and document keys.")
    if len(Counter(labels)) != 16 or set(Counter(labels).values()) != {50} or len(keys) != 800:
        raise ValueError("Expected 16 leaves with 50 documents per leaf.")
    return tree_id, keys, texts, labels, hashlib.sha256(raw).hexdigest()


def error_level(truth, prediction):
    for d, (a, b) in enumerate(zip(truth.split(".")[1:], prediction.split(".")[1:])):
        if a != b:
            return 4 - d
    return 0


def predict_tree(tree_id, keys, texts, labels):
    rows = []
    for repeat in range(3):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat)
        for fold, (train, test) in enumerate(cv.split(texts, labels)):
            vectorizer = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2)
            train_matrix = vectorizer.fit_transform(texts[train])
            test_matrix = vectorizer.transform(texts[test])
            model = LogisticRegression(C=10.0, max_iter=1000)
            model.fit(train_matrix, labels[train])
            predictions = model.predict(test_matrix)
            for i, prediction in zip(test, predictions):
                truth = labels[i]
                rows.append({
                    "run": TREE_NAMES[tree_id], "tree_id": tree_id,
                    "repeat": repeat, "fold": fold, "key": keys[i],
                    "true_leaf": truth, "predicted_leaf": prediction,
                    "error_level": error_level(truth, prediction),
                })
    return rows


def summary(frame):
    counts = np.bincount(frame["error_level"], minlength=5)
    n = len(frame)
    errors = n - counts[0]
    return {
        "documents": frame["key"].nunique(), "heldout_predictions": n,
        "leaf_correct": counts[0], "leaf_errors": errors,
        "sibling_errors": counts[1], "first_cousin_errors": counts[2],
        "different_quarter_errors": counts[3], "cross_root_errors": counts[4],
        "leaf_accuracy": counts[0] / n, "parent_accuracy": counts[:2].sum() / n,
        "grandparent_accuracy": counts[:3].sum() / n, "root_child_accuracy": counts[:4].sum() / n,
        "leaf_errors_with_correct_parent_share": counts[1] / errors if errors else np.nan,
        "mean_edges_between_true_and_predicted_leaf": 2 * frame["error_level"].mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs=3, metavar="JSONL")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest = []
    observed_documents = set()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for path in args.inputs:
            tree_id, keys, texts, labels, digest = read_corpus(path)
            normalized = {" ".join(text.split()).casefold() for text in texts}
            if len(normalized) != 800 or observed_documents.intersection(normalized):
                raise ValueError("Duplicate normalized texts within or across corpora.")
            observed_documents.update(normalized)
            manifest.append({"run": TREE_NAMES[tree_id], "tree_id": tree_id, "sha256": digest,
                             "sklearn": sklearn.__version__, "numpy": np.__version__})
            rows.extend(predict_tree(tree_id, keys, texts, labels))
    predictions = pd.DataFrame.from_records(rows)
    if set(predictions.tree_id) != set(TREE_NAMES):
        raise ValueError("The three expected trees must all be represented.")
    if (predictions.duplicated(["tree_id", "repeat", "key"]).any()
            or len(predictions) != 7200 or len(observed_documents) != 2400):
        raise ValueError("Incomplete or duplicated out-of-fold evaluations.")
    predictions.to_csv(args.output_dir / "leaf_predictions.csv", index=False)
    pd.DataFrame(manifest).to_csv(args.output_dir / "input_manifest.csv", index=False)
    reports = []
    for (name, tree), run in predictions.groupby(["run", "tree_id"], sort=False):
        for repeat, frame in run.groupby("repeat"):
            reports.append({"run": name, "tree_id": tree, "repeat": str(repeat), **summary(frame)})
        reports.append({"run": name, "tree_id": tree, "repeat": "all", **summary(run)})
    pd.DataFrame(reports).to_csv(args.output_dir / "fixed_resolution.csv", index=False)


if __name__ == "__main__":
    main()
