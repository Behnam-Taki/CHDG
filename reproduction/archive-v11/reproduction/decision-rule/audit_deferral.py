"""Audit a frozen selective-classification rule on the disjoint SciHTC sibling tasks.

Input is one OOF prediction per text and pair, with canonical columns as provided
by the experiment code. Scores are the probability of the predicted leaf.
Within-pair random retention chooses the same number of accepted texts from each
pair uniformly without replacement; its expected error count is analytic.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def summarize(scores, cut, total, matching_size):
    decisions = len(scores)
    if decisions != matching_size * 100 or scores["pair_id"].nunique() != matching_size:
        raise ValueError("Expected exactly 100 out-of-fold predictions from every pair.")
    if scores.duplicated(["pair_id", "doc"]).any() or (scores.groupby("pair_id").size() != 100).any():
        raise ValueError("Unexpected repeated or missing document within a pair.")
    if scores["score"].isna().any() or not scores["correct"].isin([0, 1]).all():
        raise ValueError("Invalid scores or correctness flags.")
    scored = scores.assign(accepted=scores["score"].ge(cut), error=1 - scores["correct"].astype(int))
    scored["accepted_error"] = scored["accepted"] & scored["error"].astype(bool)
    by_pair = scored.groupby("pair_id").agg(
        decisions=("doc", "size"), mistakes=("error", "sum"), accepted=("accepted", "sum"),
        accepted_mistakes=("accepted_error", "sum"))
    by_pair["random_expected_accepted_mistakes"] = by_pair.accepted * by_pair.mistakes / by_pair.decisions
    expected = by_pair.random_expected_accepted_mistakes.sum()
    accepted = scored["accepted"].sum()
    err = scored["accepted_error"].sum()
    metrics = {
        "cohort": total, "threshold": cut, "pairs": len(by_pair),
        "decisions": decisions, "unique_documents": scores["doc"].nunique(),
        "accepted": accepted, "deferred": decisions - accepted,
        "total_mistakes": int(scored["error"].sum()), "accepted_mistakes": int(err),
        "unconditional_accuracy": scored["correct"].mean(),
        "coverage": accepted / decisions, "selective_accuracy": 1 - err / accepted,
        "accepted_mistakes_per_100_incoming": 100 * err / decisions,
        "random_expected_mistakes_same_coverage_each_pair": expected,
        "random_expected_mistakes_per_100_incoming": 100 * expected / decisions,
        "random_expected_selective_accuracy": 1 - expected / accepted,
    }
    return metrics, by_pair


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("oof", type=Path)
    ap.add_argument("pairs", type=Path, help="Frozen leaf-disjoint pair list")
    ap.add_argument("threshold", type=float, help="Frozen threshold from seed 42 development corpus")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--dataset-column", default="corpus")
    ap.add_argument("--dataset-value", default="scihtc")
    ap.add_argument("--score-column", default="confidence")
    ap.add_argument("--correct-column", default="correct")
    ap.add_argument("--doc-column", default="doc_id")
    args = ap.parse_args()
    scores = pd.read_csv(args.oof, low_memory=False, float_precision="round_trip")
    scores = scores[scores[args.dataset_column].eq(args.dataset_value)].copy()
    scores = scores.rename(columns={args.score_column: "score", args.correct_column: "correct", args.doc_column: "doc"})
    pairs = pd.read_csv(args.pairs)
    if len(pairs) != 47 or len(set(pairs.class_a) | set(pairs.class_b)) != 94:
        raise ValueError("The frozen leaf-disjoint subset is incomplete.")
    if not set(pairs.pair_id) <= set(scores.pair_id):
        raise ValueError("The OOF records do not contain the frozen tasks.")
    subset = scores[scores.pair_id.isin(pairs.pair_id)]
    if subset.doc.nunique() != len(subset):
        raise ValueError("A leaf-disjoint cohort should include each document once.")
    summaries = []
    for cohort, frame, count in [("all", scores, 97), ("leaf_disjoint", subset, 47)]:
        summary, detail = summarize(frame, args.threshold, cohort, count)
        summaries.append(summary)
        detail.to_csv(args.output_dir / f"scihtc_{cohort}_deferral_by_pair.csv")
    pd.DataFrame(summaries).to_csv(args.output_dir / "scihtc_deferral_audit.csv", index=False)


if __name__ == "__main__":
    main()
