"""Verify the eight-tree screen and prepare the selected-case measurement evidence."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from shutil import copyfile

from plot_exp1 import LEVELS, compute_points, load_rows


def strictly_increasing(values):
    return all(b > a for a, b in zip(values, values[1:]))


def summarise(reconstruction, classification):
    protocol = json.loads((reconstruction / "protocol.json").read_text())
    records = {int(row["model_id"]): row
               for row in load_rows(classification / "screen_summary.csv")}
    ids = sorted(records)
    assert ids == protocol["model_ids"]
    summary = []
    for model in ids:
        ae = load_rows(reconstruction / "results" / str(model) / "ae_levels.csv")
        ae.sort(key=lambda r: int(r["lca_level"]))
        assert tuple(int(row["lca_level"]) for row in ae) == LEVELS
        mse = [float(row["median_mse"]) for row in ae]
        accuracy = [float(records[model][f"level{level}"]) for level in LEVELS]
        ae_strict = strictly_increasing(mse)
        accuracy_strict = strictly_increasing(accuracy)
        row = {"model_id": model,
               "strict_reconstruction": ae_strict,
               "strict_classification": accuracy_strict,
               "strict_both": ae_strict and accuracy_strict}
        row.update({f"mse_level_{h}": value for h, value in enumerate(mse)})
        row.update({f"accuracy_level_{h}": value for h, value in enumerate(accuracy)})
        summary.append(row)
    return summary


def export_selected(reconstruction, classification, out):
    rows = summarise(reconstruction, classification)
    evidence = out / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    with (evidence / "screen_profiles.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    eligible = [row for row in rows if row["strict_both"]]
    if not eligible:
        raise ValueError("No stored model meets the recorded illustration criterion")
    selected = min(eligible, key=lambda row: row["model_id"])
    model = selected["model_id"]
    ae = reconstruction / "results" / str(model)
    cls = classification / "results" / str(model)
    files = {"classification_pairs.csv": cls / "pairs.csv",
             "classification_checks.json": cls / "verified.json",
             "classification_protocol.json": classification / "protocol.json",
             "collections.csv": cls / "collections.csv",
             "ae_checks.json": ae / "audit.json",
             "native_checks.csv": ae / "native_checks.csv",
             "reconstruction_pairs.csv": ae / "ae_pairs.csv",
             "screen_protocol.json": reconstruction / "protocol.json"}
    for name, source in files.items():
        copyfile(source, evidence / name)
    plotted = compute_points(evidence)
    for point in plotted:
        level = point["lca_level"]
        assert isclose(selected[f"mse_level_{level}"], point["median_target_mse"],
                       rel_tol=1e-12, abs_tol=1e-15)
        assert selected[f"accuracy_level_{level}"] == point["mean_accuracy"]
    print(f"Selected {model} from {[r['model_id'] for r in eligible]}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reconstruction", type=Path)
    parser.add_argument("classification", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    export_selected(args.reconstruction, args.classification, args.out)
