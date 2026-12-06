"""Rebuild Experiment 1 from the selected tree's recorded reconstruction and classification tasks."""
import argparse
import csv
import json
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import isfinite, log10
from pathlib import Path
from statistics import mean, median, quantiles

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter


HERE = Path(__file__).resolve().parent
LEVELS = tuple(range(5))


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def lca_level(left, right):
    a, b = left.split(".")[1:], right.split(".")[1:]
    assert len(a) == len(b) == 4
    return next((4 - i for i in range(4) if a[i] != b[i]), 0)


def compute_points(inputs):
    classification = load_rows(inputs / "classification_pairs.csv")
    reconstruction = load_rows(inputs / "reconstruction_pairs.csv")
    record = json.loads((inputs / "classification_checks.json").read_text())
    model_id = record["model_id"]
    labels = sorted(record["evaluated_leaves"])
    assert len(labels) == 16
    unordered = set(combinations_with_replacement(labels, 2))
    assert len(classification) == len(unordered) == 136
    assert {(r["a"], r["b"]) for r in classification} == unordered
    assert len(reconstruction) == 256
    assert {(r["source_path"],r["target_path"]) for r in reconstruction} == set(product(labels, repeat=2))
    for row in classification:
        assert int(row["model_id"]) == model_id and int(row["lca_level"]) == lca_level(row["a"], row["b"])
        assert int(row["train_test_distinct_text_collisions"]) == 0
        assert int(row["test_n"]) == 40 and int(row["correct"])/40 == float(row["accuracy"])
    for row in reconstruction:
        source, target = row["source_path"], row["target_path"]
        assert int(row["model_id"]) == model_id and int(row["lca_level"]) == lca_level(source, target)
        assert int(row["target_group"]) == int(source == target)
        assert int(row["n_target_docs"]) == int(row["n_source_docs"]) == 100
        assert isfinite(float(row["reconstruction_mse"])) and float(row["reconstruction_mse"]) > 0
    result = []
    for h in LEVELS:
        class_rows = [row for row in classification if int(row["lca_level"]) == h]
        ae_rows = [row for row in reconstruction if int(row["lca_level"]) == h]
        assert len(class_rows) == (16, 8, 16, 32, 64)[h]
        assert len(ae_rows) == (16, 16, 32, 64, 128)[h]
        scores = [Fraction(int(row["correct"]), int(row["test_n"])) for row in class_rows]
        lower, _, upper = quantiles(scores, n=4, method="inclusive")
        mse = median(float(row["reconstruction_mse"]) for row in ae_rows)
        result.append(dict(model_id=model_id, lca_level=h, classification_tasks=len(scores),
                           correct_decisions=sum(int(row["correct"]) for row in class_rows),
                           test_decisions=40*len(scores), mean_accuracy=float(mean(scores)),
                           q25_pair_accuracy=float(lower), q75_pair_accuracy=float(upper),
                           reconstruction_directions=len(ae_rows), target_docs_per_direction=100,
                           median_target_mse=mse, log10_median_target_mse=log10(mse)))
    screen = load_rows(inputs / "screen_profiles.csv")
    eligible = []
    for row in screen:
        mse_series = [float(row[f"mse_level_{h}"]) for h in LEVELS]
        accuracy_series = [float(row[f"accuracy_level_{h}"]) for h in LEVELS]
        ascending = all(b > a for a, b in zip(mse_series, mse_series[1:]))
        ascending &= all(b > a for a, b in zip(accuracy_series, accuracy_series[1:]))
        assert ascending == (row["strict_both"] == "True")
        if ascending:
            eligible.append(int(row["model_id"]))
    assert len(screen) == 8 and eligible and model_id == min(eligible)
    return result


def draw(data, out):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9.4, "pdf.fonttype":42,
                         "ps.fonttype":42, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":"#65757B", "axes.labelcolor":"#20343B", "axes.axisbelow":True,
                         "xtick.color":"#20343B", "ytick.color":"#20343B", "legend.frameon":False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.82), layout="constrained")
    green, blue, tint = "#317449", "#176687", "#C8DFE8"
    for ax, title in [(left,"(a)  Reconstruction error"),(right,"(b)  Classification accuracy")]:
        ax.set_title(title, loc="left", fontsize=10.3, fontweight="bold", pad=8)
        ax.set(xlabel="LCA level", xticks=LEVELS, xlim=(-.09,4.09))
        ax.grid(axis="y", color="#dce3e5", linewidth=.65)
        ax.tick_params(length=3, width=.65, pad=3.5)
    left.plot(LEVELS,[r["log10_median_target_mse"] for r in data],color=green,lw=1.9,
              marker="o",ms=4.8,mec="white",mew=.65)
    left.set_ylabel(r"$\log_{10}$(median target MSE)")
    left.margins(y=.12)
    left.yaxis.set_major_locator(MaxNLocator(nbins=5))
    right.fill_between(LEVELS,[r["q25_pair_accuracy"] for r in data],
                       [r["q75_pair_accuracy"] for r in data],facecolor=tint)
    line, = right.plot(LEVELS,[r["mean_accuracy"] for r in data],color=blue,lw=1.9,
                       marker="o",ms=4.8,mec="white",mew=.65)
    right.set(ylabel="Held-out accuracy", ylim=(0,1.04), yticks=[0,.25,.5,.75,1])
    right.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    right.legend([line,Patch(facecolor=tint)], ["Pair mean","Pair interquartile range"],
                 loc="lower right",fontsize=8.0,labelspacing=.35,handlelength=1.6)
    for ext in (".pdf",".png"):
        fig.savefig(out/f"exp1_separation{ext}",dpi=300,bbox_inches="tight",pad_inches=.035)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,default=HERE/"evidence")
    parser.add_argument("--out",type=Path,default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = compute_points(args.evidence)
    with (args.out/"exp1_levels.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    draw(data,args.out)


if __name__ == "__main__":
    main()
