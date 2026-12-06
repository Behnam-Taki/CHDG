"""Regenerate both panels of the symbolic parameter sensitivity experiment."""
import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
COUNTS = (16, 8, 16, 32, 64)


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def aggregate(records):
    protocol = json.loads((records / "protocol.json").read_text())
    configs = {int(key): tuple(value) for key, value in protocol["settings"].items()}
    seeds = protocol["common_new_tree_seeds"]
    required = {(2, 3), (2, 4), (2, 5), (0.5, 3), (0.125, 3)}
    assert set(configs.values()) == required and len(configs) == len(required)
    assert seeds == [91001, 91002, 91003]
    runs = defaultdict(dict)
    for record in load_csv(records / "all_pairs.csv"):
        cfg, seed = int(record["config"]), int(record["seed"])
        if seed not in seeds:
            raise ValueError(f"Seed {seed} is outside the matched design")
        pair = int(record["leaf_a"]), int(record["leaf_b"])
        h, n, correct = int(record["height"]), int(record["test_n"]), int(record["correct"])
        assert cfg in configs and h == (pair[0] ^ pair[1]).bit_length()
        assert n == 40 and int(record["train_test_distinct_text_collisions"]) == 0
        assert correct == int(record["label0_correct"]) + int(record["label1_correct"])
        assert 0 <= correct <= n and float(record["accuracy"]) == correct / n
        assert pair not in runs[cfg, seed]
        runs[cfg, seed][pair] = (h, correct)
    expected_pairs = set(combinations_with_replacement(range(16), 2))
    assert len(runs) == 15 and all(group.keys() == expected_pairs for group in runs.values())

    tree_report = {(int(r["config"]), int(r["seed"])): r
                   for r in load_csv(records / "accuracy_by_tree.csv")}
    config_report = {int(r["config"]): r for r in load_csv(records / "accuracy_by_setting.csv")}
    rows = []
    for cfg, (d0, alpha) in configs.items():
        for level, count in enumerate(COUNTS):
            row = dict(configuration_id=cfg, initial_scale=d0, decay_alpha=alpha,
                       lca_level=level, n_trees=len(seeds), pairs_per_tree=count,
                       n_test_documents_per_pair=40)
            means = []
            for seed in seeds:
                correct = [num for h, num in runs[cfg, seed].values() if h == level]
                assert len(correct) == count
                score = Fraction(sum(correct), 40 * count)
                assert isclose(float(score), float(tree_report[cfg, seed][f"h{level}"]),
                               abs_tol=1e-14, rel_tol=0)
                means.append(score)
                row[f"correct_seed_{seed}"] = sum(correct)
                row[f"accuracy_seed_{seed}"] = float(score)
            row["mean_accuracy"] = float(mean(means))
            assert isclose(row["mean_accuracy"], float(config_report[cfg][f"h{level}"]),
                           abs_tol=1e-14, rel_tol=0)
            rows.append(row)
    approved = { (int(r["decay_alpha"]), int(r["lca_level"])): r
                for r in load_csv(records / "approved_decay_reference.csv")}
    for r in rows:
        if r["initial_scale"] == 2:
            old = approved[r["decay_alpha"], r["lca_level"]]
            assert r["mean_accuracy"] == float(old["mean_held_out_accuracy"])
            for seed in seeds:
                assert r[f"correct_seed_{seed}"] == int(old[f"correct_decisions_seed_{seed}"])
    return rows


def draw(rows, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.labelcolor": "#21333C", "xtick.color": "#21333C",
                         "ytick.color": "#21333C", "axes.edgecolor": "#65777E",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.axisbelow": True})
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.2), sharex=True, sharey=True,
                             layout="constrained")
    fig.set_constrained_layout_pads(wspace=0.045)
    styles = [("#11678D", "o", "-", 4.1), ("#B65029", "s", "--", 5.3),
              ("#65558C", "^", "-.", 6.7)]
    panels = [
        (r"(a) Decay factor at $d_0=2$", "decay_alpha", [3, 4, 5], "initial_scale", 2, r"\alpha"),
        (r"(b) Initial scale at $\alpha=3$", "initial_scale", [0.125, 0.5, 2], "decay_alpha", 3, r"d_0"),
    ]
    for ax, (title, varied, values, held, fixed, symbol) in zip(axes, panels):
        handles = []
        for i in reversed(range(3)):
            value = values[i]
            points = sorted((r for r in rows if r[held] == fixed and r[varied] == value),
                            key=lambda r: r["lca_level"])
            assert [p["lca_level"] for p in points] == list(range(5))
            style_index = i if varied == "decay_alpha" else 2 - i
            color, marker, linestyle, size = styles[style_index]
            line, = ax.plot([p["lca_level"] for p in points], [p["mean_accuracy"] for p in points],
                            color=color, marker=marker, ls=linestyle, markersize=size, lw=1.7,
                            markeredgewidth=1.2, markerfacecolor="none" if style_index else color,
                            label=rf"${symbol}={value:g}$")
            handles.insert(0, line)
        ax.set_title(title, fontsize=10.7, fontweight="semibold", loc="left", pad=6)
        ax.set(xlim=(-0.13, 4.13), ylim=(0.45, 0.96), xlabel="LCA level",
               xticks=range(5), yticks=[.5, .6, .7, .8, .9])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=3.2, width=.7)
        ax.grid(axis="y", color="#dce3e5", lw=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.1,
                  handlelength=2.4, borderaxespad=0.35, labelspacing=0.3)
    axes[0].set_ylabel("Mean held-out accuracy")
    for fmt in ["pdf", "png"]:
        fig.savefig(output / f"experiment_3.{fmt}", dpi=300, bbox_inches="tight",
                    pad_inches=.06, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE / "rerun")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = aggregate(args.records)
    rows.sort(key=lambda r: (r["initial_scale"], r["decay_alpha"], r["lca_level"]))
    with (args.output / "experiment_3_data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, args.output)


if __name__ == "__main__":
    main()
