"""Plot corpus profiles after verifying levels and averaging held-out fold scores."""
import csv
import gzip
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
# Symbols differ in shape and size so that the near-coincident HTC-GEN
# means can be read at their true coordinates. All markers are drawn after
# the curves. Open markers leave the other observations visible.
STYLES = {
    # condition       label                  colour     marker  line            size  face
    "wos":           ("WoS",                  "#12679A", "^",    "-",              6.0, "white"),
    "htc_area":      ("HTC-GEN area",         "#A34127", "s",    "-",              8.0, "none"),
    "htc_augmented": ("HTC-GEN augmented",    "#78518E", "o",    (0, (3, 2.2)),    3.3, "#78518E"),
    "amazon":        ("Amazon Reviews",       "#956821", "P",    (0, (4, 2)),      6.2, "white"),
    "dbpedia":       ("DBpedia",              "#617380", "_",    (0, (1.2, 2)),   11.0, "none"),
    "scihtc_depth4": ("SciHTC",               "#008575", "v",    (0, (5, 2, 1, 2)),6.0, "white"),
    "semantic":      ("CHDG-Text"           , "#242C4B", "D",    "-",              5.0, "#242C4B"),
}


def load_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_tasks():
    with gzip.open(HERE / "corpus_task_folds.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def collect_profiles(records):
    grouped = defaultdict(list)
    unique_tasks = set()
    for r in records:
        corpus = r["condition"]
        a, b = json.loads(r["path_a"]), json.loads(r["path_b"])
        depth = len(a)
        assert depth == len(b)
        level = next((depth-j for j,(x,y) in enumerate(zip(a,b)) if x!=y), 0)
        assert level == int(r["level"])
        assert int(r["n_a"]) == int(r["n_b"]) == (50 if level else 25)
        folds = [float(r[f"fold_{k}_accuracy"]) for k in range(1,6)]
        assert all(0 <= v <= 1 for v in folds)
        accuracy = mean(folds)
        assert isclose(accuracy, float(r["mean_accuracy"]), abs_tol=2e-15, rel_tol=0)
        key = (corpus, r["pair_id"])
        assert key not in unique_tasks
        unique_tasks.add(key)
        grouped[corpus, depth, level].append(accuracy)
    profiles = []
    for corpus in STYLES:
        for (condition, depth, level), scores in sorted(grouped.items()):
            if condition == corpus:
                profiles.append(dict(condition=condition, path_depth=depth, lca_level=level,
                                     n_tasks=len(scores), mean_accuracy=mean(scores),
                                     sample_sd_across_tasks=stdev(scores)))
    assert len(profiles) == 27 and sum(r["n_tasks"] for r in profiles) == len(records) == 3218
    return profiles


def draw(rows):
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9.5,
        "axes.linewidth": 0.65, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#6D767A", "axes.labelcolor": "#24333A",
        "xtick.color": "#33454F", "ytick.color": "#33454F",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(7.05, 2.85))
    fig.subplots_adjust(left=0.106, bottom=0.21, top=0.96, right=0.747)
    handles = []
    for i, (corpus, style) in enumerate(STYLES.items()):
        label, colour, marker, dash, size, face = style
        profile = [r for r in rows if r["condition"] == corpus]
        levels = [r["lca_level"] for r in profile]
        depths = {r["path_depth"] for r in profile}
        assert len(depths) == 1 and levels == list(range(depths.pop() + 1))
        values = [r["mean_accuracy"] for r in profile]
        line_width = 1.7 if corpus == "semantic" else 1.35
        line = dict(color=colour, linewidth=line_width, linestyle=dash)
        markers = dict(marker=marker, markersize=size, markerfacecolor=face,
                       markeredgecolor=colour, markeredgewidth=1.25)
        ax.plot(levels, values, **line, zorder=2+i/20)
        # Draw small near-ceiling points last, inside their larger hollow neighbours.
        z = {"htc_area": 6, "htc_augmented": 7, "dbpedia": 5}.get(corpus, 4+i/20)
        ax.plot(levels, values, linestyle="none", **markers, zorder=z)
        handles.append(Line2D([], [], label=label, **line, **markers))
    ax.set(xlim=(-0.075, 4.075), ylim=(0.465, 1.025), xticks=range(5),
           yticks=[0.5,0.6,0.7,0.8,0.9,1], xlabel="LCA level",
           ylabel="Mean pairwise accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE4E6", linewidth=0.55)
    ax.axhline(0.5, color="#838F94", linestyle=(0,(3.5,3)), linewidth=0.85, zorder=1)
    ax.tick_params(length=3, width=0.65, pad=3)
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.53),
              frameon=False, fontsize=8.1, handlelength=2.65, labelspacing=0.64,
              handletextpad=0.65, borderaxespad=0.2)
    for ext in ["pdf", "png"]:
        fig.savefig(HERE / f"corpus_separability.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.055, facecolor="white")
    plt.close(fig)


def main():
    rows = collect_profiles(read_tasks())
    summaries = {(r["condition"],int(r["level"])): r for r in load_table(HERE / "recorded_summaries.csv")}
    assert len(rows) == len(summaries)
    for r in rows:
        stored = summaries[r["condition"],r["lca_level"]]
        assert r["n_tasks"] == int(stored["pairs"])
        assert isclose(r["mean_accuracy"], float(stored["mean_accuracy"]), rel_tol=0, abs_tol=2e-15)
        assert isclose(r["sample_sd_across_tasks"], float(stored["sd_across_pairs"]), rel_tol=0, abs_tol=2e-15)
    with (HERE/"corpus_separability.csv").open("w", newline="",encoding="utf-8") as target:
        w = csv.DictWriter(target, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    draw(rows)
    print(f"Validated {len(rows)} means over {sum(r['n_tasks'] for r in rows)} five-fold tasks.")


if __name__ == "__main__":
    main()
