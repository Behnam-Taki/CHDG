"""Draw Figure 10 from archived source predictions and official SciHTC predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE_COLOUR = "#275981"
TARGET_COLOUR = "#A04E22"


def coverage_at(scores, cutoffs):
    sorted_scores = np.sort(scores)
    return 1 - np.searchsorted(sorted_scores, cutoffs, side="left") / len(sorted_scores)


def confidence_bins(records):
    bins = np.minimum(np.floor(records.confidence.to_numpy() * 20).astype(int), 19)
    return records.assign(bin=bins).groupby("bin").agg(
        x=("confidence", "mean"), y=("correct", "mean"), support=("correct", "size")
    )


def main():
    source = pd.read_csv(HERE.parent / "decision-rule" / "policy_predictions.csv.gz",
                         float_precision="round_trip").query("corpus == 'default42'")
    target = pd.read_csv(HERE / "official_predictions.csv.gz",
                         float_precision="round_trip").query("split == 'test'")
    cutoffs = pd.read_csv(HERE / "official_thresholds.csv",
                          float_precision="round_trip").set_index("method")
    assert len(source) == 800 and len(target) == 3326
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.4,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 3.32))
    fig.subplots_adjust(left=.082, bottom=.234, right=.978, top=.895, wspace=.40)
    axis_ticks = np.arange(.5, 1.001, .1)

    left.axhline(.75, color="#969696", linewidth=.7, ls=":", zorder=1)
    right.plot([.5, 1], [.5, 1], color="#777777", linewidth=.8, ls="--", zorder=1)
    for data, colour, style, mark in [(source, SOURCE_COLOUR, "--", "o"),
                                        (target, TARGET_COLOUR, "-", "s")]:
        values = data.confidence.to_numpy()
        limits = np.unique(np.r_[.5, values, 1])
        left.step(limits, coverage_at(values, limits), where="pre",
                  color=colour, linewidth=1.45, linestyle=style, zorder=2)
        bins = confidence_bins(data)
        right.scatter(bins.x, bins.y, marker=mark, s=6 + .074*bins.support,
                      facecolors="white", edgecolors=colour, linewidths=1.15, zorder=3)

    for name, marker, label, location in [
            ("source42", "o", "Synthetic cutoff", (.615, .918)),
            ("target_dev", "s", "Local cutoff", (.665, .767))]:
        row = cutoffs.loc[name]
        y = coverage_at(target.confidence, row.threshold)
        assert abs(y - row.coverage) < 1e-12
        left.plot(row.threshold, y, marker=marker, markersize=5.1, zorder=4,
                  markerfacecolor="white", markeredgecolor="#191919", linestyle="none")
        left.annotate(f"{label} ({100*y:.1f}%)",
                      xy=(row.threshold, y), xytext=location,
                      fontsize=7.4, ha="left", va="center", zorder=5,
                      arrowprops={"arrowstyle":"-", "color":"#555555", "lw":.65,
                                  "shrinkA":1.3, "shrinkB":3})

    left.set(xlim=(.49, 1.0), ylim=(-.015, 1.032), xticks=axis_ticks,
             yticks=np.arange(0, 1.001, .25), xlabel="Confidence cutoff",
             ylabel="Decisions accepted")
    left.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    right.set(xlim=(.49,1.01), ylim=(.48,1.035), xticks=axis_ticks,
              yticks=axis_ticks, xlabel="Mean confidence within bin",
              ylabel="Observed accuracy")
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    left.set_title("(a) Coverage", loc="left", fontsize=10)
    right.set_title("(b) Confidence and accuracy", loc="left", fontsize=10)
    for ax in (left, right):
        ax.tick_params(axis="both", length=3)
    handles = [Line2D([0],[0],color=SOURCE_COLOUR,ls="--",marker="o",mfc="white",markersize=4.5,
                      label="CHDG-Text (seed 42, 800 texts)"),
               Line2D([0],[0],color=TARGET_COLOUR,ls="-",marker="s",mfc="white",markersize=4.5,
                      label="SciHTC official test (3,326 papers)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.015),
               ncol=2, frameon=False, handlelength=2.3, columnspacing=2.2, fontsize=8)
    output = HERE.parents[1] / "figures" / "coverage_reliability.pdf"
    fig.savefig(output, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


if __name__ == "__main__":
    main()
