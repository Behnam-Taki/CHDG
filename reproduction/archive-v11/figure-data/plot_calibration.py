"""Draw Figure 7 from all 105 parameter-tree construction trials."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
grid = pd.read_csv(HERE / "figure_7_grid.csv")
assert len(grid) == 105
assert not grid.duplicated(["root_scale", "decay", "seed"]).any()
assert set(grid.seed) == {42, 43, 44, 45, 46}
decays = sorted(grid.decay.unique())
scales = sorted(grid.root_scale.unique())
exported = grid.loc[grid.status.eq("built")].copy()
exported["accepted"] = exported.passed.eq(True)
valid = exported.loc[exported.accepted]
assert len(valid) == 80 and len(exported) == 90
assert len(grid.loc[grid.root_scale.eq(0.7) & grid.status.eq("FAILED")]) == 15
assert set(exported.root_scale.unique()) == set(scales[:-1])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.2, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.65, "xtick.labelsize": 8.3, "ytick.labelsize": 8.3,
    "legend.fontsize": 8.0, "axes.labelsize": 9.0,
})
fig = plt.figure(figsize=(6.5, 3.86))
layout = fig.add_gridspec(2, 2, height_ratios=[0.66, 1.18], hspace=0.85,
                          wspace=0.26, left=0.082, right=0.985, top=0.916, bottom=0.126)

def panel_title(ax, label):
    ax.set_title(label, loc="left", fontsize=10, pad=6, fontweight="medium")

ax = fig.add_subplot(layout[0, :])
counts = exported.groupby(["decay", "root_scale"]).accepted.agg(["sum", "size"])
assert (counts["size"] == 5).all() and set(counts["sum"]) == {0, 5}
n_passed = counts["sum"].unstack().loc[decays, scales[:-1]].to_numpy()
ax.imshow(n_passed, aspect="auto", cmap=ListedColormap(["#ebc598", "#d6e9e5"]), vmin=0, vmax=5)
ax.set_xticks(range(len(scales)-1), [f"{scale:.2f}" for scale in scales[:-1]])
ax.set_yticks(range(len(decays)), [f"{decay:g}" for decay in decays])
for i, j in np.ndindex(n_passed.shape):
    ax.text(j, i, "5 passed" if n_passed[i,j] else "5 failed",
            ha="center", va="center", fontsize=8.0, color="#183232")
ax.set_xticks(np.arange(0.5, len(scales)-1.5), minor=True)
ax.set_yticks(np.arange(0.5, len(decays)-.5), minor=True)
ax.grid(which="minor", color="white", lw=1)
ax.tick_params(which="both", length=0)
ax.set_xlabel("Initial edge scale", labelpad=2)
for spine in ax.spines.values():
    spine.set_visible(False)
panel_title(ax, "(a) Validation by decay factor (rows) and initial edge scale")

ax = fig.add_subplot(layout[1, 0])
for depth, label, colour, marker in [(3, "Siblings", "#b35622", "^"),
                                     (2, "First cousins", "#1c70ab", "o")]:
    scale = valid.root_scale / valid.decay**depth
    distance = valid[f"theta_lca{depth}"]
    slope = (distance/scale).mean()
    ax.scatter(scale, distance, s=12, c=colour, marker=marker,
               alpha=0.75, linewidths=0, label=label, zorder=3)
    xx = np.array([0., scale.max()*1.02])
    for factor, style, width in [(1, "-", 1.2), (0.9, ":", 0.9), (1.1, ":", 0.9)]:
        ax.plot(xx, slope*factor*xx, color=colour, ls=style, lw=width)
panel_title(ax, "(b) Mean leaf-pair distance")
ax.set_xlabel("Edge scale at the split")
ax.set_xlim(0.,0.187)
ax.set_ylim(0.,0.318)
ax.set_xticks([0.,0.05,0.10,0.15], ["0", "0.05", "0.10", "0.15"])
ax.set_yticks([0.,0.1,0.2,0.3], ["0", "0.1", "0.2", "0.3"])
ax.grid(axis="y", alpha=0.22)
ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderpad=0.2, labelspacing=0.25)

ax = fig.add_subplot(layout[1, 1])
for decay, colour, marker in [(1.5,"#26384c","s"), (2,"#297a70","o"), (3,"#a86729","^")]:
    subset = valid.loc[valid.decay.eq(decay)].groupby("root_scale").theta_lca0.agg(["mean","std","size"])
    assert subset["size"].eq(5).all()
    ax.errorbar(subset.index, subset["mean"], yerr=subset["std"], color=colour,
                marker=marker, markersize=3.1, capsize=2.2, linewidth=1.1, label=f"Decay {decay:g}")
panel_title(ax, "(c) Mean cross-root distance")
ax.set_xlabel("Initial edge scale")
ax.set_xlim(.12,.63)
ax.set_ylim(.17,.61)
ax.set_xticks([0.15,0.30,0.45,0.60], ["0.15", "0.30", "0.45", "0.60"])
ax.set_yticks([.2,.3,.4,.5,.6])
ax.grid(axis="y", alpha=0.22)
ax.legend(loc="upper left", frameon=False, handlelength=1.5, borderpad=0.15, labelspacing=0.2)
fig.savefig(HERE.parent/"figures/semantic_calibration.pdf", metadata={"Title": "Calibration of parameter distances", "Creator": "Matplotlib"})
plt.close(fig)
