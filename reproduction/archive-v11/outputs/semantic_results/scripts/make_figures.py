"""Regenerate publication figures from the accompanying numeric source tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

grid = pd.read_csv(DATA / "t1_grid.csv")
valid = grid.loc[grid["passed"].astype(str).str.lower().eq("true")].copy()
assert len(grid) == 105 and len(valid) == 80
# The final column has one outcome across all decays. Report all 15 trials in a
# single note, and display the six scales at which trees were actually exported.
decays = sorted(grid.decay.unique())
last_scale = grid.root_scale.max()
last_trials = grid.loc[grid.root_scale.eq(last_scale)]
assert last_scale == 0.70 and len(last_trials) == 15
assert last_trials.status.eq("FAILED").all() and last_trials.passed.isna().all()
assert last_trials.groupby("decay").seed.nunique().eq(5).all()
roots = sorted(grid.loc[grid.root_scale.lt(last_scale), "root_scale"].unique())
status = np.empty((len(decays), len(roots)), int)
for row, decay in enumerate(decays):
    for col, root in enumerate(roots):
        trials = grid.loc[grid.root_scale.eq(root) & grid.decay.eq(decay)]
        assert len(trials) == 5 and trials.seed.nunique() == 5 and trials.status.eq("built").all()
        assert trials.passed.notna().all()
        passed = trials.passed.astype(str).str.lower().eq("true").sum()
        assert passed in (0, 5)
        status[row, col] = 0 if passed == 5 else 1

fig = plt.figure(figsize=(7.2, 5.25), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=(0.83, 1.15))
ax = fig.add_subplot(gs[0, :])
palette = ["#397C6C", "#E3B15F"]
ax.imshow(status, aspect="auto", cmap=ListedColormap(palette),
          norm=BoundaryNorm([-0.5, 0.5, 1.5], 2))
ax.set_xticks(range(len(roots)), [f"{v:g}" for v in roots])
ax.set_yticks(range(len(decays)), [f"{v:g}" for v in decays])
ax.set_xlabel(r"Initial edge scale $d_0$" + "\n" +
              r"At $d_0=0.70$, none of the 15 trials yielded an exported tree (five per decay).")
ax.set_ylabel(r"Decay $\alpha$")
ax.set_title("(a) Tree validation across five seeds per setting", loc="left", pad=7)
for row in range(len(decays)):
    for col in range(len(roots)):
        valid_cell = status[row, col] == 0
        ax.text(col, row, "5 passed" if valid_cell else "5 failed",
                ha="center", va="center", color="white" if valid_cell else "#30291F",
                fontsize=7.7)
ax.set_xticks(np.arange(-0.5, len(roots), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(decays), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", bottom=False, left=False)

ax = fig.add_subplot(gs[1, 0])
for a, label, color, marker in [
    (2, r"$h=2$: cousins", "#0072B2", "o"),
    (3, r"$h=1$: siblings", "#D55E00", "^"),
]:
    x = valid.root_scale / valid.decay**a
    y = valid[f"theta_lca{a}"]
    ratio = float((y / x).mean())
    ax.scatter(x, y, s=13, color=color, marker=marker, alpha=0.65,
               edgecolors="none", label=label, zorder=3)
    xx = np.linspace(0, x.max() * 1.03, 100)
    ax.plot(xx, ratio * xx, color=color, linewidth=1.3)
    ax.plot(xx, 0.9 * ratio * xx, color=color, linewidth=0.7, linestyle=":")
    ax.plot(xx, 1.1 * ratio * xx, color=color, linewidth=0.7, linestyle=":")
ax.set_title("(b) Fine-level calibration (80 valid trees)", loc="left", pad=8)
ax.set_xlabel(r"Splitting-edge scale $d_a=d_0/\alpha^a$")
ax.set_ylabel(r"Mean leaf-pair parameter distance $\bar{\delta}_a$")
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.legend(frameon=False, loc="upper left")
ax.grid(alpha=0.2, linewidth=0.6)

ax = fig.add_subplot(gs[1, 1])
for decay, color, marker in [(1.5, "#009E73", "o"), (2, "#0072B2", "s"), (3, "#D55E00", "^")]:
    g = valid.loc[valid.decay == decay].groupby("root_scale").theta_lca0.agg(["mean", "std"])
    ax.errorbar(g.index, g["mean"], yerr=g["std"], marker=marker, markersize=3.2,
                color=color, linewidth=1.1, elinewidth=0.8, capsize=2,
                label=rf"$\alpha={decay:g}$")
ax.set_title("(c) Cross-root response at fixed decay", loc="left", pad=8)
ax.set_xlabel(r"Initial edge scale $d_0$")
ax.set_ylabel(r"Mean cross-root parameter distance $\bar{\delta}_0$")
ax.set_xlim(0.12, 0.63)
ax.set_ylim(0.17, 0.61)
ax.grid(alpha=0.2, linewidth=0.6)
ax.legend(frameon=False, loc="upper left")
fig.savefig(FIG / "semantic_calibration.pdf", bbox_inches="tight")
fig.savefig(FIG / "semantic_calibration.png", dpi=220, bbox_inches="tight")
plt.close(fig)

pairs = pd.read_csv(DATA / "leaf_pair_geometry.csv")
assert len(pairs) == 120
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True, layout="constrained")
colours = {1: "#0072B2", 2: "#009E73", 3: "#E69F00", 4: "#D55E00"}
markers = {1: "o", 2: "s", 3: "^", 4: "D"}
labels = {1: r"$h=1$ (siblings)", 2: r"$h=2$", 3: r"$h=3$", 4: r"$h=4$ (root split)"}
for ax, col, title in zip(
    axs, ["raw_cosine_mean", "centred_cosine_mean"],
    ["(a) Raw embeddings", "(b) Centred embeddings"]
):
    for h in range(1, 5):
        g = pairs.loc[pairs.paper_lca_h == h]
        ax.scatter(g.theta_distance, g[col], s=18, marker=markers[h],
                   color=colours[h], alpha=0.78, linewidths=0.25,
                   edgecolors="white", label=labels[h])
    rho = pairs.theta_distance.corr(pairs[col], method="spearman")
    ax.text(0.04, 0.96, rf"$\rho={rho:.3f}$", transform=ax.transAxes,
            va="top", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    ax.set_title(title, loc="left", pad=8)
    ax.set_xlabel(r"Parameter distance $\delta(\theta_u,\theta_v)$")
    ax.set_ylabel("Mean cross-leaf cosine distance")
    ax.grid(alpha=0.2, linewidth=0.6)
handles, labels_ = axs[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="outside lower center", ncol=4, frameon=False,
           handletextpad=0.4, columnspacing=1.1)
fig.savefig(FIG / "semantic_geometry.pdf", bbox_inches="tight")
fig.savefig(FIG / "semantic_geometry.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Created semantic_calibration and semantic_geometry as vector PDF and PNG.")
