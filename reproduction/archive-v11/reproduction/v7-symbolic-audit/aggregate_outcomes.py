"""Recreate Experiment 1 across all eight archived trees from the per-task scores."""
import json
from itertools import combinations_with_replacement, product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
OUTCOMES = REPRO / "outputs" / "r18ae" / "results"
LEVELS = range(5)


def lca_level(first, second):
    a, b = first.split(".")[1:], second.split(".")[1:]
    assert len(a) == len(b) == 4
    return next((4 - index for index, (s, t) in enumerate(zip(a, b)) if s != t), 0)


def one_tree(mid):
    base = OUTCOMES / str(mid)
    model = json.loads((base / "state.json").read_text())
    labels = sorted(model["evaluated_leaves"])
    assert len(labels) == 16 and model["model_id"] == mid
    reconstruction = pd.read_csv(base / "ae_pairs.csv")
    classification = pd.read_csv(base / "classification_pairs.csv")
    assert (reconstruction.model_id == mid).all() and (classification.model_id == mid).all()
    assert len(reconstruction) == 256 and len(classification) == 136
    assert set(zip(reconstruction.source_path, reconstruction.target_path)) == set(product(labels, repeat=2))
    assert set(zip(classification.a, classification.b)) == set(combinations_with_replacement(labels, 2))
    assert (reconstruction.n_target_docs == 100).all() and (reconstruction.n_source_docs == 100).all()
    assert np.isfinite(reconstruction.reconstruction_mse).all() and (reconstruction.reconstruction_mse > 0).all()
    assert (classification.test_n == 40).all()
    assert np.allclose(classification.accuracy, classification.correct / classification.test_n)
    assert all(row.lca_level == lca_level(row.source_path, row.target_path)
               for row in reconstruction.itertuples())
    assert all(row.lca_level == lca_level(row.a, row.b) for row in classification.itertuples())
    recon = reconstruction.groupby("lca_level").reconstruction_mse
    acc = classification.groupby("lca_level").accuracy
    assert recon.size().tolist() == [16, 16, 32, 64, 128] and acc.size().tolist() == [16, 8, 16, 32, 64]
    return pd.DataFrame({"model_id":mid, "median_mse":recon.median(), "accuracy":acc.mean()}).reset_index()


def plot(trees, means):
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42, "ps.fonttype":42,
        "axes.spines.top":False, "axes.spines.right":False, "axes.axisbelow":True,
        "axes.edgecolor":"#6C787B", "axes.labelcolor":"#18282D", "axes.titlecolor":"#18282D",
        "xtick.color":"#18282D", "ytick.color":"#18282D", "legend.frameon":False,
    })
    fig, (left,right) = plt.subplots(1,2,figsize=(7.1,3.02))
    fig.subplots_adjust(left=.092,right=.981,top=.85,bottom=.22,wspace=.40)
    single, avg = "#9AA9AF", "#075477"
    for ax,y,title in [(left,"median_mse","(a)  Reconstruction"),(right,"accuracy","(b)  Classification")]:
        for _, series in trees.groupby("model_id"):
            ax.plot(series.lca_level,series[y], lw=.91, alpha=.78, color=single, zorder=2)
        ax.plot(means.index,means[y], color=avg, marker="o",ms=4.5, mew=.55,mec="white",lw=2.0,zorder=3)
        ax.set(xlim=(-.11,4.12),xticks=list(LEVELS),xlabel="LCA level")
        ax.set_title(title,loc="left",fontweight="bold",fontsize=10.4,pad=6)
        ax.grid(axis="y",color="#E1E5E7",lw=.65)
        ax.tick_params(length=3,width=.65,pad=4)
    left.set_yscale("log")
    left.set(ylim=(.66,200),ylabel="Median target MSE")
    left.set_yticks([1,3,10,30,100],labels=["1","3","10","30","100"])
    left.yaxis.set_minor_formatter(NullFormatter())
    left.tick_params(which="minor",length=0)
    right.set(ylim=(.43,1.02),yticks=[.5,.6,.7,.8,.9,1],ylabel="Held-out accuracy")
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.axhline(.5,ls=":",lw=.8,color="#5E6C73",zorder=1)
    handles = [Line2D([0],[0],lw=1.2,color=single,label="Individual tree"),
               Line2D([0],[0],lw=2,marker="o",ms=4,color=avg,label="Eight-tree mean")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.515,-.01),ncol=2,fontsize=8,
               handlelength=2.5,columnspacing=2)
    dest = REPRO.parent / "figures" / "exp1_all_eight.pdf"
    fig.savefig(dest,bbox_inches="tight",pad_inches=.025)
    plt.close(fig)


def main():
    screen = REPRO / "outputs" / "rev14_screen" / "protocol.json"
    model_ids = json.loads(screen.read_text())["models"]
    data = pd.concat([one_tree(mid) for mid in model_ids],ignore_index=True)
    display = data.groupby("lca_level")[["median_mse","accuracy"]].mean()
    data.to_csv(HERE / "profiles_by_tree.csv",index=False)
    summary = data.groupby("lca_level")[["median_mse","accuracy"]].agg(["mean","median","min","max"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(HERE / "profiles_all_eight.csv")
    print(summary.to_string())
    # Independent comparison to the previously archived eight profiles.
    archive = pd.read_csv(REPRO / "outputs" / "r18exp1" / "evidence" / "screen_profiles.csv").set_index("model_id")
    for row in data.itertuples():
        assert np.isclose(archive.loc[row.model_id, f"mse_level_{row.lca_level}"], row.median_mse)
        assert np.isclose(archive.loc[row.model_id, f"accuracy_level_{row.lca_level}"], row.accuracy)
    plot(data,display)


if __name__ == "__main__":
    main()
