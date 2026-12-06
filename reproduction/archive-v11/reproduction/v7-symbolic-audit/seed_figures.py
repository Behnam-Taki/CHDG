"""Show the three measured seed-specific outcomes in Experiments 2 and 3."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent / "outputs"
FIGURES = HERE.parents[1] / "figures"
sys.path.extend([str(OUTPUTS / "r16_exp2"), str(OUTPUTS / "r16_exp3")])
from plot_taxonomy import verify, PANELS
from plot_experiment_3 import aggregate


def style(ax, levels):
    ax.set(xlabel="LCA level",xticks=list(levels),xlim=(min(levels)-.17,max(levels)+.17),ylim=(.40,1.035),
           yticks=[.4,.5,.6,.7,.8,.9,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.tick_params(length=3,width=.65,pad=3.1)
    ax.grid(axis="y",color="#DCE3E5",linewidth=.6)
    ax.spines[["top","right"]].set_visible(False)
    ax.axhline(.5,ls=":",color="#6B7880",lw=.85)


def topology():
    summaries, individual, audit = verify(OUTPUTS / "r16_exp2")
    assert audit["tree_task_count"] == 384
    means, trees = map(pd.DataFrame,(summaries, individual))
    fig, panels = plt.subplots(2,2,figsize=(7.12,4.6),layout="constrained",sharey=True)
    for ax,(key,name,color,letter) in zip(panels.flat,PANELS):
        group = trees[trees.corpus == key]
        mean = means[means.corpus == key].sort_values("lca_level")
        assert group.tree_seed.nunique() == 3
        assert np.allclose(group.groupby("lca_level").mean_held_out_accuracy.mean(),mean.mean_held_out_accuracy)
        for _, trace in group.groupby("tree_seed"):
            trace = trace.sort_values("lca_level")
            ax.plot(trace.lca_level,trace.mean_held_out_accuracy,color="#A3AEB4",lw=.85)
        ax.plot(mean.lca_level,mean.mean_held_out_accuracy,color=color,marker="o",lw=1.85,
                ms=4.5,markerfacecolor="white",markeredgewidth=1.3)
        ax.set_title(f"{letter}  {name}",loc="left",fontsize=10,fontweight="semibold",pad=5)
        style(ax, mean.lca_level)
    for ax in panels[:,0]: ax.set_ylabel("Held-out accuracy")
    fig.savefig(FIGURES/"exp2_three_seeds.pdf",bbox_inches="tight",pad_inches=.035)
    plt.close(fig)


def sensitivity():
    df = pd.DataFrame(aggregate(OUTPUTS/"r16_exp3"/"rerun"))
    seed_columns = [f"accuracy_seed_{s}" for s in (91001,91002,91003)]
    assert np.allclose(df[seed_columns].mean(axis=1),df.mean_accuracy)
    fig,axes=plt.subplots(1,2,figsize=(7.8,3.16),sharey=True,layout="constrained")
    styles = [("#176983","o","-"),("#A44826","s","--"),("#6D558C","^","-.")]
    panels = [(r"(a)  Decay factor at $d_0=2$","decay_alpha",[3,4,5],"initial_scale",2,r"\alpha",[0,1,2]),
              (r"(b)  Initial scale at $\alpha=3$","initial_scale",[.125,.5,2],"decay_alpha",3,r"d_0",[2,1,0])]
    for ax,(title,var,values,const,fixed,symbol,palette) in zip(axes,panels):
        for value, index in zip(values,palette):
            group=df[(df[var]==value) & (df[const]==fixed)].sort_values("lca_level")
            x=group.lca_level.to_numpy() + (index-1)*.085
            ticks=group[seed_columns].to_numpy()
            color,marker,ls=styles[index]
            ax.vlines(x,ticks.min(axis=1),ticks.max(axis=1),colors=color,alpha=.57,linewidth=.8)
            for idx in range(3):
                ax.scatter(x,ticks[:,idx],marker="_",s=15,lw=.85,color=color,alpha=.85,zorder=2)
            ax.plot(x,group.mean_accuracy,color=color,linewidth=1.55,linestyle=ls,marker=marker,ms=4.35,
                    markeredgewidth=.95,markerfacecolor="white",label=rf"${symbol}={value:g}$",zorder=3)
        style(ax,range(5))
        ax.set_title(title,loc="left",fontsize=10,fontweight="semibold",pad=5)
        ax.legend(fontsize=8.5,loc="upper left",handlelength=2.2,frameon=False,labelspacing=.24)
    axes[0].set_ylabel("Held-out accuracy")
    fig.savefig(FIGURES/"exp3_three_seeds.pdf",bbox_inches="tight",pad_inches=.035)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"ps.fonttype":42,
                         "axes.axisbelow":True,"axes.edgecolor":"#65757B","axes.labelcolor":"#20343B",
                         "xtick.color":"#20343B","ytick.color":"#20343B"})
    topology()
    sensitivity()
