"""Rebuild the two panels of Figure 10 from the per-pair and pooled results."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

folder = Path(__file__).resolve().parent
summary = pd.read_csv(folder / "policy_summary.csv")
tasks = pd.read_csv(folder / "policy_per_pair.csv")
real = tasks[(tasks.corpus == "scihtc") & (tasks.target_coverage == .75)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.2), layout="constrained")
left, right = axes
styles = [("default42","Default 42","#31588a","o"),("default43","Default 43","#93501d","s"),
          ("cfgA","Configuration A","#13766d","^"),("scihtc","SciHTC","#643c80","D")]
for corpus,label,colour,marker in styles:
    block = summary[summary.corpus == corpus].sort_values("target_coverage")
    left.plot(100 * block.coverage, 100 * block.accuracy_among_automatic, color=colour,
              marker=marker, label=label, linewidth=1.4, markersize=3.6)
    main = block[block.target_coverage == .75]
    left.scatter(100 * main.coverage,100 * main.accuracy_among_automatic, s=49,
                 marker=marker,facecolors="none",edgecolors=colour,zorder=4,linewidths=.85)
left.set(xlim=(54,99),ylim=(62,96),xlabel="Decisions accepted (%)",
         ylabel="Accuracy on accepted decisions (%)")
left.legend(frameon=False,ncol=2,loc="lower left",fontsize=7,handlelength=1.2,columnspacing=.8)
left.set_title("(a) Coverage and accuracy",loc="left",fontsize=9.5)
left.grid(axis="y",color="#dddddd",linewidth=.55)
expected = 100 * real.expected_random_errors / real.n
observed = 100 * real.residual_errors / real.n
high = max(expected.max(),observed.max()) + 1
right.plot([0,high],[0,high],ls="--",lw=1,color="#666666",zorder=1)
right.scatter(expected,observed,s=15,alpha=.65,color="#643c80",linewidths=.25,edgecolors="white")
right.set(xlabel="Expected errors with random referral",ylabel="Errors with threshold referral",
          xlim=(-.7,high),ylim=(-.7,high),aspect="equal")
right.xaxis.set_major_locator(MaxNLocator(5,integer=True));right.yaxis.set_major_locator(MaxNLocator(5,integer=True))
right.set_title("(b) SciHTC errors per 100 decisions",loc="left",fontsize=9.5)
fig.savefig(folder / "selective_decision_v2.pdf", bbox_inches="tight")
