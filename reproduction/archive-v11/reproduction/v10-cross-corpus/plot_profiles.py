"""Plot the nine Experiment 5 profiles in one panel with the intact LCA coordinates."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

STYLES = {
    "wos": ("WoS", "#3e7091", "^", "-", 5.2, "white"),
    "htc_area": ("HTC-GEN area", "#a34f44", "s", "-", 7.2, "none"),
    "htc_augmented": ("HTC-GEN augmented", "#8b5284", "o", "--", 3.3, "#8b5284"),
    "amazon": ("Amazon Reviews", "#9a721b", "P", "--", 5.6, "white"),
    "dbpedia": ("DBpedia", "#6c767f", "_", ":", 10.0, "none"),
    "scihtc_depth4": ("SciHTC", "#11181c", "v", "-.", 5.0, "white"),
    "semantic": ("CHDG default 42", "#116180", "o", "-", 6.9, "none"),
    "semantic_43": ("CHDG default 43", "#ad4a1f", "s", (0,(3.3,1.9)), 4.5, "none"),
    "semantic_A": ("CHDG configuration A", "#007e68", "d", (0,(1.1,1.45)), 2.8, "#007e68"),
}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with args.profiles.open() as f:
        all_rows=list(csv.DictReader(f))
    assert set(r["condition"] for r in all_rows)==set(STYLES)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.65,"axes.edgecolor":"#687379","pdf.fonttype":42})
    fig,ax=plt.subplots(figsize=(7,3.0))
    fig.subplots_adjust(left=.086,right=.696,bottom=.173,top=.96)
    handles=[]
    for i,(condition,(label,colour,marker,style,size,face)) in enumerate(STYLES.items()):
        rows=sorted((r for r in all_rows if r["condition"]==condition),key=lambda r:int(r["lca_level"]))
        depth=int(rows[0]["path_depth"])
        levels=[int(r["lca_level"]) for r in rows]
        assert levels==list(range(depth+1))
        ys=[float(r["mean_accuracy"]) for r in rows]
        line=dict(color=colour,linestyle=style,linewidth=1.6 if condition.startswith("semantic") else 1.2)
        mk=dict(color=colour,marker=marker,markersize=size,markerfacecolor=face,markeredgewidth=1.0)
        ax.plot(levels,ys,**line,zorder=2+i/15)
        ax.plot(levels,ys,ls="none",**mk,zorder=4+i/15)
        handles.append(Line2D([],[],label=label,**line,marker=marker,markersize=size,
                              markerfacecolor=face,markeredgewidth=1.0))
    ax.grid(axis="y",color="#e1e5e7",lw=.55)
    ax.set_axisbelow(True)
    ax.axhline(.5,color="#737e83",linestyle=(0,(3,2.5)),linewidth=.85)
    ax.set(xlim=(-.08,4.08),ylim=(.452,1.033),xticks=range(5),yticks=[.5,.6,.7,.8,.9,1],
           xlabel="LCA level",ylabel="Mean pairwise accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.tick_params(length=3,width=.6,pad=3)
    ax.legend(handles=handles,loc="center left",bbox_to_anchor=(1.005,.5),frameon=False,
              fontsize=8.0,handlelength=2.4,labelspacing=.55,borderaxespad=.28)
    fig.savefig(args.output,bbox_inches="tight",pad_inches=.045)
    plt.close(fig)
if __name__=="__main__":
    main()
