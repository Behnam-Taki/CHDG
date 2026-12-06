"""Draw an editable vector version of the Figure 3 example from its topology."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

POSITIONS = {"Root":(334.5,39.0),"A":(150.0,226.5),"B":(519.0,226.5),
             "A1":(58.0,414.0),"A2":(242.5,414.0),"B1":(426.5,414.0),"B2":(611.0,414.0)}
EDGES = [("Root","A"),("Root","B"),("A","A1"),("A","A2"),("B","B1"),("B","B2")]
def draw(destination):
    fig=plt.figure(figsize=(669/72,452.25/72))
    ax=fig.add_axes([0,0,1,1],aspect="equal")
    ax.set(xlim=(0,669),ylim=(452.25,0))
    ax.axis("off")
    for parent,child in EDGES:
        x,y=POSITIONS[parent];u,v=POSITIONS[child]
        ax.plot((x,u),(y,v),color="black",linewidth=1,zorder=0)
    for label,(x,y) in POSITIONS.items():
        ax.add_patch(Circle((x,y),35.5,color="#3399ff" if label in ("A1","B2") else "#cccccc"))
        ax.text(x,y,label,ha="center",va="center",weight="bold",fontsize=16)
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination);plt.close(fig)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    draw(parser.parse_args().output)
