#!/usr/bin/env python3
"""Supporting 600-dpi graphics from immutable baseline data, zero model calls."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from ase.io import read
SRC=Path(__file__).resolve().parents[2]/"data/benchmarks"
OUT=Path(__file__).resolve().parents[2]/"generated-figures"
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,"font.weight":"bold",
                     "axes.titleweight":"bold","axes.labelweight":"bold",
                     "pdf.fonttype":42,"ps.fonttype":42})
def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),bbox_inches="tight",pad_inches=.15)
    fig.savefig(OUT/(name+".png"),dpi=600,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)
    print("SAVED",name)
from revise_visuals_v2 import figs1
figs1()
base=SRC/"Li_graphene_C1800"/"runs"/"budget_n9_c0_s17"
nodes=list(csv.DictReader((base/"selected_profile.csv").open()))
mid=list(csv.DictReader((base/"midpoint_profile.csv").open()))
xn=np.array([float(r["lambda"]) for r in nodes]);en=np.array([float(r["delta_E_eV"]) for r in nodes])
xm=np.array([(float(r["segment"])+float(r["frac"]))/8 for r in mid])
em=np.array([float(r["relative_energy_eV"]) for r in mid])
fig,ax=plt.subplots(figsize=(8.2,4.5))
ax.plot(xn,en,marker="o",ms=7,color="#0A5E97",lw=2,label="9 selected reference nodes")
ax.scatter(xm,em,marker="D",s=70,color="#C76F2C",zorder=4,label="8 independently checked midpoints")
for xx,yy in zip(xm,em):
    if yy>max(en):
        ax.annotate(f"{yy:.3f} eV",(xx,yy),xytext=(9,14),textcoords="offset points",
                    fontsize=10,color="#A24E20",weight="bold")
ax.set_xlabel("Normalized reaction progress")
ax.set_ylabel("Relative MACE path energy (eV)")
ax.set_title("Hidden energy between sampled nodes: Li passage through rigid graphene")
ax.set_ylim(bottom=-.5);ax.grid(alpha=.2)
ax.legend(frameon=False,loc="upper left",fontsize=10)
save(fig,"figS2_midpoint_guard")
