#!/usr/bin/env python3
"""Generate publication-quality 600-dpi PNG + vector PDF from archived REAL runs.
No MLIP inference is performed. All values are read from immutable JSON/XYZ/CSV.
"""
from pathlib import Path
import csv,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from ase.io import read

DEST=Path(__file__).resolve().parents[2]/"generated-figures"
SOURCE=Path(__file__).resolve().parents[2]/"data/benchmarks"
DEST.mkdir(parents=True,exist_ok=True)
BLUE="#0A5E97"; TEAL="#007C78"; ORANGE="#C76F2C"; GRAY="#69737D"; DARK="#152C3C"; PALE="#E9EFF3"
plt.rcParams.update({
 "font.family":"DejaVu Sans","font.size":12,"font.weight":"bold",
 "axes.titlesize":14,"axes.titleweight":"bold",
 "axes.labelsize":12,"axes.labelweight":"bold",
 "xtick.labelsize":10.5,"ytick.labelsize":10.5,
 "axes.linewidth":1.2,"savefig.facecolor":"white",
 "pdf.fonttype":42,"ps.fonttype":42
})
def save(fig,name):
    fig.savefig(DEST/(name+".pdf"),bbox_inches="tight",pad_inches=.13)
    fig.savefig(DEST/(name+".png"),dpi=600,bbox_inches="tight",pad_inches=.13)
    plt.close(fig)
    p=DEST/(name+".png")
    assert p.stat().st_size>50000
    print("FIGURE",name,"600_dpi",p.stat().st_size,flush=True)
def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y",color="#C7D1D7",linewidth=.75,alpha=.5)
    ax.set_axisbelow(True)
def dataset(case,run):
    base=SOURCE/case/"runs"/run
    return json.loads((base/"results_summary.json").read_text()),list(csv.DictReader((base/"selected_profile.csv").open()))
def profile(case,run):
    d,rows=dataset(case,run)
    return np.array([float(r["lambda"]) for r in rows]),np.array([float(r["delta_E_eV"]) for r in rows])
def label(ax,name):
    ax.text(-.06,1.06,name,transform=ax.transAxes,color=DARK,fontsize=17,fontweight="bold",va="top")
# Fig2 profiles: no TS/NEB-overclaim
fig,axs=plt.subplots(1,2,figsize=(11.2,4.4),constrained_layout=True)
cases=[
 ("Li diffusion on graphene · 51 atoms","Li_diffusion_C50",
  [("Linear, 17 calls","budget_n9_c0_s17",GRAY,"--","o"),
   ("Screened, 31 calls","budget_n9_c2_s17",TEAL,"-","s")]),
 ("H₂ dissociation on Ag(111) · 974 atoms","H2_Ag111_Ag972",
  [("Linear, 17 calls","budget_n9_c0_s17",GRAY,"--","o"),
   ("Screened, 31 calls","budget_n9_c2_s17",TEAL,"-","s"),
   ("Screened, 59 calls","mace_n9_s6",ORANGE,":","^")])
]
for idx,(title,case,series) in enumerate(cases):
    ax=axs[idx];clean(ax)
    for name,run,color,style,marker in series:
        x,y=profile(case,run)
        ax.plot(x,y,color=color,ls=style,lw=2.2,marker=marker,ms=5.5,label=name)
    ax.set_title(title,pad=14)
    ax.set_xlabel("Normalized reaction progress")
    ax.set_ylabel("Path energy relative to initial (eV)")
    ax.set_xticks([0,.25,.5,.75,1])
    ax.legend(fontsize=9,frameon=False,loc="upper right")
    ax.set_ylim(bottom=-.035)
    label(ax,"AB"[idx])
save(fig,"fig2_profiles")

# Fig3 fixed-call scaling using truly matched constant-call families
datasets={
 "H₂/Ag(111), 59 calls":("H2_Ag111_",[(29,"H2_Ag111_Ag27"),(110,"H2_Ag111_Ag108"),
             (434,"H2_Ag111_Ag432"),(974,"H2_Ag111_Ag972")],"mace_n9_s6",BLUE,"o"),
 "Li/graphene, 53 calls":("Li_graphene_",[(51,"Li_graphene_C50"),(201,"Li_graphene_C200"),
             (801,"Li_graphene_C800"),(1801,"Li_graphene_C1800")],"mace_n9_s6",ORANGE,"s")
}
fig,axs=plt.subplots(1,3,figsize=(12.2,4.0),constrained_layout=True)
for title,(_prefix,sites,run,color,marker) in datasets.items():
    sizes=[];calls=[];time=[];mem=[]
    for expected,case in sites:
        v=json.loads((SOURCE/case/"runs"/run/"results_summary.json").read_text())
        assert v["n_atoms"]==expected
        sizes.append(expected);calls.append(v["model_energy_calls"]);time.append(v["elapsed_wall_seconds"])
        mem.append(v["peak_resident_memory_MiB"]/1024)
    axs[0].plot(sizes,calls,color=color,marker=marker,ms=6,lw=2,label=title)
    axs[1].plot(sizes,time,color=color,marker=marker,ms=6,lw=2)
    axs[2].plot(sizes,mem,color=color,marker=marker,ms=6,lw=2)
for i,ax in enumerate(axs):
    clean(ax);ax.set_xscale("log");ax.set_xlabel("Atoms in supercell");ax.set_xlim(22,2300)
    ax.text(.02,.97,"ABC"[i],transform=ax.transAxes,fontsize=16,fontweight="bold",va="top",ha="left",color=DARK)
axs[0].set_ylabel("Model energy calls")
axs[1].set_ylabel("Wall time (s)")
axs[2].set_ylabel("Peak memory (GiB)")
axs[0].set_ylim(0,70);axs[0].legend(fontsize=8.8,loc="lower right",frameon=False)
fig.suptitle("Fixed evaluation budgets; repeated, frozen local environments",fontsize=14,color=DARK,y=1.06,fontweight="bold")
save(fig,"fig3_scaling")

# Fig4 seeds
seeds=[1,2,3,5,7,11,17,19,23,29,41,73]
uniform=[]
for s in seeds:
    d=json.loads((SOURCE/"H2_Ag111_Ag972"/"runs"/f"budget_n9_c2_s{s}"/"results_summary.json").read_text())
    assert d["model_energy_calls"]==31
    uniform.append(d["midpoint_checked_proxy_peak_eV"])
reference=json.loads((SOURCE/"H2_Ag111_Ag972"/"runs"/"budget_n9_c0_s17"/"results_summary.json").read_text())["midpoint_checked_proxy_peak_eV"]
fig,ax=plt.subplots(figsize=(9.3,4.2));clean(ax)
ax.scatter(np.arange(len(seeds)),uniform,s=105,color=TEAL,edgecolors="white",linewidths=.8,zorder=3,label="31-call stochastic screening")
ax.axhline(reference,ls="--",lw=2.1,color=ORANGE,label=f"17-call linear control ({reference:.3f} eV)")
ax.axhline(float(np.mean(uniform)),ls="-.",lw=1.6,color=BLUE,label=f"12-seed mean ({np.mean(uniform):.3f} eV)")
ax.set_xticks(range(len(seeds)),[str(s) for s in seeds])
ax.set_ylabel("Midpoint-audited path peak (eV)")
ax.set_xlabel("Random seed")
ax.set_title("Screening variability · H₂/Ag(111), 974 atoms")
ax.set_ylim(1.19,1.77)
ax.legend(loc="lower left",frameon=False,fontsize=10)
save(fig,"fig4_seed_robustness")

# Fig5 explicit geometry of two distinct mechanisms
fig,axs=plt.subplots(1,2,figsize=(11.1,4.3),constrained_layout=True)
h2=read(str(SOURCE/"H2_Ag111_Ag972"/"runs"/"budget_n9_c2_s17"/"selected_path.xyz"),index=":")
hh=[a.get_distance(0,1,mic=True) for a in h2]
h_ag=[min(float(np.min(a.get_distances(k,range(2,len(a)),mic=True)))
         for k in (0,1)) for a in h2]
ax=axs[0];clean(ax)
ax.plot(range(9),hh,"o-",color=BLUE,lw=2.3,ms=5.5,label="H–H bond distance")
ax.plot(range(9),h_ag,"s--",color=ORANGE,lw=2.0,ms=5.0,label="Nearest H–Ag distance")
ax.set_title("H₂ dissociation on Ag(111)")
ax.set_xlabel("Selected image index")
ax.set_ylabel("Distance (Å)");ax.legend(loc="upper right",frameon=False,fontsize=9.6);label(ax,"A")
li=read(str(SOURCE/"Li_diffusion_C50"/"runs"/"budget_n9_c0_s17"/"selected_path.xyz"),index=":")
li_heights=[float(a.positions[0,2]-np.median(a.positions[1:,2])) for a in li]
li_cc=[float(np.min(a.get_distances(0,range(1,len(a)),mic=True))) for a in li]
ax=axs[1];clean(ax)
ax.plot(range(9),li_heights,"o-",color=TEAL,lw=2.3,ms=5.5,label="Li height above graphene")
ax.plot(range(9),li_cc,"s--",color=ORANGE,lw=2.0,ms=5.0,label="Nearest Li–C distance")
ax.set_title("Li migration across graphene hollows")
ax.set_xlabel("Selected image index")
ax.set_ylabel("Distance (Å)");ax.legend(loc="upper center",frameon=False,fontsize=9.6);label(ax,"B")
save(fig,"fig5_reaction_geometry")
from revise_visuals_v2 import fig1, fig6
fig1()
fig6()
print("FIGURES_COMPLETE",len(list(DEST.glob("fig*.pdf"))),flush=True)
