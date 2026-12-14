#!/usr/bin/env python3
"""Figure 1, Figure 6 and SI Figure S1: real atom coordinates, no MLIP calls.
Premium vector artwork with matched 600 dpi raster exports.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from ase.io import read

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data/benchmarks"
OUT=ROOT/"generated-figures"
OUT.mkdir(exist_ok=True)
NAVY="#163047"; DARK="#223D52"; BLUE="#246B9A"; TEAL="#029E99"
GOLD="#F19A38"; COLD="#DCEBF0"; PALE="#EFF6F8"; BORDER="#D0E0E8"
AG="#889BAD"; AGHI="#D9E5EA"; CARBON="#43576A"; WHITE="#FFFFFF"
plt.rcParams.update({
 "font.family":"DejaVu Sans","font.size":12,"font.weight":"bold",
 "axes.labelweight":"bold","axes.titleweight":"bold","pdf.fonttype":42,
 "ps.fonttype":42,"savefig.facecolor":"white"
})

def get(case):
    case_dir=DATA/case/"input"
    a=read(case_dir/"initial.xyz");b=read(case_dir/"final.xyz")
    return a,b
def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),bbox_inches="tight",pad_inches=.13)
    fig.savefig(OUT/(name+".png"),dpi=600,bbox_inches="tight",pad_inches=.13)
    print("FIGURE_READY",name,flush=True)
    plt.close(fig)
def rounded(ax,x,y,w,h,bg=WHITE,edge=BORDER,lw=1.2,r=.026):
    patch=FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0.006,rounding_size={r}",
                         fc=bg,ec=edge,lw=lw,transform=ax.transAxes,clip_on=False)
    ax.add_patch(patch)
    return patch
def sphere(ax,x,y,size,color,edge=None,z=10):
    ax.scatter([x],[y],s=size*1.12,marker="o",color=edge or NAVY,
               linewidth=0,zorder=z,alpha=.9)
    ax.scatter([x-.025],[y+.045],s=size*.77,marker="o",color=color,
               linewidth=0,zorder=z+1)
    ax.scatter([x-.070],[y+.100],s=size*.18,marker="o",color=WHITE,
               linewidth=0,zorder=z+2,alpha=.43)
def projected_scene(ax,case,which,display="perspective",labels=False,zoom=1.0):
    a,b=get(case)
    atoms=a if which=="initial" else b
    n=2 if case.startswith("H2") else 1
    mol=(a.positions[:n].mean(axis=0)+b.positions[:n].mean(axis=0))/2
    basez=17.029 if n==2 else 10.0
    host=atoms.positions[n:]
    around=np.linalg.norm(host[:,:2]-mol[:2],axis=1)<(4.4 if n==2 else 4.35)
    host=host[around]
    def proj(p):
        x=p[:,0]-mol[0];y=p[:,1]-mol[1];z=p[:,2]-basez
        if display=="top":return x-.22*y, .54*y+.42*z
        if display=="side":return x-.19*y, .98*z+.13*y
        return x-.34*y, .48*y+.73*z
    xs,ys=proj(host)
    if n==1:
        for i in range(len(host)):
            for j in range(i+1,len(host)):
                r=np.linalg.norm(host[i]-host[j])
                if r<1.66:
                    ax.plot([xs[i],xs[j]],[ys[i],ys[j]],color="#A5B9C4",
                            lw=2.3,zorder=1,solid_capstyle="round")
        for x,y in zip(xs,ys):sphere(ax,x,y,75,CARBON,edge="#243849",z=2)
    else:
        layer=np.argsort(host[:,2])
        for j in layer:
            c=AGHI if host[j,2]>15.8 else "#A7B9C4" if host[j,2]>13.5 else "#7E95A8"
            sphere(ax,xs[j],ys[j],103,c,edge="#637B8E",z=2)
    movable=atoms.positions[:n]
    px,py=proj(movable)
    if n==2:
        bond=np.linalg.norm(movable[0]-movable[1])
        if bond<1.3:
            ax.plot(px,py,color=TEAL,lw=7,zorder=14,solid_capstyle="round")
    for i,(x,y) in enumerate(zip(px,py)):
        col=GOLD if n==1 else "#02B7B0"
        sphere(ax,x,y,235,col,edge="#B8661C" if n==1 else "#006C79",z=16)
        if labels:
            ax.text(x+.35,y+.25,str(i),fontsize=12,fontweight="heavy",
                    color="#AE591C" if n==1 else "#006E79",zorder=30)
    ax.set_xlim(-4.15/zoom,4.15/zoom)
    ax.set_ylim(-2.75/zoom,4.0/zoom)
    ax.set_aspect("equal")
    ax.set_axis_off()

def fig1():
    fig=plt.figure(figsize=(14.6,7.6),facecolor="white")
    main=fig.add_axes([0,0,1,1]);main.set_axis_off()
    main.add_patch(FancyBboxPatch((.018,.86),.010,.093,fc=GOLD,ec="none",
                   transform=main.transAxes,boxstyle="round,pad=0.0,rounding_size=.005"))
    main.text(.043,.933,"NEB Fast",transform=main.transAxes,color=NAVY,
              fontsize=28,fontweight="heavy",va="center")
    main.text(.043,.883,"Sparse reaction-path screening for large atomistic systems",
              transform=main.transAxes,color=BLUE,fontsize=15,fontweight="bold",va="center")
    rounded(main,.80,.873,.17,.08,bg=TEAL,edge=TEAL,r=.022)
    main.text(.885,.914,"17–59",ha="center",va="center",fontsize=20,fontweight="heavy",
              color=WHITE,transform=main.transAxes)
    main.text(.885,.882,"energy evaluations",ha="center",va="center",fontsize=9.7,
              fontweight="bold",color=WHITE,transform=main.transAxes)
    systems=[
        ("A","Li migration", "Li_diffusion_C50", "Across graphene hollows"),
        ("B","Li permeation", "Li_graphene_C50", "Through a graphene sheet"),
        ("C","H₂ dissociation","H2_Ag111_Ag27","On an Ag(111) surface")
    ]
    for j,(tag,title,case,detail) in enumerate(systems):
        x=.025+j*.326;w=.303
        rounded(main,x,.339,w,.49,WHITE,BORDER,lw=1.45,r=.024)
        main.add_patch(FancyBboxPatch((x,.809),w,.020,fc=(GOLD if j==1 else TEAL),
               ec="none",transform=main.transAxes,boxstyle="round,pad=0.0,rounding_size=.008"))
        main.text(x+.017,.776,tag,color=GOLD if j==1 else TEAL,
                  fontsize=18,fontweight="heavy",transform=main.transAxes)
        main.text(x+.058,.776,title,fontsize=17,fontweight="heavy",
                  color=NAVY,transform=main.transAxes)
        main.text(x+.018,.732,detail,fontsize=10.8,fontweight="bold",
                  color="#557389",transform=main.transAxes)
        left=fig.add_axes([x+.014,.395,.126,.314]);right=fig.add_axes([x+.161,.395,.126,.314])
        projected_scene(left,case,"initial")
        projected_scene(right,case,"final")
        main.annotate("",xy=(x+.165,.55),xytext=(x+.140,.55),
                      xycoords=main.transAxes,textcoords=main.transAxes,
                      arrowprops=dict(arrowstyle="-|>",lw=3,mutation_scale=15,color=GOLD))
        main.text(x+.078,.365,"INITIAL",ha="center",fontsize=10.4,fontweight="heavy",
                  color=BLUE,transform=main.transAxes)
        main.text(x+.222,.365,"FINAL",ha="center",fontsize=10.4,fontweight="heavy",
                  color=TEAL,transform=main.transAxes)
    main.text(.029,.284,"FROM ATOMIC INPUT TO A SCREENED PATH",color=NAVY,
              transform=main.transAxes,fontsize=14,fontweight="heavy")
    steps=[("01","Map endpoints","same atom IDs"),
           ("02","Choose atoms","mobile indices"),
           ("03","Sample sparsely","few candidates"),
           ("04","Connect globally","DP path selection"),
           ("05","Audit the peak","midpoint energies")]
    for i,(no,name,subtitle) in enumerate(steps):
        x=.027+i*.197;w=.180
        rounded(main,x,.045,w,.195,bg=PALE,edge=BORDER,r=.020)
        main.text(x+.018,.201,no,transform=main.transAxes,
                  fontsize=14,color=TEAL if i!=4 else GOLD,fontweight="heavy")
        main.text(x+.018,.135,name,transform=main.transAxes,
                  fontsize=13.1,color=NAVY,fontweight="heavy")
        main.text(x+.018,.082,subtitle,transform=main.transAxes,
                  fontsize=10,color="#4B7088",fontweight="bold")
        if i<4:
            main.annotate("",xy=(x+.196,.142),xytext=(x+.181,.142),
                xycoords=main.transAxes,textcoords=main.transAxes,
                arrowprops=dict(arrowstyle="-|>",color=GOLD,lw=2.4,mutation_scale=13))
    save(fig,"fig1_workflow")

def fig6():
    fig=plt.figure(figsize=(13.2,10.9),facecolor="white")
    ax=fig.add_axes([0,0,1,1]);ax.set_axis_off()
    ax.text(.035,.962,"The atomistic processes tested",color=NAVY,fontsize=25,
            fontweight="heavy",transform=ax.transAxes)
    ax.text(.036,.928,"Initial and final configurations from the actual simulation inputs",
            color=BLUE,fontsize=13.5,fontweight="bold",transform=ax.transAxes)
    systems=[
       ("A","LATERAL Li DIFFUSION","Li_diffusion_C50","Li travels between graphene adsorption sites"),
       ("B","Li PERMEATION","Li_graphene_C50","Li crosses a fixed, pristine graphene sheet"),
       ("C","H₂ DISSOCIATION","H2_Ag111_Ag27","H–H bond opens as the atoms approach Ag(111)")
    ]
    for j,(tag,title,case,desc) in enumerate(systems):
        top=.878-j*.278;bottom=top-.243
        rounded(ax,.035,bottom,.93,.247,WHITE,BORDER,lw=1.4,r=.02)
        ax.text(.057,top-.051,tag,color=GOLD if j==1 else TEAL,
                transform=ax.transAxes,fontsize=22,fontweight="heavy")
        ax.text(.102,top-.047,title,color=NAVY,transform=ax.transAxes,
                fontsize=16.8,fontweight="heavy")
        ax.text(.103,top-.081,desc,color="#54748B",transform=ax.transAxes,
                fontsize=11.0,fontweight="bold")
        for k,kind in enumerate(("initial","final")):
            xx=.114+k*.47
            # Each visualization is large enough to show local host lattice and active atoms.
            scene=fig.add_axes([xx,bottom+.043,.31,.127])
            projected_scene(scene,case,kind,display="perspective",labels=True,zoom=1.0)
            ax.text(xx+.153,bottom+.017,kind.upper(),transform=ax.transAxes,
                    color=TEAL if k else BLUE,fontsize=11.5,fontweight="heavy",ha="center")
        ax.annotate("",xy=(.552,bottom+.098),xytext=(.443,bottom+.098),
              xycoords=ax.transAxes,textcoords=ax.transAxes,
              arrowprops=dict(arrowstyle="simple",color=GOLD,mutation_scale=24,alpha=.85))
        a,b=get(case)
        if case.startswith("H2"):
            x0=a.get_distance(0,1,mic=True);x1=b.get_distance(0,1,mic=True)
            metric=f"H–H  {x0:.2f} Å  →  {x1:.2f} Å"
        elif "diffusion" in case:
            metric="Li moves laterally above graphene"
        else:
            metric="Li moves from z = 8.20 to 11.80 Å"
        ax.text(.67,top-.079,metric,ha="center",fontsize=10.1,
                fontweight="bold",color="#335A74",transform=ax.transAxes)
    ax.text(.5,.028,"A consistent atom mapping connects the two endpoints; only the highlighted reactive atoms move in low-cost screening.",
            transform=ax.transAxes,ha="center",color="#456A81",fontsize=10.1,fontweight="bold")
    save(fig,"fig6_atomistic_mechanisms")

def figs1():
    fig=plt.figure(figsize=(13.8,8.2),facecolor=WHITE)
    a=fig.add_axes([0,0,1,1]);a.set_axis_off()
    a.text(.032,.944,"A simple input, from atoms to pathway",transform=a.transAxes,
           fontsize=24.5,color=NAVY,fontweight="heavy")
    a.text(.032,.898,"Inspect the structure · identify mobile indices · run a small-budget screen",
           transform=a.transAxes,color=BLUE,fontsize=13,fontweight="bold")
    sections=[
        (.03,.307,"A","FIND THE ATOMS"),
        (.355,.32,"B","SET THE INPUT"),
        (.687,.28,"C","VALIDATE & RUN")
    ]
    for x,w,letter,title in sections:
        rounded(a,x,.238,w,.619,WHITE,BORDER,lw=1.5,r=.024)
        a.text(x+.022,.816,letter,fontsize=21,color=GOLD if letter=="B" else TEAL,
               fontweight="heavy",transform=a.transAxes)
        a.text(x+.072,.814,title,fontsize=14.5,color=NAVY,
               fontweight="heavy",transform=a.transAxes)
    ax=fig.add_axes([.061,.444,.273,.305])
    projected_scene(ax,"Li_diffusion_C50","initial",labels=True,zoom=1.14)
    a.text(.052,.376,"Mobile: 0 = Li",transform=a.transAxes,
           fontsize=16,color=GOLD,fontweight="heavy")
    a.text(.052,.337,"Host atoms remain fixed in screening",transform=a.transAxes,
           fontsize=10.2,color=DARK,fontweight="bold")
    a.text(.052,.288,"Python indexes start at zero.",transform=a.transAxes,
           fontsize=11.1,color=TEAL,fontweight="heavy")
    # Input card with readable code-like interface: an example, not a fabricated output.
    rounded(a,.375,.376,.282,.335,bg="#F2F7F9",edge="#D6E4EA",r=.014)
    lines=[
        ("initial", "initial.xyz"),("final","final.xyz"),
        ("mobile","0"),("images","9"),("candidates","2"),
        ("seed","17"),("noise","0.18 Å")
    ]
    for i,(key,val) in enumerate(lines):
        yy=.677-i*.043
        a.text(.39,yy,key,color="#436A82",fontfamily="DejaVu Sans Mono",
               fontsize=11.3,fontweight="bold",transform=a.transAxes)
        a.text(.639,yy,val,color=NAVY,fontsize=11.3,fontfamily="DejaVu Sans Mono",
               fontweight="bold",ha="right",transform=a.transAxes)
    a.text(.386,.332,"9 images + 14 candidates",transform=a.transAxes,
           fontsize=10.4,color=TEAL,fontweight="bold")
    a.text(.386,.293,"+ 8 midpoint checks = 31 calls",transform=a.transAxes,
           fontsize=10.4,color=TEAL,fontweight="heavy")
    steps=[
        ("01", "Inspect IDs"),("02","Validate input"),
        ("03","Screen paths"),("04","Review output")
    ]
    for i,(no,title) in enumerate(steps):
        yy=.738-i*.103
        rounded(a,.704,yy-.070,.246,.084,bg=PALE,edge="#E0EAF0",r=.013)
        a.text(.717,yy-.030,no,color=GOLD,fontsize=12.4,
               fontweight="heavy",transform=a.transAxes)
        a.text(.754,yy-.030,title,color=NAVY,fontsize=12.0,
               fontweight="heavy",transform=a.transAxes)
        if i<3:
            a.annotate("",xy=(.83,yy-.092),xytext=(.83,yy-.068),
                xycoords=a.transAxes,textcoords=a.transAxes,
                arrowprops=dict(arrowstyle="-|>",color=TEAL,lw=1.6,mutation_scale=13))
    a.text(.71,.289,"No model calls for validation",color=TEAL,
           transform=a.transAxes,fontsize=10.7,fontweight="heavy")
    rounded(a,.033,.055,.932,.141,bg="#F1F6F8",edge="#C9DCE6",r=.019)
    a.text(.050,.144,"OPTIONAL SECOND STAGE",transform=a.transAxes,
           color=ORANGE if False else GOLD,fontsize=14,fontweight="heavy")
    a.text(.050,.095,"After screening, a local optimization radius may be enabled for selected paths.",
           transform=a.transAxes,color=NAVY,fontsize=11.4,fontweight="bold")
    a.text(.670,.116,"Radius refinement ≠ 31-call screening",
           color=TEAL,fontsize=10.7,fontweight="heavy",transform=a.transAxes)
    save(fig,"figS1_atom_indices")

if __name__=="__main__":
    fig1()
    fig6()
    figs1()
