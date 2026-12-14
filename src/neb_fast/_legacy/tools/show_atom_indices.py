#!/usr/bin/env python3
"""Portable, entirely offline atom-index browser for CIF/XYZ/extended XYZ.
Zero-based numbering is IDENTICAL to --mobile indices used by NEB Fast.
No MLIP, relaxation or PBS allocation required.
"""
from pathlib import Path
import argparse,csv,html,base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial",type=Path,required=True)
    p.add_argument("--final",type=Path,required=True)
    p.add_argument("--mobile",nargs="+",type=int,required=True)
    p.add_argument("--radius",type=float,default=3.5,help="neighbor DISPLAY radius in Angstrom")
    p.add_argument("--out",type=Path,default=Path("index_preview"))
    args=p.parse_args()
    a=read(args.initial);b=read(args.final)
    if len(a)!=len(b) or a.get_chemical_symbols()!=b.get_chemical_symbols():
        raise ValueError("Initial and final files have different atom mappings")
    if not .1<=args.radius<=30:raise ValueError("Invalid radius")
    active=sorted(set(args.mobile))
    if not active or active[0]<0 or active[-1]>=len(a):raise ValueError("Invalid zero-based index")
    args.out.mkdir(parents=True,exist_ok=True)
    table=[]
    for i,(x,y) in enumerate(zip(a,b)):
        pos0=np.asarray(x.position);pos1=np.asarray(y.position)
        row={"index0_Python":i,"index1_human":i+1,"element":x.symbol,
             "mobile":i in active,
             "x_initial_A":float(pos0[0]),"y_initial_A":float(pos0[1]),"z_initial_A":float(pos0[2]),
             "x_final_A":float(pos1[0]),"y_final_A":float(pos1[1]),"z_final_A":float(pos1[2]),
             "dx_A":float(pos1[0]-pos0[0]),"dy_A":float(pos1[1]-pos0[1]),
             "dz_A":float(pos1[2]-pos0[2]),
             "movement_A":float(np.linalg.norm(pos1-pos0))}
        table.append(row)
    csvfile=args.out/"all_atom_indices.csv"
    with csvfile.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader();writer.writerows(table)
    images=[]
    for name,atoms in (("initial",a),("final",b)):
        close=set(active)
        for i in active:
            close.update(int(j) for j,v in enumerate(atoms.get_distances(i,range(len(atoms)),mic=True))
                         if v<=args.radius)
        # Limit the amount of annotation to retain legibility in large structures.
        label_indices=sorted(close)
        fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
        coords=atoms.positions
        for ax,(u,v),axis_name in zip(axes,((0,1),(0,2)),("x–y","x–z")):
            ax.scatter(coords[:,u],coords[:,v],color="#AEB9C3",s=11,alpha=.35)
            idx=[i for i in label_indices if i not in active]
            ax.scatter(coords[idx,u],coords[idx,v],color="#268A9D",s=30)
            ax.scatter(coords[active,u],coords[active,v],color="#CB702F",s=95,zorder=5)
            # Only annotate nearest 28 atoms, always including reactants.
            selected=active+[i for i in idx[:max(0,28-len(active))]]
            for i in selected:
                ax.annotate(f"{i}:{atoms[i].symbol}",(coords[i,u],coords[i,v]),xytext=(3,4),
                            textcoords="offset points",fontsize=8.5,
                            fontweight="bold",color="#9D4519" if i in active else "#134759")
            window=np.array([coords[i,[u,v]] for i in close])
            lo=window.min(axis=0);hi=window.max(axis=0)
            pad=np.maximum((hi-lo)*.15,1.0)
            ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1])
            ax.set_xlabel("xyz"[u]+" (Å)");ax.set_ylabel("xyz"[v]+" (Å)")
            ax.set_title(axis_name+" | zero-based atom IDs",fontweight="bold")
            ax.set_aspect("equal","box");ax.grid(alpha=.13)
        fig.suptitle(f"{name.upper()} | Mobile IDs: {active} | display radius {args.radius:.2f} Å",
                     fontweight="bold",fontsize=14)
        out=args.out/f"{name}_indices.png"
        fig.savefig(out,dpi=220,bbox_inches="tight")
        plt.close(fig)
        images.append(out)
    def embed(path):
        return "data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode()
    fields=list(table[0])
    columns="".join("<th>"+html.escape(str(k))+"</th>" for k in fields)
    body="\n".join(
        "<tr style='"+("background:#ffe1cc;font-weight:bold" if row["mobile"] else "")+"'>"+
        "".join("<td>"+html.escape(f"{row[k]:.4f}" if isinstance(row[k],float) else str(row[k]))+"</td>" for k in fields)
        +"</tr>" for row in table)
    html_text=("<!doctype html><html><head><meta charset='utf-8'>"
      "<style>body{font:14px sans-serif;margin:24px;color:#203340}"
      "img{max-width:49%;min-width:390px}table{border-collapse:collapse;white-space:nowrap}"
      "th,td{padding:6px;border:1px solid #b9c6cd}th{background:#e7eff2;position:sticky;top:0}"
      ".scroll{overflow:auto;max-height:650px}</style></head><body>"
      f"<h1>NEB Fast atom indices (0-based)</h1><p>Mobile IDs: {active}. "
      f"Display radius: {args.radius:.2f} Å. This radius does NOT run optimization.</p>"
      f"<img src='{embed(images[0])}'><img src='{embed(images[1])}'>"
      f"<h2>Full index table ({len(table)} atoms)</h2><div class='scroll'><table>"
      f"<thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table></div></body></html>")
    (args.out/"compare_indices.html").write_text(html_text,encoding="utf-8")
    print("INDEX_VIEWER_OK",len(table),"atoms",active,args.out)
if __name__=="__main__":main()
