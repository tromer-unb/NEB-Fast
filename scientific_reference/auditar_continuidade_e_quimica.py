#!/usr/bin/env python3
"""Read-only chemistry and continuity audit for already finished path outputs.

Tests are deliberately distinct from original screening pass:
- Li must travel monotonically from one face of graphene to the other;
- H2 must dissociate (HH reactant < 0.9 A, product >1.4 A) and not
  undergo large unexpected re-formation between adjacent images;
- max RMSD and chemistry contacts must meet screening constraints.
This is NOT a vibration/TS or minimum energy path validation.
"""
from pathlib import Path
import csv,json
import numpy as np
from ase.io import read
ROOT=Path("/home/tromer/NEB/benchmarks/GENERALIZACAO_ESCALA_20261213")
rows=[]
for kind,sizes in (("Li_permeation",(50,200,800,1800,3200)),
                   ("H2_Ag_dissociation",(27,108,432,972))):
 for size in sizes:
  case=(f"Li_graphene_C{size}" if kind=="Li_permeation"
        else f"H2_Ag111_Ag{size}")
  flavor="mace_n9_s4" if size==3200 else "mace_n9_s6"
  folder=ROOT/case/"runs"/flavor
  file=folder/"results_summary.json"
  if not file.exists():continue
  r=json.loads(file.read_text())
  frames=read(str(folder/"selected_path.xyz"),index=":")
  assert len(frames)==r["n_images"]
  nreact=1 if kind=="Li_permeation" else 2
  assert len(frames[0])==size+nreact
  assert len(set(tuple(x.get_chemical_symbols()) for x in frames))==1
  if kind=="Li_permeation":
     zz=np.array([a.positions[0,2] for a in frames])
     mid=float(np.median(frames[0].positions[1:,2]))
     mechanism=bool(zz[0]<mid<zz[-1] and np.all(np.diff(zz)>-1e-5))
     reacted=f"Li z {zz[0]:.3f} -> {zz[-1]:.3f}, carbon z median {mid:.3f}"
     worst_growth=float(np.max(np.abs(np.diff(zz))))
  else:
     hh=np.array([a.get_distance(0,1,mic=True) for a in frames])
     # Small fluctuations are acceptable, but major recombination is not.
     backtracks=int(np.sum(np.diff(hh)<-.15))
     mechanism=bool(.68<hh[0]<.92 and hh[-1]>1.40 and backtracks==0)
     reacted=f"H-H {hh[0]:.3f}->{hh[-1]:.3f} A; large backtracks {backtracks}"
     worst_growth=float(np.max(np.abs(np.diff(hh))))
  continuity=bool(r["continuity_guard_pass"] and
                  r["midpoint_hidden_peak_increment_eV"]<.2)
  row={"case":case,"n_atoms":len(frames[0]),
       "potential":"MACE_MP","n_images":len(frames),
       "mechanism":kind,"mechanism_chemistry_pass":mechanism,
       "mechanism_trace":reacted,
       "max_reaction_bond_or_z_change_A":worst_growth,
       "max_adjacent_mobile_RMSD_A":r["max_adjacent_mobile_rmsd_A"],
       "max_allowed_jump_A":r["max_allowed_jump_A"],
       "midpoint_hidden_peak_increment_eV":r["midpoint_hidden_peak_increment_eV"],
       "midpoint_checked_peak_eV":r["midpoint_checked_proxy_peak_eV"],
       "numerical_screening_guard":continuity,
       "mechanism_screened_plausible":bool(mechanism and continuity),
       "warning":"Screened path proxy; not a full MEP or activation barrier"}
  rows.append(row)
  print("AUDIT",case,"atoms",len(frames[0]),"MECHANISM_PASS",mechanism,
        "CONTINUITY",continuity,reacted,flush=True)
if not rows:
 print("NO_FINISHED_RESULTS")
 raise SystemExit(0)
with (ROOT/"AUDITORIA_CONTINUIDADE_E_QUIMICA.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]))
 w.writeheader();w.writerows(rows)
print("AUDITED",len(rows),"passing",sum(bool(x["mechanism_screened_plausible"]) for x in rows))
