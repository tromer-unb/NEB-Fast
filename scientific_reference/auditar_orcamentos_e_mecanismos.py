#!/usr/bin/env python3
"""Independent read-only screening audit across sparse-budget campaigns.
This is a limited geometric/chemical audit, not a saddle-point certification.
"""
from pathlib import Path
from collections import defaultdict
import csv,json,re
import numpy as np
from ase.io import read

ROOT=Path("/home/tromer/NEB/benchmarks/GENERALIZACAO_ESCALA_20261213")
rows=[]
for case_dir in sorted(ROOT.iterdir()):
    if not case_dir.is_dir() or not re.match(r"(Li_graphene_C|Li_diffusion_C|H2_Ag111_Ag)\d+$",case_dir.name):
        continue
    for folder in sorted((case_dir/"runs").glob("*")):
        fp=folder/"results_summary.json"
        if not fp.exists():continue
        d=json.loads(fp.read_text())
        if not (folder/"selected_path.xyz").exists():continue
        frames=read(folder/"selected_path.xyz",index=":")
        config=json.loads((folder/"run_config.json").read_text())
        if len(frames)!=d["n_images"] or len(frames[0])!=d["n_atoms"]:
            raise AssertionError(f"bad frame count or N in {folder}")
        mobile=np.array(config["mobile_indices"],int)
        f0=frames[0]
        invariants=all(
            np.array_equal(a.get_chemical_symbols(),f0.get_chemical_symbols())
            and np.array_equal(a.pbc,f0.pbc)
            and np.allclose(a.cell.array,f0.cell.array)
            and np.allclose(a.positions[np.setdiff1d(np.arange(len(a)),mobile)],
                            f0.positions[np.setdiff1d(np.arange(len(a)),mobile)],atol=1e-8)
            for a in frames)
        if case_dir.name.startswith("Li_graphene"):
            z=np.array([a.positions[0,2] for a in frames])
            med=np.median(f0.positions[1:,2])
            progress_ok=bool(z[0]<med<z[-1] and min(np.diff(z))>-1e-4)
            descriptor=f"Li z {z[0]:.3f} -> {z[-1]:.3f} A; C median {med:.3f}"
        elif case_dir.name.startswith("Li_diffusion"):
            pos=np.array([a.positions[0] for a in frames])
            diff=(pos[-1]-pos[0]);unit=diff/np.linalg.norm(diff)
            projection=(pos-pos[0])@unit
            med=float(np.median(f0.positions[1:,2]))
            heights=pos[:,2]-med
            progress_ok=bool(
                2.3<np.linalg.norm(diff)<2.7
                and min(np.diff(projection))>-.15
                and np.min(heights)>1.0 and np.max(heights)<3.0
                and max(abs(heights-heights[0]))<.75
            )
            descriptor=(f"Li lateral {np.linalg.norm(diff):.3f} A; "
                        f"height min/max {min(heights):.3f}/{max(heights):.3f} A")
        else:
            hh=np.array([a.get_distance(0,1,mic=True) for a in frames])
            progress_ok=bool(.68<hh[0]<.92 and hh[-1]>1.4
                             and min(np.diff(hh))>-.15)
            descriptor=f"H-H {hh[0]:.3f}->{hh[-1]:.3f} A"
        # Mobile-substrate collision and path step are independently recomputed.
        # Use existing guard on chemical thresholds; here report minimum mobile
        # fixed-substrate contact, without recomputing pair-specific radii.
        other=np.setdiff1d(np.arange(len(f0)),mobile)
        closest=min(float(np.min(a.get_distances(int(i),other,mic=True)))
                    for a in frames for i in mobile)
        stepmax=0.
        for a,b in zip(frames[:-1],frames[1:]):
            dv=b.positions[mobile]-a.positions[mobile]
            inv=np.linalg.inv(a.cell.array)
            frac=dv@inv
            for j,pbc in enumerate(a.pbc):
                if pbc:frac[:,j]-=np.round(frac[:,j])
            norm=np.sqrt(np.mean(np.sum((frac@a.cell.array)**2,axis=1)))
            stepmax=max(stepmax,float(norm))
        ok=bool(invariants and progress_ok and d["continuity_guard_pass"]
                and d["chemistry_collision_pass"]
                and abs(stepmax-d["max_adjacent_mobile_rmsd_A"])<1e-4
                and d["midpoint_hidden_peak_increment_eV"]<=.2)
        row={
            "case":case_dir.name,"variant":folder.name,"n_atoms":d["n_atoms"],
            "n_mobile":d["n_mobile"],"planned_calls":config["planned_energy_calls"],
            "actual_calls":d["model_energy_calls"],
            "random_candidates_nominal":config["random_candidates_per_inner_image"],
            "collision_rejected":d["random_candidates_rejected_collisions"],
            "linear_nodes_peak_eV":d["linear_proxy_peak_eV"],
            "selected_nodes_peak_eV":d["selected_nodes_proxy_peak_eV"],
            "selected_midpoint_peak_eV":d["midpoint_checked_proxy_peak_eV"],
            "hidden_peak_increment_eV":d["midpoint_hidden_peak_increment_eV"],
            "selected_midpoint_minus_linear_nodes_eV":d["midpoint_checked_proxy_peak_eV"]-d["linear_proxy_peak_eV"],
            "max_jump_A":stepmax,
            "min_mobile_substrate_A":closest,
            "continuity_and_mechanism_pass":ok,
            "same_input_hash_initial":config["initial_sha256"],
            "same_input_hash_final":config["final_sha256"],
            "mechanism_trace":descriptor,
            "wall_seconds":d["elapsed_wall_seconds"],
            "memory_MiB":d["peak_resident_memory_MiB"],
            "caution":"Fixed-substrate pathway proxy, not a validated MEP or TS."
        }
        rows.append(row)
        print("AUDIT",row["case"],row["variant"],"N",row["n_atoms"],
              "calls",row["actual_calls"],"Ea_proxy",round(row["selected_midpoint_peak_eV"],5),
              "PASS",ok,descriptor,flush=True)
if not rows:raise RuntimeError("No completed results.")
out=ROOT/"AUDITORIA_ORCAMENTO_E_MECANISMOS.csv"
with out.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
print("SUMMARY",len(rows),"finished",sum(bool(r["continuity_and_mechanism_pass"]) for r in rows),"passed",flush=True)
print("SAVED",out)
