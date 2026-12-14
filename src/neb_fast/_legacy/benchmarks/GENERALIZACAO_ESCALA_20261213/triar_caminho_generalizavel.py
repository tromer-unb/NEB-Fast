#!/usr/bin/env python3
"""General, training-free, continuity-checked MLIP reaction path screening.

Given ANY pair of atom-mapped, same-cell ASE structures and their reactive
indices, use a small perturbation ensemble, original NEB Fast k-medoids and
global dynamic programming selector, then explicitly audit midpoint energies.

We optimize feasibility/simplicity/interpretability, NOT lowest cost or
DFT-level accuracy. The energy profile is CONSTRAINED to a path between
specified endpoints, NOT a CI-NEB barrier or a proven first-order TS.

2026-12-13 variant: opt-in progress projection, hard-jump validation,
midpoint energy audit, vectorized descriptor and collision checks. The
original clustering and DP logic are imported verbatim.
"""
from pathlib import Path
import argparse,csv,hashlib,importlib.util,json,os,resource,time,traceback
from types import SimpleNamespace
import numpy as np
from ase.data import atomic_numbers,covalent_radii
from ase.io import read,write

ROOT=Path(os.environ.get("NEB_FAST_ROOT",Path(__file__).resolve().parents[2]))
ORIGINAL=ROOT/"cases/H/stochastic_source.py"
CORE=ROOT/"benchmarks/GENERALIZACAO_ESCALA_20261213/selection_core_extracted.py"
ENGINE=ROOT/"common/direct_neb_engine.py"

class LightStructure:
    """Only interface actually used by the unchanged original DP:
    length, lattice.matrix, frac_coords; avoids full Pymatgen Site objects.
    """
    def __init__(self,atoms):
        self.n=len(atoms)
        self.lattice=SimpleNamespace(matrix=np.asarray(atoms.cell.array,float))
        self.frac_coords=atoms.get_scaled_positions(wrap=False)
        self._ase_atoms=atoms
    def get_distance(self,i,j):
        return float(self._ase_atoms.get_distance(i,j,mic=True))
    def __len__(self):return self.n

def original_selector():
    spec=importlib.util.spec_from_file_location("nebfast_original_core_for_large",CORE)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.cluster_candidates)
    assert callable(module.select_continuous_path)
    assert module.N_CLUSTERS_PER_LAMBDA==4
    assert module.PATH_ENERGY_WEIGHT==1.0
    assert module.PATH_CONTINUITY_WEIGHT_EV_PER_A2==2.0
    return module

def engine_model(potential):
    spec=importlib.util.spec_from_file_location("nebfast_calc_large",ENGINE)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.MACE_MP_MODEL="medium"
    mod.MACE_DEFAULT_DTYPE="float32"
    mod.MACE_DEVICE="cpu"
    mod.CHGNET_DEVICE="cpu"
    return mod.build_calculator(potential)

def covalent_cutoff(sym_i,sym_j,scale=.65):
    return max(.35,scale*(covalent_radii[atomic_numbers[sym_i]]+
                          covalent_radii[atomic_numbers[sym_j]]))

def geometric_metrics(atoms,mobile):
    """Vectorized equivalent of original chemistry fallback collision rule."""
    n=len(atoms)
    imobile=np.asarray(mobile,int)
    other=np.asarray([i for i in range(n) if i not in set(imobile)],int)
    symbols=atoms.get_chemical_symbols()
    dmin=np.inf
    anycollision=False
    for i in imobile:
        distances=np.asarray(atoms.get_distances(int(i),other,mic=True),float)
        cutoffs=np.fromiter((covalent_cutoff(symbols[int(i)],symbols[int(j)])
                             for j in other),float,count=len(other))
        dmin=min(dmin,float(np.min(distances)))
        anycollision|=bool(np.any(distances<cutoffs))
    for ia in range(len(imobile)):
        for ib in range(ia+1,len(imobile)):
            i=int(imobile[ia]);j=int(imobile[ib])
            dist=float(atoms.get_distance(i,j,mic=True))
            dmin=min(dmin,dist)
            anycollision|=dist<covalent_cutoff(symbols[i],symbols[j])
    return {"shortest_mobility_contact_A":float(dmin),
            "chemical_collision":bool(anycollision)}

def descriptor(atoms,mobile,nnear=6):
    """Vectorized ASE equivalent of source structural_descriptor:
    periodic sine/cosine fractions, mobile pairs, closest fixed contacts.
    """
    imobile=np.asarray(mobile,dtype=int)
    fixed=np.asarray([i for i in range(len(atoms)) if i not in set(imobile)],dtype=int)
    frac=np.mod(atoms.get_scaled_positions(wrap=False)[imobile],1.0)
    f=[]
    for point in frac:
        for x in point:f.extend([float(np.sin(2*np.pi*x)),float(np.cos(2*np.pi*x))])
    for i in range(len(imobile)):
        for j in range(i+1,len(imobile)):
            f.append(float(atoms.get_distance(int(imobile[i]),int(imobile[j]),mic=True)))
    for i in imobile:
        distances=np.asarray(atoms.get_distances(int(i),fixed,mic=True))
        nearest=np.sort(distances)[:nnear]
        f.extend(nearest.tolist()+[999.]*(nnear-len(nearest)))
    return np.asarray(f,float)

def linear_images(a,b,n):
    out=[]
    ci=np.asarray(a.cell.array)
    inv=np.linalg.inv(ci)
    fracA=a.positions@inv
    delta=b.positions@inv-fracA
    for j,p in enumerate(a.pbc):
        if p:delta[:,j]-=np.round(delta[:,j])
    for i in range(n):
        x=a.copy()
        x.set_positions((fracA+i/(n-1)*delta)@ci)
        out.append(x)
    out[0]=a.copy();out[-1]=b.copy()
    return out

def mobile_delta(a,b,mobile):
    inv=np.linalg.inv(np.asarray(a.cell.array))
    dr=(b.positions-a.positions)@inv
    for j,p in enumerate(a.pbc):
        if p:dr[:,j]-=np.round(dr[:,j])
    return dr[np.asarray(mobile)]@np.asarray(a.cell.array)

def evaluate(atoms,calc,counter):
    temp=atoms.copy()
    temp.calc=calc
    start=time.perf_counter()
    value=float(temp.get_potential_energy())
    elapsed=time.perf_counter()-start
    counter["model_energy_calls"]+=1
    counter["model_energy_seconds"]+=elapsed
    if not np.isfinite(value):raise RuntimeError("MLIP energy non-finite")
    return value

def max_step(frames,mobile):
    biggest=0.
    for a,b in zip(frames[:-1],frames[1:]):
        delta=mobile_delta(a,b,mobile)
        jump=float(np.sqrt(np.mean(np.sum(delta*delta,axis=1))))
        biggest=max(biggest,jump)
    return biggest

def rmsd_vs(a,b,mobile):
    delta=mobile_delta(a,b,mobile)
    return float(np.sqrt(np.mean(np.sum(delta*delta,axis=1))))

def candidate_variant(reference,mobile,base_dir,rng,noise,lock_progress):
    atoms=reference.copy()
    perturb=rng.uniform(-noise,noise,size=(len(mobile),3))
    if lock_progress:
        for i,d in enumerate(base_dir):
            unit_norm=float(np.linalg.norm(d))
            if unit_norm>1.e-8:
                u=d/unit_norm
                perturb[i]-=np.dot(perturb[i],u)*u
    atoms.positions[np.asarray(mobile,int)]+=perturb
    return atoms

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--initial",type=Path,required=True)
    ap.add_argument("--final",type=Path,required=True)
    ap.add_argument("--mobile",nargs="+",required=True,type=int)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--potential",default="MACE_MP",choices=["MACE_MP","CHGNET"])
    ap.add_argument("--images",type=int,default=9)
    ap.add_argument("--candidates",type=int,default=2)
    ap.add_argument("--noise-A",type=float,default=.15)
    ap.add_argument("--seed",type=int,default=17)
    ap.add_argument("--max-adjacent-rmsd-A",type=float,default=.85)
    ap.add_argument("--midpoints",type=int,default=1)
    ap.add_argument("--lock-progress",action="store_true")
    ap.add_argument("--validate-only",action="store_true")
    ap.add_argument("--max-energy-calls",type=int,default=120)
    args=ap.parse_args()
    if not 5<=args.images<=41:raise ValueError("image count")
    if not 0<=args.candidates<=25:raise ValueError("candidate count")
    if not 0<=args.midpoints<=4:raise ValueError("midpoints count")
    if not 0<=args.noise_A<=.7:raise ValueError("noise range")
    if not .1<=args.max_adjacent_rmsd_A<=4:raise ValueError("max jump range")
    if not args.validate_only and "PBS_JOBID" not in os.environ and os.environ.get("NEB_FAST_ALLOW_LOCAL")!="1":
        raise RuntimeError("Physics calculations require PBS allocation")
    start=time.perf_counter()
    a=read(args.initial)
    b=read(args.final)
    mobile=sorted(set(args.mobile))
    if not mobile or mobile[0]<0 or mobile[-1]>=len(a):
        raise ValueError("invalid mobile atom indices")
    if len(a)!=len(b) or a.get_chemical_symbols()!=b.get_chemical_symbols():
        raise ValueError("same atoms and atom mapping required")
    if not np.allclose(a.cell.array,b.cell.array) or not np.array_equal(a.pbc,b.pbc):
        raise ValueError("same cell and PBC required")
    if not np.array_equal(a.positions[[j for j in range(len(a)) if j not in mobile]],
                          b.positions[[j for j in range(len(a)) if j not in mobile]]):
        raise ValueError("for this screening mode nonmobile atoms must be identical at endpoints")
    linear=linear_images(a,b,args.images)
    if rmsd_vs(linear[0],linear[-1],mobile)<.1:
        raise ValueError("no meaningful reaction-coordinate motion")
    original=original_selector()
    # Validate the vectorized descriptor against the exact extracted
    # original function on same ASE geometry without loading Pymatgen.
    descriptor_equivalence=None
    if len(a)<=201:
        orig=original.structural_descriptor(LightStructure(a),mobile,original.DESCRIPTOR_NEAREST_FIXED)
        now=descriptor(a,mobile,original.DESCRIPTOR_NEAREST_FIXED)
        descriptor_equivalence=float(np.max(np.abs(orig-now)))
        if descriptor_equivalence>1.e-5:
            raise RuntimeError(f"Vectorized descriptor != original: {descriptor_equivalence}")
    n_E=args.images+(args.images-2)*args.candidates+args.midpoints*(args.images-1)
    if n_E>args.max_energy_calls:raise ValueError(f"MLIP call budget {n_E}>{args.max_energy_calls}")
    base_dir=mobile_delta(a,b,mobile)
    linear_step=max_step(linear,mobile)
    config={
        "initial":str(args.initial),"final":str(args.final),
        "initial_sha256":hashlib.sha256(args.initial.read_bytes()).hexdigest(),
        "final_sha256":hashlib.sha256(args.final.read_bytes()).hexdigest(),
         "source_selector":str(ORIGINAL),"source_sha256":hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
        "lightweight_core":str(CORE),
        "lightweight_core_sha256":hashlib.sha256(CORE.read_bytes()).hexdigest(),
        "original_clustering":"k-medoids: medoid and lowest energy per cluster",
        "original_dp":"per lambda relative energy + 2 eV/A^2 * mobile RMSD^2",
        "variant":"lock_progress + explicit jump/midpoint audit + ASE vectorized descriptor/collisions",
        "n_atoms":len(a),"n_mobile":len(mobile),"mobile_indices":mobile,
        "images":args.images,"random_candidates_per_inner_image":args.candidates,
        "n_outer":1,"random_seed":args.seed,"noise_A":args.noise_A,
        "progress_constrained":args.lock_progress,
        "max_jump_threshold_A":args.max_adjacent_rmsd_A,
        "energy_midpoints_per_segment":args.midpoints,
        "planned_energy_calls":n_E,"model":args.potential,
        "linear_max_jump_A":linear_step,
        "descriptor_max_abs_diff_from_original":descriptor_equivalence,
        "warning":"fixed atomic environment; proxy along prescribed path, NOT an optimized minimum-energy-path or a validated transition state"}
    print("INPUT_VALIDATED",json.dumps(config,indent=2),flush=True)
    if args.validate_only:return
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"results_summary.json").exists():
        raise RuntimeError("Refuse overwriting existing result")
    (args.out/"run_config.json").write_text(json.dumps(config,indent=2)+"\n")
    rng=np.random.default_rng(args.seed)
    counter={"model_energy_calls":0,"model_energy_seconds":0.}
    try:
        calc,metadata=engine_model(args.potential)
        (args.out/"model_metadata.json").write_text(json.dumps(metadata,indent=2,default=str)+"\n")
        reference_energies=[]
        cand_lists=[]
        rejected=0
        for k,ref in enumerate(linear):
            options=[ref]
            if k not in (0,args.images-1):
                for _ in range(args.candidates):
                    options.append(candidate_variant(ref,mobile,base_dir,rng,args.noise_A,args.lock_progress))
            evaluated=[]
            for j,x in enumerate(options):
                metrics=geometric_metrics(x,mobile)
                if metrics["chemical_collision"]:
                    if j==0:
                        raise RuntimeError(f"Linear reference image {k} has atomic collision; cannot establish reliable path")
                    rejected+=1
                    continue
                en=evaluate(x,calc,counter)
                item={
                  "candidate_id":f"l{k}_c{j}",
                  "energy_total_CHGNet_eV":en,  # expected key in original selector
                  "descriptor":descriptor(x,mobile,original.DESCRIPTOR_NEAREST_FIXED),
                  "structure":LightStructure(x),
                  "ase_atoms":x,
                  "collision":metrics["chemical_collision"]}
                evaluated.append(item)
                if j==0:reference_energies.append(en)
            if not evaluated:raise RuntimeError(f"image {k} has no valid candidates")
            reps=original.cluster_candidates(evaluated,original.N_CLUSTERS_PER_LAMBDA)
            # Keep linear baseline as safe fallback candidate; not claimed as original.
            if not any(e is evaluated[0] for e in reps):
                reps.append(evaluated[0])
            cand_lists.append(reps)
            print("IMAGE",k,"valid",len(evaluated),"reps",len(reps),
                  "lowest_e_eV",min(t["energy_total_CHGNet_eV"] for t in evaluated),
                  "MLIP_calls",counter["model_energy_calls"],flush=True)
        chosen,dp_cost=original.select_continuous_path(cand_lists,mobile)
        selected=[c["ase_atoms"].copy() for c in chosen]
        node_E=[float(c["energy_total_CHGNet_eV"]) for c in chosen]
        mid_records=[]
        dense_peak=float(max(node_E))
        for k in range(len(selected)-1):
            v=mobile_delta(selected[k],selected[k+1],mobile)
            for j in range(1,args.midpoints+1):
                t=j/(args.midpoints+1)
                middle=selected[k].copy()
                middle.positions[mobile]=selected[k].positions[mobile]+v*t
                gm=geometric_metrics(middle,mobile)
                if gm["chemical_collision"]:
                    raise RuntimeError(f"Collision along midpoint between images {k}->{k+1}")
                e=evaluate(middle,calc,counter)
                dense_peak=max(dense_peak,e)
                mid_records.append({"segment":k,"frac":t,"relative_energy_eV":e-node_E[0],
                                    "min_contact_A":gm["shortest_mobility_contact_A"]})
        largest_jump=max_step(selected,mobile)
        linear_peak=float(max(reference_energies)-reference_energies[0])
        peak=float(max(node_E)-node_E[0])
        continuous_peak=float(dense_peak-node_E[0])
        selected_out=[
            {"image":k,"lambda":k/(args.images-1),"delta_E_eV":e-node_E[0],
             "reactive0_x_A":float(selected[k].positions[mobile[0],0]),
             "reactive0_y_A":float(selected[k].positions[mobile[0],1]),
             "reactive0_z_A":float(selected[k].positions[mobile[0],2]),
             "source_candidate":chosen[k]["candidate_id"]}
            for k,e in enumerate(node_E)]
        with (args.out/"selected_profile.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(selected_out[0]));w.writeheader();w.writerows(selected_out)
        if mid_records:
            with (args.out/"midpoint_profile.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(mid_records[0]));w.writeheader();w.writerows(mid_records)
        write(args.out/"selected_path.xyz",selected,format="extxyz")
        good=bool(largest_jump<=args.max_adjacent_rmsd_A and
                  np.allclose(selected[0].positions,a.positions) and
                  np.allclose(selected[-1].positions,b.positions))
        summary={
          "n_atoms":len(a),"n_mobile":len(mobile),
          "n_images":len(selected),"n_trajectory_midpoints":len(mid_records),
          "linear_proxy_peak_eV":linear_peak,
          "selected_nodes_proxy_peak_eV":peak,
          "midpoint_checked_proxy_peak_eV":continuous_peak,
          "midpoint_hidden_peak_increment_eV":continuous_peak-peak,
          "max_adjacent_mobile_rmsd_A":largest_jump,
          "max_allowed_jump_A":args.max_adjacent_rmsd_A,
          "linear_max_adjacent_rmsd_A":linear_step,
          "continuity_guard_pass":good,
          "chemistry_collision_pass":True,
          "reaction_progress_projection_enabled":args.lock_progress,
          "same_endpoints":True,
          "selected_vs_linear_peak_difference_eV":peak-linear_peak,
          "DP_objective":float(dp_cost),
          "random_candidates_rejected_collisions":rejected,
          "model_energy_calls":counter["model_energy_calls"],
          "model_energy_seconds":counter["model_energy_seconds"],
          "elapsed_wall_seconds":time.perf_counter()-start,
          "peak_resident_memory_MiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
          "PBS_JOBID":os.environ["PBS_JOBID"],
          "claim_level":"screening proxy of a fixed-substrate, reaction-progress-constrained path; not full reaction barrier or CI-NEB",
          "caution":"Midpoint-only energy audit cannot certify absence of hidden higher saddles; finer probes and substrate relaxation remain relevant."}
        (args.out/"results_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        (args.out/"run_finished.txt").write_text("Screening finished. Check continuity guard and midpoint-hidden peaks.\n")
        print("SCREENING_COMPLETED",json.dumps(summary,indent=2),flush=True)
    except BaseException as exc:
        (args.out/"run_failed.txt").write_text(type(exc).__name__+": "+str(exc)+"\n"+traceback.format_exc())
        raise
if __name__=="__main__":main()
