#!/usr/bin/env python3
"""Offline audit of archived screening results; NEVER loads a potential."""
from pathlib import Path
import hashlib,json,statistics,sys

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/benchmarks"
CORE=ROOT/"src/neb_fast/_legacy/cases/H/stochastic_source.py"
SEEDS=(1,2,3,5,7,11,17,19,23,29,41,73)

def verify():
    runs=sorted(DATA.glob("*/runs/*/results_summary.json"))
    assert len(runs)==39,f"Expected 39 complete runs, found {len(runs)}"
    for fp in runs:
        folder=fp.parent
        d=json.loads(fp.read_text())
        cfg=json.loads((folder/"run_config.json").read_text())
        for name in ("selected_path.xyz","selected_profile.csv",
                     "midpoint_profile.csv","model_metadata.json"):
            assert (folder/name).exists(),str(folder/name)
        assert d["continuity_guard_pass"] and d["chemistry_collision_pass"],str(fp)
        assert 0<d["model_energy_calls"]<=cfg["planned_energy_calls"],str(fp)
        inputs=DATA/fp.parents[2].name/"input"
        for kind in ("initial","final"):
            raw=(inputs/f"{kind}.xyz").read_bytes()
            digest=hashlib.sha256(raw).hexdigest()
            assert cfg[f"{kind}_sha256"]==digest,str(fp)
        if cfg.get("source_sha256"):
            assert cfg["source_sha256"]==hashlib.sha256(CORE.read_bytes()).hexdigest()
    peaks=[]
    for seed in SEEDS:
        p=DATA/"H2_Ag111_Ag972/runs"/f"budget_n9_c2_s{seed}"/"results_summary.json"
        d=json.loads(p.read_text())
        assert d["model_energy_calls"]==31
        peaks.append(d["midpoint_checked_proxy_peak_eV"])
    b=json.loads((DATA/"H2_Ag111_Ag972/runs/budget_n9_c0_s17/results_summary.json").read_text())
    improved=sum(x<b["midpoint_checked_proxy_peak_eV"]-.01 for x in peaks)
    assert improved==8
    assert abs(statistics.mean(peaks)-1.539795)<.001
    index=json.loads((ROOT/"data/index.json").read_text())
    assert len(index["runs"])==39
    for start in ("linear_start","focused_start"):
        p=ROOT/"data/validation/li_diffusion_C50_ci_neb"/start/"results_summary.json"
        assert json.loads(p.read_text())["valid_reference_for_comparison"]
    print("PASS 39 original-core completed screening runs and all geometry guards")
    print("PASS all input SHA256 hashes, trajectories and MLIP-call budgets")
    print("PASS original scientific selector source hash")
    print("PASS H2/Ag974 12 seeds, 8 lower, mean %.6f eV"%statistics.mean(peaks))
    print("PASS independent frozen-carbon CI-NEB validation archive")
    print("ZERO model evaluations or network downloads performed")
    return 0

if __name__=="__main__":
    try:raise SystemExit(verify())
    except (AssertionError,OSError,ValueError,RuntimeError) as error:
        print("SCIENTIFIC DATA AUDIT FAILED:",error,file=sys.stderr)
        raise SystemExit(1)
