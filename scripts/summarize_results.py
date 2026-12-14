#!/usr/bin/env python3
"""Print a Markdown table directly from archived JSON results; completely offline."""
from pathlib import Path
import json
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]/"data/benchmarks"
out=defaultdict(list)
for p in sorted(ROOT.glob("*/runs/*/results_summary.json")):
    d=json.loads(p.read_text())
    out[p.parents[2].name].append((p.parent.name,d["n_atoms"],d["model_energy_calls"],
        d["midpoint_checked_proxy_peak_eV"],d["continuity_guard_pass"] and d["chemistry_collision_pass"]))
print("| System | Run | Atoms | Energy calls | Audited path peak (eV) | Geometry |")
print("|:--|:--|--:|--:|--:|:--|")
for case,rows in sorted(out.items()):
    for run,n,calls,peak,guard in sorted(rows):
        print(f"| {case} | {run} | {n:,} | {calls} | {peak:.6f} | {'pass' if guard else 'FAIL'} |")
print("\n**Meaning:** MLIP path-conditioned screening peak, not a converged activation barrier.")
