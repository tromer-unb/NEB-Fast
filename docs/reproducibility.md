# Reproducibility, archival evidence and numerical provenance

The repository includes **39 complete original-core screening runs** with
raw endpoints, scientific settings, selected XYZ trajectories and recorded
energies. The archive was prepared from the same experimental results used
in the JCTC draft; the GitHub release does not run or regenerate any
physical calculations automatically.

## Audit and summarize entirely offline

```bash
python scripts/verify_reproduction.py
python scripts/summarize_results.py
python -m unittest discover -s tests -v
```

These scripts use the archived input files and JSON summaries. They do
not import MACE/CHGNet, access the network or submit cluster jobs.

The audit checks the original-core source SHA-256 against the recorded
source hash, endpoint SHA-256, geometry guards, planned/actual calls,
the completed path files and H2/Ag(111) seed statistics.

## Directory contract

For a completed case such as `H2_Ag111_Ag972`:

```text
data/benchmarks/H2_Ag111_Ag972/
├── input/
│   ├── initial.xyz
│   ├── final.xyz
│   └── METADATA.json
└── runs/
    ├── budget_n9_c0_s17/
    ├── budget_n9_c2_s17/
    ├── budget_n9_c2_s29/
    └── ... other complete seeds and budgets
        ├── run_config.json
        ├── results_summary.json
        ├── selected_path.xyz
        ├── selected_profile.csv
        ├── midpoint_profile.csv
        └── model_metadata.json
```

The file `data/index.json` contains an auto-derived inventory of
39 complete runs. The numerical data has not been rounded or retuned
for the repository README.

## Main reproducible observations

| System | Setting | Model calls | Audited path energy |
|:--|:--|--:|--:|
| H₂/Ag(111), 974 atoms | linear | 17 | 1.6450 eV |
| H₂/Ag(111), 974 atoms | sparse stochastic, seed 17 | 31 | 1.3059 eV |
| H₂/Ag(111), 974 atoms | stochastic, 12 seeds | 31 each | mean 1.5398 eV |
| Li diffusion/graphene, 51 atoms | linear control | 17 | 0.5108 eV |
| Li permeation/frozen graphene, 3,201 atoms | selected path | 42 actual calls | 12.0840 eV |

Eight of the 12 tested H₂/Ag(111) random seeds gave lower audited
peaks than linear interpolation, while four did not. The method must
not be described as always selecting the lowest barrier.

The large-system benchmarks include periodically replicated,
frozen substrate cells: they establish **algorithmic screening
scalability**, not independent chemical or elastic finite-size
convergence.

## Why the CI-NEB results are in a separate folder

`data/validation/li_diffusion_C50_ci_neb/` contains separate,
out-of-budget converged CI-NEB calculations in the *same MACE model*
with frozen carbon atoms. These require hundreds of energy/force
evaluations and serve only as a reference illustrating the difference
between the screened path peak and a converged saddle-point path.

Do **not** add this CI-NEB cost to the cheap screening algorithm or
claim model-conditioned agreement implies DFT accuracy.

## Recreate the paper figures without re-running MACE

```bash
python scripts/regenerate_figures.py
```

Requires the `.[viz]` extra, and writes to `generated-figures/`
(which is gitignored). Plot source reads the same immutable
`data/benchmarks/` records. The edited manuscript and original
vector figure masters are in `paper/`.

## To reproduce a model inference

First compare the archived `run_config.json`, model metadata,
input SHA-256, software version, float precision, seed and actual
model calls. The original large screening used MACE-MP `medium`
with CPU float32. Different model checkpoints or inference settings
may change energy values. Importantly, **do not execute compute-heavy
3,201-atom cases on a shared login node**.

The full, original release archive remains in the project workstation
for authors. The GitHub repository tracks the original data in an
accessible directory structure rather than duplicating it as a
large binary ZIP inside Git history.

## Machine-readable records

- `data/index.json` — all completed original-core cases and summary fields
- `data/benchmarks/*/runs/*/run_config.json` — per-run input hashes and budgets
- `data/benchmarks/*/runs/*/results_summary.json` — costs and conditional energy peaks
- `data/validation/` — explicitly separate model-matched CI-NEB reference
- `src/neb_fast/_legacy/` — identical original selection and calculator implementation

Please keep new benchmarks reproducible: archive both mapped endpoints,
the model version, the exact mobile indices, seed, call counts, trajectory,
energies and geometry checks.
