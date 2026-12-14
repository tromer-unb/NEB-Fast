# AI handoff — NEB Fast repository (v0.1.0)

**Read this file, `README.md`, `docs/methodology.md` and
`docs/reproducibility.md` before changing code or discussing its
scientific claims.**

## Scientific purpose and scope

The original research proposal is to screen atom-mapped reaction pathways
in large atomistic systems with a **small, explicit number of model-energy
evaluations**, for *triage*. The goal is **not** to replace CI-NEB/DFT
saddle-point optimization or to chase hundredths of an eV. A useful path
proxy, simple inputs and reproducible ranking are the priorities.

The low-cost mode fixes the environment except user-chosen mobile atoms.
Optional local-radius atom relaxation exists in the original, extended
Python source but increases force-call cost; it is *not* part of the
17/31/59-call core benchmark. **Do not introduce additional simulations,
amplitude tuning, seed sweeps or new HPC jobs without the researcher
explicitly asking.**

## Working interfaces

- `neb-fast --help`, `neb-fast doctor` — software orientation.
- `neb-fast example list` — three built-in sample systems.
- `neb-fast example li-diffusion` — no-model input validation,
  planned calls = 31 by default.
- `neb-fast indices --initial ... --final ... --mobile 0 --radius 3.5`
  — static HTML/CSV/PNG index viewer. Viewer radius does **not** relax atoms.
- `neb-fast screen --initial ... --final ... --mobile 0 1 --out ...`
  — validates custom mapped endpoints by default.
- Add `--run` to perform actual MLIP energy evaluations (workstation also
  needs `--allow-local`, otherwise run inside scheduler allocation).
- `python scripts/verify_reproduction.py` — verifies exactly 39
  original-core completed runs, inputs, guards, energy budgets and source.
- `python scripts/summarize_results.py` — full Markdown results table.
- `python scripts/regenerate_figures.py` — rebuild manuscript figures
  from archived numerical/atomistic data only.
- `python -m unittest discover -s tests -v` — safe CI-equivalent tests.

## Where the scientific work is kept

The packaged canonical original selector is:
`src/neb_fast/_legacy/benchmarks/GENERALIZACAO_ESCALA_20261213/selection_core_extracted.py`.

The generalized original-cost ASE pipeline is:
`src/neb_fast/_legacy/benchmarks/GENERALIZACAO_ESCALA_20261213/triar_caminho_generalizavel.py`.

The original extended stochastic code, including optional local
optimization radius and per-atom amplitude dictionaries:
`src/neb_fast/_legacy/cases/H/stochastic_source.py`.

The unchanged original MLIP calculator interface:
`src/neb_fast/_legacy/common/direct_neb_engine.py`.

The Python CLI is a **wrapper**, in `src/neb_fast/cli.py`, that sets
`NEB_FAST_ROOT` and enables safe validation-only defaults. It is not a
scientific rewrite of the selector. Do not silently replace the original
additive DP objective with minimax, force-optimized NEB, or other
different selection rules.

## Method

1. User selects mapped initial/final structures and reactive zero-based IDs.
2. A sparse reference path is interpolated between endpoint coordinates.
3. A bounded, seeded ensemble perturbs mobile positions, optionally
   orthogonal to the nominal progress direction.
4. Short-contact filtering precedes model inference.
5. Compact descriptors of mobile fractional positions, mobile pair
   distances and nearest fixed contacts feed k-medoids clustering.
6. Original dynamic programming selects a connected path by relative
   node energies plus squared mobile-RMSD continuity.
7. Endpoint/continuity checks and midpoint energy evaluations produce
   `midpoint_checked_proxy_peak_eV` and exact model call accounting.

For 9 images, 2 candidates per 7 interior layers and 8 edge midpoints,
the planned budget is 9+14+8=31. A 0-candidate control is 17 calls;
6 candidates per layer plan 59 calls. Actual calls can be lower if
geometrically invalid candidates are rejected before inference.

**Critical:** This score is a path-conditioned MLIP proxy, NOT a
mathematically proven minimum path maximum, TS, DFT barrier or true MEP.

## Current completed scientific evidence

Archived under `data/benchmarks/<CASE>/runs/<RUN>/`, with 39 runs
containing `run_config.json`, `results_summary.json`,
`selected_path.xyz`, `selected_profile.csv` and
`midpoint_profile.csv`.

- H₂ dissociation Ag(111) at 974 total atoms: linear 17 calls gives
  1.6450195 eV. Original 31-call selector with seed 17 gives
  1.3059082 eV.
- 12-seed H₂/Ag974 robustness: mean 1.539795 eV, sample SD 0.112920,
  8 of 12 seeds below linear peak, 4 not. Do not cherry-pick the
  best seed or claim a monotonic budget improvement.
- Li lateral diffusion on graphene: 51 / 801 / 3,201 total atoms;
  initial linear proxy ~0.511 eV with fixed carbon host.
- Li permeation through pristine frozen graphene: up to 3,201 atoms,
  rigid-sheet proxy ~12.084 eV, a negative/unfavorable screening channel
  *under the stated artificial rigidity constraint*.
- Large-input replicas grow the number of frozen spectator atoms; they
  demonstrate algorithmic scope, not independently relaxed chemistry
  or cell-size convergence.
- Independent model-matched MACE CI-NEB on the frozen C50 graphene
  reference: ~0.1255 eV with hundreds of energy/force evaluations,
  archived separately at `data/validation/`. It is NOT part of the
  screening budget and does NOT imply DFT accuracy.

## Reproduction of source and plots

`data/index.json` inventories the 39 outputs. For a new case, prepare
two mapped ASE inputs, visually check indices, validate-only, then opt
in to an MLIP known to handle the chemistry. Use source-controlled
results rather than guessing new energies. Do not publish raw model
weights or personal/private cluster records.

All article PDFs, references and editable LaTeX sources are in
`paper/`. The draft has not yet been submitted/accepted. Authors,
funding, institutional affiliations and public dataset DOI need
verified values before submission.

## Publication and GitHub workflow

`main`: stable public. `develop`: integration. New small changes
on `docs/*`, `fix/*`, `feature/*` with PRs to develop. Lightweight
GitHub Actions never performs MLIP/DFT calculations.

If another AI helps with a future paper or release, it should first
verify existing data with `python scripts/verify_reproduction.py`,
read this file, understand the rigorous limitations above, and avoid
unrequested scientific expansion.
