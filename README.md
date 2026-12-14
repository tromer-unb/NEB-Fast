<p align="center">
  <img src="assets/neb-fast-banner.svg" width="100%" alt="NEB Fast — sparse reaction-path screening on large atomistic systems">
</p>

<p align="center">
  <a href="https://github.com/tromer-unb/NEB-Fast/actions/workflows/ci.yml"><img src="https://github.com/tromer-unb/NEB-Fast/actions/workflows/ci.yml/badge.svg" alt="Lightweight CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-148a91.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-226e9b.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Research-screening%20tool-ec9d42.svg" alt="Research screening tool">
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/Cite-NEB%20Fast-304c66.svg" alt="Cite software"></a>
</p>

<p align="center"><strong>Reaction-path screening with few model evaluations — without optimizing an entire NEB band.</strong></p>

**NEB Fast** is a lightweight, NEB-inspired framework for rapidly exploring candidate reaction pathways in **large atomistic systems**. Provide two atom-mapped endpoint structures, select the atoms involved in the reaction, and screen a small ensemble of energetically evaluated configurations. A graph-based selector constructs a geometrically consistent path and checks intermediate energies.

The goal is **quantitatively useful triage**, not exact saddle-point convergence. A reported value is an **MLIP-dependent, path-conditioned energy proxy**; it must not be represented as a fully optimized minimum-energy-path (MEP) or transition-state barrier.

<p align="center">
  <img src="assets/atomistic-systems.png" width="94%" alt="Li diffusion, Li permeation and H2 dissociation initial and final atomistic configurations">
</p>

## Highlights

- **Small, explicit evaluation budget.** A common nine-image protocol uses **17 calls** for an interpolation-only control or **31 calls** when sampling 14 additional interior candidates and checking eight midpoints.
- **Transparent user inputs.** Specify initial/final structures, zero-based mobile atom indices, number of images, displacement amplitude, potential and random seed.
- **Large atomistic models.** Archived input benchmarks include up to **3,201 atoms**, with the spectator environment fixed during economical screening.
- **Physical and numerical checks.** Collision filtering, image continuity, endpoint preservation and midpoint-energy audits.
- **Reproducible evidence.** **39 completed original-core screening runs**, with XYZ trajectories, configurations, energy profiles and checks.
- **Model-flexible selection.** The screening logic is independent of the calculator. MACE-MP and CHGNet entry points exist; **the user must validate the model for the chemistry**.
- **Optional local refinement.** The original extended Python source supports relaxation of atoms near a chosen reactive subset within a radius; this more expensive step is **separate** from the 17/31-call screening budget.

## Install

**From the GitHub source, using pip** (lightweight validation and visualization):

```bash
git clone https://github.com/tromer-unb/NEB-Fast.git
cd NEB-Fast
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[viz]"
neb-fast doctor
```

**Using conda:**

```bash
git clone https://github.com/tromer-unb/NEB-Fast.git
cd NEB-Fast
conda env create -f environment.yml
conda activate neb-fast
neb-fast doctor
```

Alternatively, use `python -m pip install -r requirements.txt` for the lightweight setup; `requirements-mace.txt` and `requirements-chgnet.txt` select the respective optional calculators. The base environment can inspect atom indices and validate examples **without downloading a pretrained model**. To compute MLIP energies, install the corresponding optional dependencies:

```bash
# MACE-MP screening; first use may download official model weights
python -m pip install -e ".[mace]"

# OR: CHGNet calculator interface
python -m pip install -e ".[chgnet]"
```

For CUDA/PyTorch installations, see the upstream instructions first. We do not distribute pretrained model checkpoints. See [installation and model configuration](docs/installation.md) for HPC and troubleshooting.

## First use — zero model evaluations

```bash
neb-fast example list
neb-fast example li-diffusion
neb-fast example h2-dissociation --seed 17
```

The default mode **only validates** input files, atom indices and the planned call budget. A typical input check reports 51 atoms, a mobile set of `[0]`, nine images and **31 planned energy evaluations**. Nothing is optimized or downloaded during validation.

To visually inspect zero-based atom IDs before constructing your own input:

```bash
neb-fast indices \
  --initial examples/inputs/li-diffusion/initial.xyz \
  --final   examples/inputs/li-diffusion/final.xyz \
  --mobile 0 --radius 3.5 --out atom_indices
```

Open `atom_indices/compare_indices.html` to view initial/final structures and the atom table. **The viewer's `--radius` controls display only, not relaxation.**

## Run a screen when compute is available

Install `.[mace]` and explicitly opt in to model inference:

```bash
# Local workstation (not on a shared cluster login node):
neb-fast example li-diffusion \
  --run --allow-local --seed 17 \
  --images 9 --candidates 2 --out results/li-diffusion
```

The corresponding model-evaluation budget is

```text
9 reference images + 7 interior images × 2 candidates
                   + 8 midpoint checks = 31 planned evaluations
```

For **your own reaction**, supply matched endpoints and selected atom IDs:

```bash
# Safe default: validate the custom input without running MACE
neb-fast screen \
  --initial initial.xyz --final final.xyz \
  --mobile 0 1 --out results/my-path \
  --images 9 --candidates 2 --noise-A 0.18 \
  --seed 17 --lock-progress \
  --max-adjacent-rmsd-A 0.8 --midpoints 1

# To run the validated input on a workstation, repeat with --run --allow-local.
# On LCCMat or another HPC cluster, submit the same run INSIDE a scheduler job.
```

The frozen-environment mode requires **exactly matched atom ordering, species, simulation cell and fixed-atom endpoint coordinates**. Consult [the five-step tutorial](docs/quickstart.md), [atom indexing](docs/atom-indexing.md) and [PBS/HPC guide](docs/hpc.md).

## What was investigated?

| Atomistic process | System sizes | Mobile IDs (0-based) | Example audited peak |
|:--|:--|:--|--:|
| H₂ dissociation on Ag(111) | 29–974 atoms | `0 1` | 1.3059 eV, 974 atoms, seed 17, 31 calls |
| Li lateral diffusion on graphene | 51–3,201 atoms | `0` | 0.5108 eV, 51 atoms, 17 calls |
| Li passage through rigid graphene | 51–3,201 atoms | `0` | 12.0840 eV, 3,201 atoms, 42 actual calls |

All listed energies are **sampled MLIP path maxima relative to the initial state** under the stated constraints, **not converged activation barriers**. The large cells use replicated, frozen host structures to examine computational scaling; they are not independent demonstrations of fully relaxed large-system reaction chemistry.

<p align="center">
  <img src="assets/method-overview.png" width="94%" alt="NEB Fast screened reaction-path workflow with atomistic examples">
</p>

For H₂/Ag(111) with 974 atoms, 31-call screening reduced the measured path peak from **1.6450 eV** for direct interpolation to **1.3059 eV** for seed 17. Across **12 random seeds**, eight improved on the 17-call control and four did not. Results are reported honestly, including null improvements and seed variability.

<p align="center">
  <img src="assets/energy-profiles.png" width="88%" alt="Path energy profiles for Li on graphene and H2 on Ag111">
</p>

**Interpretation:** NEB Fast is a **first-pass ranking and geometry screening method**. When high-precision kinetics or a verified transition state is needed, follow up on selected candidates with properly converged NEB/CI-NEB, local relaxation, DFT or other validated tools.

## Reproduce every archived example — without running calculations

```bash
python scripts/verify_reproduction.py
python scripts/summarize_results.py
python -m unittest discover -s tests -v
```

The repository includes the **39 original-core completed runs** under `data/benchmarks/`, including `initial.xyz`, `final.xyz`, `run_config.json`, `results_summary.json`, `selected_path.xyz` and both image and midpoint energy profiles. A separate `data/validation/` area holds an out-of-budget frozen-carbon MACE CI-NEB comparison.

CI runs **only cheap validation, geometry and archival-integrity tests**. It never launches DFT, downloads a pretrained model, evaluates MACE/CHGNet or submits PBS jobs.

See [reproducibility and provenance](docs/reproducibility.md), [methodology](docs/methodology.md) and [the JCTC manuscript draft](paper/README.md).

## Repository layout

```text
NEB-Fast/
├── assets/                  Original SVG logo, banner and visual previews
├── src/neb_fast/            Installable CLI and preserved scientific selector
│   ├── cli.py
│   ├── demo_data/           Bundled minimal Li and H2 test structures
│   └── _legacy/             Documented original screen/selector/MLIP engine
├── examples/inputs/         Ready-to-edit, small mapped endpoints
├── data/
│   ├── benchmarks/         39 completed original-core screening runs
│   └── validation/         Separate, expensive CI-NEB reference
├── scripts/                 Offline audits and result summaries
├── tests/                   Lightweight, no-inference unit checks
├── docs/                    Tutorials, installation, HPC and science
├── paper/                   Editable manuscript, SI, bibliography, figures
└── .github/                 Lightweight CI, issue/PR templates, CODEOWNERS
```

## Citation, contribution and status

This repository is a **research-preview implementation**, version **0.1.0**. The associated JCTC manuscript is a draft and has **not** been claimed as published. Please cite the software according to [`CITATION.cff`](CITATION.cff); journal metadata and a dataset DOI will be added when available.

Contributions are welcome through [issues](https://github.com/tromer-unb/NEB-Fast/issues) and [pull requests](CONTRIBUTING.md). The workflow uses `main` (stable), `develop` (integration) and short-lived `feature/*`, `fix/*`, `docs/*` branches. See [development workflow](docs/development.md).

Distributed under the repository's [MIT license](LICENSE). Pretrained MLIP weights and third-party datasets retain their respective licenses.
