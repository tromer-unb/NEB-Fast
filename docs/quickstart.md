# A five-step tutorial: from atoms to a screening path

This tutorial can be completed **without a model**, up to the optional final
energy-evaluation step. It is intended to be accessible to users of ASE, VESTA,
pymatgen and conventional atomistic workflows.

![Three benchmark reactions](../assets/atomistic-systems.png)

## 1. Choose your chemical process

Use the bundled `li-diffusion`, `li-permeation` or
`h2-dissociation` examples for a first input check.

```bash
neb-fast example list
```

For a new reaction, prepare **two mapped structures**:
`initial.xyz` and `final.xyz`. Extended XYZ, CIF and other formats
readable by ASE can be used. Both inputs must have the same number of atoms,
species ordering, cell and periodicity. **Fixed environment atom positions
must agree exactly** in the current sparse-screening mode.

## 2. Identify the mobile atoms by index

```bash
neb-fast indices \
  --initial examples/inputs/li-diffusion/initial.xyz \
  --final examples/inputs/li-diffusion/final.xyz \
  --mobile 0 --radius 3.5 --out index_maps/li
```

Open `index_maps/li/compare_indices.html` to inspect annotated initial/final
atom projections and the scrollable index table. The viewer exports a CSV
containing both **zero-based Python indices** and **one-based labels** to
avoid confusion. In the Li examples, index 0 is the Li atom; in the H₂
example indices 0 and 1 are the two H atoms.

Here `--radius 3.5` is **only an index viewer display radius**; it never
relaxes atoms. See [local radius refinement](local-refinement.md) for the
separate, more expensive option.

## 3. Validate the job before using a model

```bash
neb-fast example li-diffusion --seed 17 --images 9 --candidates 2
```

This validates the atom mapping, the reaction coordinate and the planned
energy-call budget **without using MACE, CHGNet, DFT or the HPC scheduler**.

For custom inputs:

```bash
neb-fast screen \
  --initial initial.xyz --final final.xyz \
  --mobile 0 1 --out results/my-reaction \
  --images 9 --candidates 2 --noise-A 0.18 \
  --midpoints 1 --seed 17 \
  --max-adjacent-rmsd-A 0.8 --lock-progress
```

The `screen` command also validates by default. **No model calls occur
until `--run` is explicitly supplied.**

## 4. Estimate the budget

For nine reference images, two extra stochastic candidates per seven
interior images and one energy check per eight image interval:

```text
9 + (7 × 2) + 8 = 31 planned model-energy evaluations
```

For a direct-interpolation control, set `--candidates 0` (17 calls).
For larger exploration, `--candidates 6` plans 59 calls. Actual
evaluations can be fewer if geometry rejects candidates before inference.

## 5. Run only after validation, then inspect the results

Install `.[mace]` and opt in explicitly. On a workstation:

```bash
neb-fast example li-diffusion \
  --run --allow-local --out results/li-diffusion
```

For HPC, use the [PBS example](hpc.md) and run inside an allocation without
`--allow-local`.

Outputs include `run_config.json`, `results_summary.json`,
`selected_path.xyz`, `selected_profile.csv`,
`midpoint_profile.csv` and `model_metadata.json`.

Inspect three things before ranking reactions: (1) the **trajectory geometry**,
(2) the **actual model-energy calls** and geometry guards, and (3) the
**midpoint-audited, initial-state-relative path peak**. The final value is a
*screening proxy*, not proof of an optimized transition state. Strongly
unfavorable processes may be discarded; close alternatives merit
replicate seeds or conventional CI-NEB follow-up.

Next: [methodology](methodology.md) · [reproducibility](reproducibility.md).
