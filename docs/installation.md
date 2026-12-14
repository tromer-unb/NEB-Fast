# Installation and environments

NEB Fast separates the **lightweight interface** (atom mapping, input validation,
offline evidence audits) from the **optional MLIP inference backend**. This is
intentional: a user should be able to inspect a reaction before downloading a
large model or submitting an HPC calculation.

## Recommended — conda/mamba

```bash
git clone https://github.com/tromer-unb/NEB-Fast.git
cd NEB-Fast
conda env create -f environment.yml
conda activate neb-fast
neb-fast doctor
neb-fast example li-diffusion
```

The supplied `environment.yml` uses Python 3.11 and the lightweight
scientific/visualization requirements. It does **not** download a pretrained
MLIP model. If preferred, use `mamba env create -f environment.yml`.

## pip + virtual environment

```bash
git clone https://github.com/tromer-unb/NEB-Fast.git
cd NEB-Fast
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[viz]"
neb-fast doctor
```

The editable installation preserves source access for modification. For a
non-editable installation from GitHub use:

```bash
python -m pip install "git+https://github.com/tromer-unb/NEB-Fast.git"
```

This base form is for **validation**; install `.[viz]` to generate index plots
and `.[mace]` (or `.[chgnet]`) to actually evaluate model energies.

Equivalent repository requirement files are provided for users accustomed to `pip install -r`:\n\n```bash\npython -m pip install -r requirements.txt\n# For actual model-energy screening, choose ONE of:\npython -m pip install -r requirements-mace.txt\npython -m pip install -r requirements-chgnet.txt\n```\n\n## Model-specific extras

```bash
# For actual MACE-MP energy evaluations:
python -m pip install -e ".[mace]"

# Alternative calculator backend (CHGNet):
python -m pip install -e ".[chgnet]"
```

The package does not install or redistribute pretrained model weights. MACE-MP
may download the upstream weights on the **first inference**. Download and
cache behavior depends on the installed MACE release. Check upstream
documentation/licensing and validate the model for the elements and bond
environments in your reaction.

GPU use and CUDA-compatible PyTorch builds are controlled by the upstream
backend. The archived benchmark used MACE-MP `medium`, CPU and float32. Do
not assume that mixing new model versions, floating-point precision or
hardware reproduces the original values to the last digit.

The original `direct_neb_engine.py` scientific backend imports optional
`pymatgen`, `pandas` and `matplotlib`; these are included in the
`mace`/`chgnet` extras and are intentionally not required for pure input
validation.

## Environment check

```bash
neb-fast --version
neb-fast doctor
neb-fast example h2-dissociation
python scripts/verify_reproduction.py
```

All four commands avoid MLIP inference. If a Linux distribution prevents
system-wide pip installation (PEP 668), create the virtual environment above;
do not bypass OS package protection.

## Troubleshooting

**`ModuleNotFoundError: mace`** — install `.[mace]` and activate the same
environment used to call `neb-fast`.

**`ModuleNotFoundError: pymatgen`** — the heavy backend extra is not
installed. Pure `--validate-only` does not require it.

**`RuntimeError: Physics calculations require PBS allocation`** — the
scientific source intentionally refuses to run outside a scheduler unless
`--allow-local` is explicitly supplied through the CLI. Do not execute
compute-heavy screening on shared login nodes.

**Wrong atom identities at endpoints** — regenerate the two files with
identical atom ordering and species and inspect with `neb-fast indices`.

**Portability note.** The pip console entry point sets `NEB_FAST_ROOT`
before delegating to the archived scientific core. No re-training or
modification of the original dynamic-programming selector is required.
