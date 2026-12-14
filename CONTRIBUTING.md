# Contributing to NEB Fast

Thank you for contributing to an open, reproducible atomistic-screening tool.
NEB Fast prioritizes **simple inputs, small evaluation budgets, clean provenance
and scientifically accurate claims** over exhaustive numerical barrier fitting.

## Development branches

**`main`** is the stable public branch. **`develop`** is the integration
branch. Open a focused `feature/<short-name>`, `fix/<short-name>` or
`docs/<short-name>` branch from `develop`; submit a PR back to
`develop`. Maintainers periodically review and merge `develop` into `main`
for a tagged release. Avoid direct commits to `main`.

## Before requesting review

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz,dev]"
python -m unittest discover -s tests -v
python scripts/verify_reproduction.py
neb-fast example li-diffusion
```

These tests never load a pretrained MACE model. Do not add simulations or model
downloads to CI. If a new scientific benchmark is essential, supply a separately
approved, documented run protocol and an auditable output record.

New test data must preserve the model/potential version, atom mapping, random
seed, initial and final structures, actual model-energy call count, geometry
validity and reference energy definition. Do not label a selected-path proxy
as a converged transition state or minimum-energy path.

Please follow the issue and pull-request templates. Respect model/distribution
licenses, and never commit credentials, private structures or large checkpoints.
