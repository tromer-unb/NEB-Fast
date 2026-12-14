# Development, branches, review and releases

NEB Fast separates scientific changes from user-interface work.
Source and data provenance must remain auditable as new features
are discussed.

## Branches

- **`main`** — stable public tree: user documentation, scientific
  original-core data, packaged interface and passing lightweight CI.
- **`develop`** — integration branch for reviewed changes before
  promotion to the public stable release.
- **`feature/<topic>`** — short-lived implementation branches.
- **`fix/<topic>`** — focused bug fixes.
- **`docs/<topic>`** — documentation and artwork changes.
- **`release/<version>`** — optional review/stabilization branch.

```bash
git clone https://github.com/tromer-unb/NEB-Fast.git
cd NEB-Fast
git switch develop
git pull --ff-only
git switch -c docs/improve-tutorial
# modify and test files
git add docs/
git commit -m "docs: clarify input mapping and tutorial"
git push -u origin docs/improve-tutorial
# Open a pull request targeting develop.
```

After review and CI, periodically propose `develop -> main`
for a tagged release. Protect `main` through GitHub
**Settings → Branches / Rulesets**, requiring pull-request
reviews and the `Lightweight validation` checks.
Administration of those settings may require the repository
owner to enable them in the GitHub UI.

## Testing before a pull request

```bash
python -m pip install -e ".[viz]"
python -m unittest discover -s tests -v
python scripts/verify_reproduction.py
neb-fast example li-diffusion
neb-fast example h2-dissociation
```

**Tests must never download pretrained model weights** or execute MLIP
inference. Constrained validation, scientific metadata checks,
example input parsing and documentation are suitable for CI.

Scientific benchmark changes require explicit rationale and
reproducible output records including atom mapping, model
version, random seed, active mobile subset, image count, actual
potential-energy calls, model-conditional peak and continuity
checks. Existing archived results are immutable evidence,
not a training set to overwrite.

## Release checklist

1. Confirm the original-core scientific selector source hash is
   unchanged or justify the change in a separate scientific PR.
2. Pass all tests and independent reproducer integrity checks.
3. Check the conda and pip installation examples.
4. Review license and third-party model attribution.
5. Update `CITATION.cff` and the manuscript metadata when
   a public DOI or peer-reviewed citation is available.
6. Merge reviewed code into `main`, tag `vX.Y.Z`, and describe
   numerical reproducibility and physical limitations in the release notes.

The current repository is a **research preview (v0.1.0)**.
A paper draft is tracked separately and must not be described
as peer-reviewed or accepted until publication.
