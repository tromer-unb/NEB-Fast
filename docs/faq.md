# Frequently asked questions

### Is NEB Fast a replacement for converged CI-NEB?

No. NEB Fast is a lightweight **screening** stage between user-supplied
mapped endpoints. It returns a connected finite-image path and
a conditional MLIP energy proxy. It does not certify a first-order saddle.

### Can I choose exactly which atoms move?

Yes. Pass zero-based `--mobile` indices, such as `0` for the Li
examples or `0 1` for H₂/Ag. The complimentary environment remains
fixed in the inexpensive mode.

### Can nearby substrate atoms relax within a radius?

The original advanced Python workflow offers optional `RADIUS_OPT`
and `OPT_NEIG` parameters. It consumes extra force evaluations.
The lightweight `neb-fast` CLI does not silently enable it.
See [local refinement](local-refinement.md).

### Why does the index viewer have `--radius`?

That radius selects which neighboring atoms are **shown and labeled**
for user convenience. It never relaxes the substrate.

### Why do the same endpoints need identical fixed atoms?

The current fixed-environment screening mode is conditional on those
coordinates. To model substrate reconstruction, define a different
constraint/mobility setup or use a separate force-based refinement.

### Is the evaluation count independent of atom count?

For a fixed image/candidate/midpoint budget, the **number of model calls**
is prescribed. The cost of each call still grows with system size.

### How reliable are random seeds?

They sample different paths. In archived H₂/Ag(111) tests, eight
of twelve 31-call seeds improved upon the 17-call interpolation,
four did not. For close ranking decisions, consider multiple seeds.

### Why are the rigid-graphene permeation peaks so large?

Those values screen Li passage through a **frozen, pristine sheet**.
They do not represent a physically relaxed defect-assisted permeation
mechanism or a converged activation energy.

### Does installation require DFT, VASP, GPAW or an MLIP?

Pure input validation, indexing and data audit do not require any
MLIP and never use DFT. Actually evaluating path energies needs
a compatible pretrained MACE-MP or CHGNet installation.

### Is the paper already published?

No. `paper/` contains an editable JCTC-style **draft** with
supporting information; author and public dataset DOI fields
must be completed before any submission.
