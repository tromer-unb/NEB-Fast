# Optional local-radius refinement — separate from sparse screening

The project's original, extended Python workflow provides a second stage
in which atoms within a radius of the reactive group can relax.

**This is not enabled in the fixed-budget 17/31/59-call benchmarks.**
Relaxation requires repeated model **force** evaluations and must
be counted and reported independently.

## Extended-source interface

The original file is retained unchanged for scientific provenance:

`src/neb_fast/_legacy/cases/H/stochastic_source.py`

The user-adjustable configuration includes:

```python
IND_INI = {0: 0.10}       # zero-based mobile index -> initial perturbation Å
IND_FIN = {0: 0.10}       # corresponding final-state index -> perturbation Å

OPT_NEIG = False          # change to True only for optional extra optimization
RADIUS_OPT = 3.5         # Å around mobile species (only when OPT_NEIG=True)
OPT_MODE = "mobile_com_fixed_and_neighbors"
```

Documented original `OPT_MODE` choices include:

- `neighbors_only` — optimize selected nearby environmental atoms;
- `mobile_and_neighbors` — optimize mobile atoms and nearby environment;
- `mobile_com_fixed_and_neighbors` — retain the mobile-group center
  of mass while optimizing local geometry.

This advanced workflow has additional model, optimizer, geometry and
output settings and expects inputs compatible with the extended
source. Do not assume it is exactly the same CLI or evaluation budget
as `neb-fast screen`. Refer to the source configuration before
enabling it for a new chemistry.

## Why a local radius is physically meaningful

If a Li atom diffuses across a rigid slab, a frozen-host path provides
a fast ranking score. If the mechanism requires substantial
reconstruction, allowing nearby atoms to relax may reduce
overestimated peaks or change the mechanism. The region should be
defined relative to the actual reactive atoms, never by an arbitrary
globally fixed set unrelated to the local chemistry.

The radius, force-convergence tolerance, number of relaxed atoms and
additional model calls must be reported to make comparisons fair.

## Two radii with distinct meanings

The visualization command `neb-fast indices --radius 3.5`
**only highlights atoms in the index viewer**. It does not
run a relaxation. The advanced `RADIUS_OPT = 3.5` source setting
**may enable local optimization** if `OPT_NEIG=True`.

For simple, inexpensive triage the recommendation is to first
run `neb-fast screen` with an explicitly chosen mobile subset;
reserve local refinement for important or ambiguous candidates.
