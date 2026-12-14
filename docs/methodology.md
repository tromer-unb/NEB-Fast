# Methodology — what NEB Fast does, and what it does not

NEB Fast is a **NEB-inspired, sparse-candidate path-screening framework**. It
is not an implementation of climbing-image NEB, a converged MEP optimization,
or a first-order saddle-point solver. It is designed to help prioritize
reaction channels before expensive refinements.

![Flow from mapped atomistic endpoints to screened paths](../assets/method-overview.png)

## Inputs and reference path

Two atom-mapped endpoint structures define a prescribed reaction direction.
A user specifies mobile indices `--mobile i j ...`; in low-cost benchmarks,
the other atoms remain frozen. The initial reaction path contains `K`
interpolated images under periodic minimum-image conventions.

At each interior progress coordinate, a reproducible pseudorandom candidate
ensemble perturbs mobile atom positions by bounded distances. The option
`--lock-progress` projects perturbations perpendicular to the reference
displacement direction. Collision checks reject suspect short contacts
before evaluating the MLIP.

## Clustering and selecting a connected sequence

For each candidate, the code builds a compact structural descriptor from
periodic mobile coordinates (sine/cosine of fractional coordinates),
mobile--mobile distances and nearest mobile--fixed contacts. Candidate
ensembles are reduced by **k-medoids** to retain structurally representative
and energetically reasonable choices.

The original implementation then uses **dynamic programming** to choose a
connected path across image layers. The original objective combines the
selected node energies relative to the initial state and a quadratic
mobile-atom displacement continuity term:

```text
J(path) = sum(relative node energies)
        + 2 [eV/Å²] * sum(mobile-RMSD(step)²)
```

This objective **does not directly minimize the maximum energy** between
arbitrary nodes, and it does not use the perpendicular-force projection
employed in conventional NEB optimization.

## Screening peak and validity

For a selected path, the code independently evaluates points between
adjacent selected images and records:

```text
audited_path_peak = max(E(selected nodes and checked midpoints) - E(initial))
```

The result is stored as `midpoint_checked_proxy_peak_eV`. It is a
**model- and path-conditioned energy score**, *not* a certified TS or
converged MEP barrier. Geometric guards check endpoints, maximum adjacent
mobile-atom RMSD, and collisions involving mobile atoms.

A midpoint check is useful but cannot guarantee that a narrower
high-energy feature does not occur between the checked points.

## Planned versus actual computational cost

With `K` reference images, `c` new candidates at every interior
image and `m` checks per adjacent segment:

```text
N_planned = K + (K - 2)*c + (K - 1)*m
```

Typical settings: `K=9`, `m=1` and `c=0/2/6`, producing
17/31/59 planned energy evaluations. A collision rejected before
inference does not increase the *actual* number of model calls.

Large supercells do not increase this number if the same image/candidate
budget is chosen, but the **time and memory per MLIP call do increase**
with the total number of atoms. The initial large-system benchmarks
freeze most spectator atoms; they are not evidence of unconstrained
large-scale saddle-point convergence.

## Optional local substrate relaxation

The extended original Python implementation can relax atoms within a
user-selected `RADIUS_OPT` of the reactive group, using an iterative
force-based optimizer. That feature is separate and consumes extra
evaluations; it is not silently added to the 17/31/59-call budget.
See [local refinement](local-refinement.md).

## Context in the literature

NEB/CI-NEB and optimized string methods remain standard for obtaining
converged paths; surrogate-accelerated NEB, IDPP and graph/sampling
approaches address related but different tasks. NEB Fast's intended
contribution is a **small-budget, flexible, easily specified screening stage**
and auditable MLIP-call accounting for large mapped atomistic inputs.

A fuller literature discussion with DOI-verified citations appears in
[`paper/main.tex`](../paper/main.tex).
