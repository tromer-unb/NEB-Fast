# Atom indexing and mapped endpoints

**The mobile atom indices are the heart of the user-facing input.**

NEB Fast uses **zero-based ASE/Python indices**. A mobile list of `0`
selects the first atom. A mobile list `0 1` selects the first two atoms,
not atom IDs 1 and 2 as sometimes displayed in a crystal viewer.

## Visual inspection

```bash
neb-fast indices \
  --initial examples/inputs/h2-dissociation/initial.xyz \
  --final examples/inputs/h2-dissociation/final.xyz \
  --mobile 0 1 --radius 4.0 --out h2_index_map
```

This runs offline and creates `compare_indices.html`,
`all_atom_indices.csv`, `initial_indices.png` and
`final_indices.png`. Each entry includes element symbol and
initial/final coordinates. The selected atoms are highlighted.

For a new system, use the viewer first and copy the listed **index0_Python**
values into `--mobile`. Do not assume that a CIF export from another
program preserves your previous ordering.

## Correct input geometry

The current economical fixed-host path selector checks:
- same element sequence and atom count in both structures;
- equal cell and periodic boundary flags;
- *identical positions* for atoms **outside** the mobile set;
- nontrivial progress for at least one mobile atom.

If the substrate itself reconstructs between endpoints, either extend the
mobile list with the relevant substrate atoms (with increased descriptor
complexity), prepare compatible constrained endpoints, or use an appropriate
separate relaxation/refinement workflow. The current large-scale benchmark
does not demonstrate general substrate reconstruction.

## Mobile indices and radius are different controls

- **`--mobile 0 1`** defines which atoms can move along the inexpensive
  screening path.
- **`--radius 4.0` in the viewer** selects atoms **shown** near the mobile
  group, and does not change any geometry.
- **`RADIUS_OPT=4.0` in the extended legacy source**, if
  `OPT_NEIG=True`, selects nearby atoms eligible for **force-based local
  relaxation**. That is more expensive and excluded from the main benchmark.

See [local radius refinement](local-refinement.md).
