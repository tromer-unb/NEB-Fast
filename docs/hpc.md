# HPC usage: PBS batch examples

NEB Fast is well suited to evaluating small numbers of MLIP configurations
for large structures. However, a single model call still takes
system-size-dependent time and memory. **Do not run the 3,201-atom
benchmarks on shared login nodes.**

## PBS example

A generic PBS script is provided in [`examples/pbs_screen.pbs`](../examples/pbs_screen.pbs).
Check your site's queue, walltime, paths, module environment and
core/memory limits before submitting it.

```bash
# From a PBS-compatible compute environment:
qsub examples/pbs_screen.pbs
```

The script activates a preinstalled `neb-fast` conda environment and
runs **one** 51-atom example with nine images and two candidates per
interior image. It does not start a parameter sweep or array job.

For user-selected endpoints, replace the invocation with:

```bash
neb-fast screen \
  --initial inputs/initial.xyz --final inputs/final.xyz \
  --mobile 0 1 --images 9 --candidates 2 \
  --noise-A 0.18 --seed 17 --midpoints 1 \
  --lock-progress --max-energy-calls 31 \
  --out results/my-reaction --run
```

On a genuine PBS allocation `PBS_JOBID` is present and
`--allow-local` is unnecessary. The local opt-in flag must
**never** be used to evade a compute cluster's scheduler policy.

## Keeping results safe

Use a new output directory for each seed and model version.
The CLI refuses to overwrite an existing output directory when
`--run` is provided.

Record PBS stdout/stderr, environment/module versions, selected
model name/checkpoint, precision, wall time, RAM, sample seed and
expected versus actual model calls. Store the results under your
HPC project output path, then copy the scientific files to the
reproducibility dataset.

## Why GitHub Actions does not evaluate a potential

Continuous integration is meant to catch broken packaging,
invalid endpoint mapping and damaged archived data cheaply.
A GPU/CPU model inference step in CI would download large
weights, add cost and conflate software correctness with a
model's physical accuracy. The public workflow therefore
uses only `.[viz]` and lightweight `unittest` tests.
