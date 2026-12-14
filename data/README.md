# Reproducibility datasets

**39 complete original-core screening runs** are stored under `benchmarks/<case>/runs/<run>/`. Every run includes numerical summaries, configuration, path images/XYZ and energies. The `validation/` directory contains a **separately computed** MACE CI-NEB reference for frozen-carbon Li migration; it is outside the 17/31/59-evaluation screening budget.

Start with `python scripts/verify_reproduction.py` and `python scripts/summarize_results.py`. These perform **no model inference**.

The local input arrays are replicated frozen substrates: atom counts up to 3,201 demonstrate computational-scale feasibility, not physical MEP convergence. The reported peaks are model-dependent, sampled path maxima rather than TS barriers.
