## Purpose
Briefly explain the scientific or documentation need.

## Scope
- [ ] Scientific equations and path-selection algorithm unchanged
- [ ] Inputs/outputs and provenance clearly documented
- [ ] No model weights, secrets, or large temporary calculation outputs committed
- [ ] If numerical results changed, explain the full physical and computational rationale

## Reproducibility
- [ ] `python scripts/verify_reproduction.py` passes
- [ ] `python -m unittest discover -s tests -v` passes
- [ ] Examples validate without model inference
- [ ] New files have suitable license and attribution

## Impact on scientific interpretation
Explain whether the change affects the `midpoint_checked_proxy_peak_eV` metric,
mobile-atom definitions, model assumptions, or evaluation budget.

## Reviewer notes
Link issues, datasets and figures as applicable. Prefer small focused PRs to `develop`.
