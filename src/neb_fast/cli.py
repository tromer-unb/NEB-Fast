"""User-facing, safety-conscious commands around the preserved scientific core."""
from __future__ import annotations
from pathlib import Path
import argparse
import importlib.util
import os
import subprocess
import sys
from . import __version__

ROOT = Path(__file__).resolve().parent / "_legacy"
SCI = ROOT / "benchmarks" / "GENERALIZACAO_ESCALA_20261213"
DEFAULT_NOISE = "0.18"
EXAMPLES = {
    "li-diffusion": ("Lateral Li migration above graphene (51 atoms)", [0]),
    "li-permeation": ("Li passage through frozen pristine graphene (51 atoms)", [0]),
    "h2-dissociation": ("H2 dissociation above frozen Ag(111) (29 atoms)", [0, 1]),
}

def _invoke(script: Path, argv: list[str], *, model_run: bool, allow_local: bool) -> int:
    env = os.environ.copy()
    env["NEB_FAST_ROOT"] = str(ROOT)
    if allow_local:
        env["NEB_FAST_ALLOW_LOCAL"] = "1"
    print("NEB Fast | " + ("MODEL EVALUATION" if model_run else "VALIDATE / VISUALIZE ONLY"),
          flush=True)
    return subprocess.run([sys.executable, str(script), *argv], env=env, check=False).returncode

def _screen(argv: list[str]) -> int:
    model_run = "--run" in argv
    allow_local = "--allow-local" in argv
    argv = [a for a in argv if a not in ("--run", "--allow-local")]
    if "--help" in argv or "-h" in argv:
        return _invoke(SCI / "triar_caminho_generalizavel.py", ["--help"],
                       model_run=False, allow_local=False)
    if "--out" not in argv:
        argv += ["--out", str(Path.cwd() / "neb-fast-output")]
    if "--noise-A" not in argv:
        argv += ["--noise-A", DEFAULT_NOISE]
    if not model_run and "--validate-only" not in argv:
        argv.append("--validate-only")
    if model_run and "--validate-only" in argv:
        print("Error: --run and --validate-only are mutually exclusive", file=sys.stderr)
        return 2
    if model_run and "--out" in argv:
        dest = Path(argv[argv.index("--out")+1])
        if dest.exists():
            print(f"Refusing to overwrite existing result directory: {dest}", file=sys.stderr)
            return 2
    return _invoke(SCI / "triar_caminho_generalizavel.py", argv,
                   model_run=model_run, allow_local=allow_local)

def _example(argv: list[str]) -> int:
    if argv and argv[0] == "list":
        print("Bundled examples (no model downloads required to validate):")
        for name, (description, mobile) in EXAMPLES.items():
            print(f"  {name:19} {description}; mobile={mobile}")
        return 0
    p = argparse.ArgumentParser(prog="neb-fast example",
         description="Try an atom-mapped example. Only input validation runs by default.")
    p.add_argument("case", choices=EXAMPLES)
    p.add_argument("--images", type=int, default=9)
    p.add_argument("--candidates", type=int, default=2)
    p.add_argument("--midpoints", type=int, default=1)
    p.add_argument("--noise-A", type=float, default=.18)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", default=None)
    p.add_argument("--potential", default="MACE_MP", choices=("MACE_MP","CHGNET"))
    p.add_argument("--run", action="store_true",
                   help="Explicitly enable model energy evaluations")
    p.add_argument("--allow-local", action="store_true",
                   help="Permit non-PBS execution on a machine you control")
    a = p.parse_args(argv)
    inputs = Path(__file__).resolve().parent / "demo_data" / a.case
    out = a.out or f"neb-fast-output/{a.case}-seed{a.seed}"
    mobile = EXAMPLES[a.case][1]
    budget = a.images + (a.images - 2)*a.candidates + (a.images - 1)*a.midpoints
    print(f"Example: {a.case}; mobile (zero-based) = {mobile}; "
          f"planned energy evaluations = {budget}",flush=True)
    cmd = ["--initial",str(inputs/"initial.xyz"),"--final",str(inputs/"final.xyz"),
           "--mobile",*[str(i) for i in mobile], "--out",out,
           "--images",str(a.images),"--candidates",str(a.candidates),
           "--midpoints",str(a.midpoints),"--noise-A",str(a.noise_A),
           "--seed",str(a.seed),"--max-energy-calls",str(budget),
           "--max-adjacent-rmsd-A","0.8","--lock-progress",
           "--potential",a.potential]
    if a.run:cmd += ["--run"]
    if a.allow_local:cmd += ["--allow-local"]
    return _screen(cmd)

def _doctor() -> int:
    print(f"NEB Fast {__version__} | Python {sys.version.split()[0]}")
    print(f"Scientific source: {SCI}")
    for name in ("numpy","ase","matplotlib","pymatgen","pandas","mace","chgnet"):
        available = importlib.util.find_spec(name) is not None
        print(f"{name:12s} {'available' if available else 'not installed (optional for some commands)'}")
    print("No pretrained model loaded or downloaded.")
    return 0

def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h","--help"):
        print("""NEB Fast — low-cost atomistic reaction-path screening

Commands:
  neb-fast doctor                  Check environment (no model download)
  neb-fast example list            List bundled Li and H2 examples
  neb-fast example li-diffusion    Validate a 51-atom Li input, zero model calls
  neb-fast indices --help         Visualize zero-based atom indices
  neb-fast screen --help          Inspect scientific screening options

Safety: 'screen' and 'example' validate ONLY unless you explicitly add --run.
For local model evaluations, also add --allow-local. On clusters use a PBS job.
The outputs are MLIP path-conditioned screening peaks, not converged NEB barriers.
""")
        return 0
    if args[0] in ("-V","--version"):
        print(__version__)
        return 0
    if args[0] == "doctor":return _doctor()
    if args[0] == "example":return _example(args[1:])
    if args[0] == "screen":return _screen(args[1:])
    if args[0] == "indices":
        return _invoke(ROOT/"tools"/"show_atom_indices.py",args[1:],
                       model_run=False,allow_local=False)
    print(f"Unknown command: {args[0]!r}. Run 'neb-fast --help'.",file=sys.stderr)
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
