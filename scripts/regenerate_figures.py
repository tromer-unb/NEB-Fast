#!/usr/bin/env python3
"""Regenerate paper-quality PDF/PNG from archived evidence; NO model inference."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for name in ('make_figures.py','make_si_figures.py'):
    cmd=[sys.executable,str(ROOT/'scripts/plot'/name)]
    print('Running offline figure generator:',name,flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)
print('Publication plots saved under',ROOT/'generated-figures')
