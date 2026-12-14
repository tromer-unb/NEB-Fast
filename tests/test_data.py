"""Archived evidence tests. No MACE, CHGNet, or force calculations."""
from pathlib import Path
import json,subprocess,sys,unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/benchmarks"

class ArchiveTests(unittest.TestCase):
    def test_39_archived_runs(self):
        self.assertEqual(len(list(DATA.glob("*/runs/*/results_summary.json"))),39)
    def test_3201_atom_case(self):
        files=list((DATA/"Li_graphene_C3200/runs").glob("*/results_summary.json"))
        self.assertTrue(files)
        self.assertTrue(any(json.loads(f.read_text())["n_atoms"]==3201 for f in files))
    def test_h2_proxy(self):
        d=json.loads((DATA/"H2_Ag111_Ag972/runs/budget_n9_c2_s17/results_summary.json").read_text())
        self.assertEqual(d["model_energy_calls"],31)
        self.assertAlmostEqual(d["midpoint_checked_proxy_peak_eV"],1.305908203125,places=5)
    def test_reproduction_audit(self):
        r=subprocess.run([sys.executable,str(ROOT/"scripts/verify_reproduction.py")],
            cwd=ROOT,capture_output=True,text=True,timeout=35)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn("ZERO model evaluations",r.stdout)

if __name__=="__main__":unittest.main()
