"""Lightweight CLI tests — no potential loading or downloads."""
from pathlib import Path
import os,subprocess,sys,tempfile,unittest

ROOT=Path(__file__).resolve().parents[1]
ENV=os.environ.copy()
ENV["PYTHONPATH"]=str(ROOT/"src")+os.pathsep+ENV.get("PYTHONPATH","")

class CLITests(unittest.TestCase):
    def cli(self,*args):
        return subprocess.run([sys.executable,"-m","neb_fast",*args],
            cwd=ROOT,env=ENV,capture_output=True,text=True,timeout=35)
    def test_help(self):
        r=self.cli("--help")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn("NEB Fast",r.stdout)
    def test_doctor(self):
        r=self.cli("doctor")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn("No pretrained model loaded or downloaded",r.stdout)
    def test_examples(self):
        for case,count in (("li-diffusion",51),("li-permeation",51),("h2-dissociation",29)):
            with self.subTest(case=case):
                r=self.cli("example",case)
                self.assertEqual(r.returncode,0,r.stderr)
                self.assertIn(f'"n_atoms": {count}',r.stdout)
                self.assertIn('"planned_energy_calls": 31',r.stdout)
    def test_user_endpoints_and_zero_candidate_control(self):
        p=ROOT/"examples/inputs/li-diffusion"
        with tempfile.TemporaryDirectory() as tmp:
            r=self.cli("screen","--initial",str(p/"initial.xyz"),
                "--final",str(p/"final.xyz"),"--mobile","0",
                "--out",str(Path(tmp)/"result"),"--images","9",
                "--candidates","0","--midpoints","1",
                "--max-energy-calls","17","--lock-progress")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn('"planned_energy_calls": 17',r.stdout)
    def test_unknown_subcommand(self):
        r=self.cli("not-a-command")
        self.assertNotEqual(r.returncode,0)
    def test_model_not_loaded_by_default(self):
        r=self.cli("example","li-diffusion")
        self.assertIn("VALIDATE / VISUALIZE ONLY",r.stdout)

if __name__=="__main__":unittest.main()
