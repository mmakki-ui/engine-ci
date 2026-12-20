"""Exercise dispatch with stand-ins only. Never run the aggregate here."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
EXPECTED = """
e2/DRAFT e2/HSDS-FIX e2/HSINK-FIX e2/HSQ4-FIX e2/SWAP-DRAFTER-CORE e2/SWAP-Q4
e3/DSPARK-GRAPH
e4/Q-DRAFT-ROWS e4/Q4-HYGIENE e4/Q4-YARN
e5/DS-ZC-WORD e5/DSPARK-KIND-FACTS e5/DSPARK-RES-FIX e5/G2-HOOKS-FIX
e5/G4A-E1E2 e5/KEEP-MARKS-E2 e5/ONE-IMPL-R2 e5/START-Q4 e5/STORE-TRACE
""".split()


class HostUnits(unittest.TestCase):
    def test_registration(self):
        def commands(path):
            return [s.strip() for s in (HERE / path).read_text().splitlines()
                    if s.strip() and not s.lstrip().startswith("#")]

        runner = commands("run_host_tests.sh")
        registered = commands("battery/register.sh")
        manifest = (HERE / "battery/manifest.tsv").read_text().splitlines()
        call = '( source "$D/battery/register.sh" )'
        self.assertEqual(runner.count(call), 1, "missing or duplicate host unit dispatch")
        self.assertEqual(runner[-2:], [call, "battery finish"])
        body = "\n".join(runner + registered)
        self.assertEqual(body.count("register.sh"), 1)
        self.assertEqual(body.count("battery finish"), 1)
        self.assertNotIn("run_host_units.sh", body)
        self.assertNotIn("ALL PASS", body)
        self.assertEqual(registered.count('host engine/tests/one/host_units_test.py full python3 -IB "$D/host_units_test.py"'), 1)
        self.assertIn('export HOME="$O" TMPDIR="$O" START_Q4_OK_DIR="$O"', registered)
        self.assertEqual(len(set(EXPECTED)), 19)
        for unit in EXPECTED:
            path = f"engine/tests/one/{unit}.sh"
            command = f'host {path} full bash "$D/{unit}.sh"'
            self.assertEqual(registered.count(command), 1, unit)
            self.assertEqual(body.count(f"{unit}.sh"), 2, unit)
            rows = [line.split("\t") for line in manifest if line.startswith(path + "\t")]
            self.assertEqual(len(rows), 1, unit)
            terminal = "PASS " + unit.split("/")[1]
            if unit == "e2/HSQ4-FIX":
                terminal += " (4 cases)"
            self.assertEqual(rows[0][1:3], ["full", terminal])

    def test_standalone_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dispatch = shutil.copy(HERE / "run_host_units.sh", root)
            scratch = root / "scratch"
            scratch.mkdir()
            for unit in EXPECTED:
                self.assertTrue((HERE / (unit + ".sh")).is_file(), unit)
                script = root / (unit + ".sh")
                script.parent.mkdir(exist_ok=True)
                line = "PASS " + script.stem
                if unit == "e2/HSQ4-FIX":
                    line += " (4 cases)"
                script.write_text(f'echo "{unit}" >> "$VISITS"\necho "{line}"\n')
            start = root / "e5/START-Q4.sh"
            with start.open("a") as f:
                f.write('test "$START_Q4_OK_DIR" = "$EXPECTED_DIR" || exit 9\n')

            graph = root / "e3/DSPARK-GRAPH.sh"
            with graph.open("a") as f:
                f.write('if [[ ! -f "$CUDA_INC/cuda_runtime.h" ]]; then test "$*" = "A C" || exit 10; '
                        'else test "$#" = 0 || exit 11; fi\n')

            def run(headers=root):
                visits = root / "visits"
                visits.write_text("")
                result = subprocess.run(
                    ["bash", dispatch, scratch], capture_output=True, text=True,
                    env=dict(os.environ, CUDA_INC=str(headers), VISITS=str(visits),
                             EXPECTED_DIR=str(scratch)))
                return result, visits.read_text().splitlines()

            (root / "cuda_runtime_api.h").touch()
            (root / "cuda_runtime.h").touch()
            # An omitted unit must never be treated as a clean run.
            draft = root / "e2/DRAFT.sh"
            omitted = draft.rename(root / "omitted")
            self.assertNotEqual(run()[0].returncode, 0)
            omitted.rename(draft)
            result, seen = run()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertCountEqual(seen, EXPECTED)
            self.assertNotIn("SKIP", result.stdout)
            result, seen = run(scratch)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertCountEqual(seen, [u for u in EXPECTED if u != "e2/HSDS-FIX"])
            self.assertIn("SKIP e2/HSDS-FIX", result.stdout)
            self.assertIn("SKIP e3/DSPARK-GRAPH case B", result.stdout)

            draft.write_text('echo "PASS DRAFT"\nexit 23\n')
            self.assertEqual(run()[0].returncode, 23)
            draft.write_text('echo "PASS DRAFT"\necho "trailing output"\n')
            self.assertNotEqual(run()[0].returncode, 0)


if __name__ == "__main__":
    unittest.main()
