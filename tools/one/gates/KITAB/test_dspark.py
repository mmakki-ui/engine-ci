#!/usr/bin/env python3
"""test_dspark.py - Unit tests for kitab_dspark_probe.py (unit FIX-20 Part B). ASD-STE100."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(HERE, "kitab_dspark_probe.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


class TestDsParkProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dspark-probe-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, *args):
        return subprocess.run([sys.executable, "-I", PROBE, *args], capture_output=True, text=True, check=False)

    def test_plan_exits_zero(self):
        p = self._run("plan", "--pkg", "dsv41-one-y-int18")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("DRY  dspark-probe:", p.stdout)
        self.assertIn("G > 0", p.stdout)
        self.assertNotIn("refuses", p.stdout)
        self.assertIn("run preflight", p.stdout)

    def _preflight(self, main, family, pair, expected=()):
        p = self._run(
            "preflight",
            "--slot-keep", "1",
            "--pfx-disk", "/data/apps/one-engine/kitab-dspark/pfx-disk",
            "--ds-main", str(main),
            "--ds-family", str(family),
            "--pair-file", str(pair),
        )
        self.assertEqual(p.returncode, 2 if expected else 0, p.stdout + p.stderr)
        doc = json.loads(p.stdout)
        self.assertIs(doc["ready"], not expected)
        self.assertIsInstance(doc["blockers"], list)
        self.assertEqual(len(doc["blockers"]), len(expected), doc)
        for key in expected:
            self.assertIn(key, "\n".join(doc["blockers"]))

    def test_preflight_current_tree_ready(self):
        # Check the actual bind and both callback sites independently of preflight.
        engine = pathlib.Path(ROOT, "engine")
        main = engine / "src/dsv41/ds4_main.cpp"
        family = engine / "src/dsv41/ds4_family.hpp"
        pair = engine / "data/one/pair-msi-stealth16-a1vig-ds.txt"
        self.assertRegex(main.read_text(encoding="utf-8"),
                         r"(?m)^\s*st\.park_port\s*=\s*ds4_family::make_park_port\(")
        source = family.read_text(encoding="utf-8")
        self.assertRegex(source, r"(?m)^\s*if\s*\(m->slot_save\(")
        self.assertRegex(source, r"(?m)^\s*if\s*\(!m->slot_load\(")
        self.assertRegex(pair.read_text(encoding="utf-8"), r"(?m)^pair\.park\.cap_mib +[1-9]\d*\s*$")
        self._preflight(main, family, pair)

    def test_preflight_wiring_controls(self):
        main = pathlib.Path(self.tmp, "ds4_main.cpp")
        family = pathlib.Path(self.tmp, "ds4_family.hpp")
        pair = pathlib.Path(self.tmp, "pair.txt")
        slot, disk, tag, cap = "STRATA_DS4_SLOT_KEEP", "STRATA_ONE_PFX_DISK", "checkpoint_tag", "pair.park.cap_mib"
        for missing in ((), (slot,), (disk,), (tag,), (cap,), (slot, disk, tag, cap)):
            with self.subTest(blockers=missing):
                checks = []
                if slot in missing:
                    checks.append('if (on("STRATA_DS4_SLOT_KEEP")) return true;')
                if disk in missing:
                    checks.append("if (conv_disk_dir()) return true;")
                body = "\n".join(checks)
                main.write_text(f"bool one_loop_refusal() {{\n{body}\nreturn false;\n}}\n", encoding="utf-8")
                callbacks = 'state("checkpoint_tag");' if tag in missing else "m->slot_save(); m->slot_load();"
                family.write_text(callbacks + "\n", encoding="utf-8")
                row = "pair.park.ram_mib 0" if cap in missing else "pair.park.cap_mib 2048"
                pair.write_text(row + "\n", encoding="utf-8")
                self._preflight(main, family, pair, missing)

        main.write_text("st.park_port = ds4_family::make_park_port(m);\n", encoding="utf-8")
        pair.write_text("pair.park.cap_mib 2048\n", encoding="utf-8")
        for absent, remaining in (("slot_load", "slot_save"), ("slot_save", "slot_load")):
            family.write_text(f"m->{remaining}();\n", encoding="utf-8")
            self._preflight(main, family, pair, (absent,))
        family.write_text("m->slot_save(); m->slot_load();\n", encoding="utf-8")
        for bad in ("0", "-1", "x", "2\npair.park.cap_mib 0"):
            pair.write_text(f"pair.park.cap_mib {bad}\n", encoding="utf-8")
            self._preflight(main, family, pair, (cap,))
        pair.write_text("pair.park.cap_mib 2048\n", encoding="utf-8")
        for field in (main, family, pair):
            with self.subTest(missing=field):
                absent = field.with_suffix(".absent")
                self._preflight(*(absent if f == field else f for f in (main, family, pair)), (str(absent),))

        # Omission means an environment-only preflight. Explicit inputs must exist.
        omitted = self._run("preflight", "--slot-keep", "1", "--pfx-disk", self.tmp)
        self.assertEqual(omitted.returncode, 0, omitted.stdout)
        self.assertEqual(json.loads(omitted.stdout), {"ready": True, "blockers": []})
        for field, flag in zip((main, family, pair), ("--ds-main", "--ds-family", "--pair-file")):
            with self.subTest(empty=field):
                self._preflight(*("" if f == field else f for f in (main, family, pair)), ("missing input: " + flag,))
        family.write_text("m-> /* active */ slot_save (); // comment\nm->slot_load /* args */ ();", encoding="utf-8")
        self._preflight(main, family, pair)
        empty = pathlib.Path(self.tmp, "empty.cpp")
        empty.touch()
        self._preflight(empty, family, pair, ("unreadable or empty",))
        for missing, active in (("slot_load", "slot_save"), ("slot_save", "slot_load")):
            for hidden in ("// m->%s();", "/*\nm->%s();\n*/", 'const char *s = "m->%s();";'):
                with self.subTest(inactive=missing, syntax=hidden):
                    family.write_text(f"m->{active}(); " + hidden % missing + "\n", encoding="utf-8")
                    self._preflight(main, family, pair, (missing,))

    def test_score_pass_and_fail_modes(self):
        cold = pathlib.Path(self.tmp, "cold")
        warm = pathlib.Path(self.tmp, "warm")
        cold.mkdir()
        warm.mkdir()
        req_line = json.dumps({"n": 1, "finish": "stop", "answer_tokens": 12, "content": "def f(): pass"}) + "\n"
        (cold / "requests.jsonl").write_text(req_line, encoding="utf-8")
        (warm / "requests.jsonl").write_text(req_line, encoding="utf-8")
        (cold / "store_end.json").write_text(json.dumps({"store_bytes": 4096, "store_files": 1}), encoding="utf-8")
        (cold / "engine.log").write_text(
            "[one-serve] slot 0: conversation of 128 tokens written to the conversation cache (engine stopping; 4 MiB, 0.10 s; 1 file(s), 4 of 2048 MiB)\n",
            encoding="utf-8",
        )
        (warm / "store_end.json").write_text(json.dumps({"store_bytes": 4096, "store_files": 1, "restored_bytes": 4096}), encoding="utf-8")
        (warm / "engine.log").write_text(
            "[one-serve] slot 0: conversation of 128 tokens read from the conversation cache (4 MiB, 0.05 s)\n",
            encoding="utf-8",
        )
        p_ok = self._run("score", "--cold-dir", str(cold), "--warm-dir", str(warm))
        self.assertEqual(p_ok.returncode, 0, p_ok.stdout)
        doc = json.loads(p_ok.stdout)
        self.assertTrue(doc["pass"])
        self.assertGreater(doc["W_bytes"], 0)
        self.assertGreater(doc["G_bytes"], 0)
        self.assertTrue(doc["keys_equal"])

        # G == 0 and no cache read log -> FAIL
        (warm / "store_end.json").write_text(json.dumps({"store_bytes": 4096, "store_files": 1}), encoding="utf-8")
        (warm / "engine.log").write_text("cold run only\n", encoding="utf-8")
        p_bad_g = self._run("score", "--cold-dir", str(cold), "--warm-dir", str(warm))
        self.assertEqual(p_bad_g.returncode, 1, p_bad_g.stdout)

        # W == 0 -> FAIL
        (cold / "store_end.json").write_text(json.dumps({"store_bytes": 0, "store_files": 0}), encoding="utf-8")
        p_bad_w = self._run("score", "--cold-dir", str(cold), "--warm-dir", str(warm))
        self.assertEqual(p_bad_w.returncode, 1, p_bad_w.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
