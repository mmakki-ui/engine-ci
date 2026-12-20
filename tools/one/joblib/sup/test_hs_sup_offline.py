"""HS-SUP Job 5 proof checks. Only synthetic traces and mocked I/O."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import hs_sup_driver as sup


class SupervisorProof(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="hs-sup-")
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.folder = self.out / "sup"
        self.folder.mkdir()
        self.trace = {
            "req1_wait_ok": True,
            "req1": dict(http_status=200, done=True, content="A", finish_reason="stop",
                         first_chunk_ts=1, finish_ts=3, done_ts=4),
            "swap1_post": dict(http_status=202, sent_ts=2),
            "swap1_status": dict(state="idle", family="inkling2"),
            "req2": dict(http_status=200, done=True, keepalives=1, content="OK"),
            "swap2_post": dict(http_status=200, body={"status": "done"}),
            "swap2_status": dict(state="idle", family="qwen4"),
            "req3": dict(http_status=200, done=True, reasoning="B"),
            "leaked_pids": [],
        }

    def check_score(self, expected, row=None):
        (self.folder / "sup_trace.json").write_text(json.dumps(self.trace))
        rc = sup.score(str(sup.HERE / "swap-sup.json"), str(self.out))
        self.assertEqual(rc, expected)
        result = json.loads((self.folder / "sup_score.json").read_text())
        self.assertIs(result["verdict_pass"], expected == 0)
        if expected == 4:
            self.assertEqual(result["verdict"], "NO DATA")
        rows = {r["id"]: r["pass"] for r in result["rows"]}
        self.assertEqual(len(rows), 6)
        if row:
            self.assertIs(rows[row], False)
            word = "NO DATA" if expected == 4 else "FAIL"
            self.assertIn(f"sup\t{row}\t{word}\t", (self.out / "rows.tsv").read_text())
        else:
            self.assertTrue(all(rows.values()))

    @patch.object(sup.http.client, "HTTPConnection")
    def test_capture_overlap(self, connection):
        started = threading.Event()
        stream = connection.return_value.getresponse.return_value
        stream.status = 200
        post = {}

        def chunks():
            yield b'data: {"choices":[{"delta":{"content":"A"}}]}\n'
            self.assertTrue(started.is_set())
            with patch.object(sup.http.client, "HTTPConnection") as swap:
                response = swap.return_value.getresponse.return_value
                response.status = 202
                response.read.return_value = b'{}'
                post["http_status"], post["body"] = sup._http_json(
                    "unused", 1, "POST", "/v1/admin/swap-model", {}, post_trace=post)
            yield b'data: {"choices":[{"finish_reason":"stop"}]}\n'
            yield b'data: [DONE]\n'
            yield b''

        stream.read1.side_effect = chunks()
        with patch.object(sup.time, "monotonic", side_effect=[1, 2, 3, 4]):
            req = sup._stream_chat("unused", 1, "qwen4", "test", 2, True, 10, started)
        self.assertIsNone(req["error"])
        self.assertEqual(post["sent_ts"], 2)
        self.assertEqual(req["finish_ts"], 3)
        self.trace.update(req1=req, swap1_post=post)
        self.check_score(0)

    @patch.object(sup.http.client, "HTTPConnection")
    def test_buffered_finish_cannot_overlap(self, connection):
        stream = connection.return_value.getresponse.return_value
        stream.status = 200
        stream.read1.side_effect = [
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n'
            b'data: {"choices":[{"finish_reason":"stop"}]}\ndata: [DONE]\n',
            b'',
        ]
        with patch.object(sup.time, "monotonic", return_value=1):
            self.trace["req1"] = sup._stream_chat("unused", 1, "qwen4", "test", 2, True, 10)
        self.check_score(4, "REQ1_UNCUT")
        self.assertEqual(self.trace["req1"]["finish_ts"], 1)

    def test_wait_guard(self):
        event, thread = Mock(), Mock()
        for ready, alive in ((False, True), (True, False), (True, True)):
            with self.subTest(ready=ready, alive=alive):
                event.wait.return_value = ready
                thread.is_alive.return_value = alive
                self.assertIs(sup._wait_for_stream(event, thread, 180), ready and alive)
                event.wait.assert_called_with(timeout=60.0)

    def test_overlap_and_clean_inspection(self):
        self.check_score(0)

    def test_timeout_even_if_stream_later_succeeds(self):
        self.trace["req1_wait_ok"] = False
        self.check_score(4, "REQ1_UNCUT")

    def test_missing_wait(self):
        del self.trace["req1_wait_ok"]
        self.check_score(4, "REQ1_UNCUT")

    def test_post_outside_open_stream(self):
        for sent in (None, 0, 1, 3, 3.5, 4, 5, "2", True):
            with self.subTest(sent=sent):
                self.trace["swap1_post"]["sent_ts"] = sent
                self.check_score(4, "REQ1_UNCUT")

    def test_missing_or_inconsistent_stream_times(self):
        for key in ("first_chunk_ts", "finish_ts", "done_ts"):
            with self.subTest(key=key), patch.dict(self.trace["req1"], {key: None}):
                self.check_score(4, "REQ1_UNCUT")
        for done in (1.5, float("inf")):
            with self.subTest(done=done):
                self.trace["req1"]["done_ts"] = done
                self.check_score(4, "REQ1_UNCUT")

    def test_unknown_inspection(self):
        del self.trace["leaked_pids"]
        self.check_score(4, "ZERO_LEAKED_PROCS")
        for value in (None, "", {}, False):
            with self.subTest(value=value):
                self.trace["leaked_pids"] = value
                self.check_score(4, "ZERO_LEAKED_PROCS")

    @patch.object(subprocess, "check_output")
    def test_failed_inspection(self, ps):
        for error in (OSError(), subprocess.CalledProcessError(1, "ps")):
            with self.subTest(error=error):
                ps.side_effect = error
                self.trace["leaked_pids"] = sup._find_leaked_pids("/test/run")
                self.check_score(4, "ZERO_LEAKED_PROCS")

    @patch.object(subprocess, "check_output")
    def test_process_table(self, ps):
        for output in ("", "bad row", "1 0 init\ninvalid"):
            with self.subTest(output=output):
                ps.return_value = output
                self.assertIsNone(sup._find_leaked_pids("/test/run"))
        ps.return_value = f"{os.getpid()} 1 python /test/run\n1 0 init\n"
        self.assertEqual(sup._find_leaked_pids("/test/run"), [])
        ps.return_value += "90001 1 worker /test/run\n"
        self.assertEqual(sup._find_leaked_pids("/test/run"), [90001])

    def test_existing_failures(self):
        for key, change, row in (
            ("req1", {"content": ""}, "REQ1_UNCUT"),
            ("swap1_status", {"rolled_back": True}, "SWAP1_B2_INK"),
            ("req2", {"keepalives": 0}, "REQ2_KEEPALIVE_INK"),
            ("swap2_status", {"family": "inkling2"}, "SWAP2_B2_Q4"),
            ("req3", {"reasoning": "", "content": "B"}, "REQ3_THINK_RELOADED"),
        ):
            with self.subTest(row=row), patch.dict(self.trace[key], change):
                self.check_score(1, row)
        self.trace["leaked_pids"] = [90001]
        self.check_score(1, "ZERO_LEAKED_PROCS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
