"""An exception the handler does not expect (a FileNotFoundError from a cached image file deleted under the server) is
answered 500 with its name, instead of a dropped connection the client can only report as ECONNRESET; a client that
left (ConnectionError) is still re-raised, and an answer already begun is not replaced.

    python -m serve.test_internal_error_500
"""
import unittest
from unittest.mock import Mock, call

import serve.server as server


class InternalError(unittest.TestCase):
    def handler(self, raise_this, answer_started=False):
        trace = Mock()
        trace.svc = Mock(spec_set=server.Service)
        trace.svc.reserve_inference.return_value = True
        trace.svc.try_enter_swap_gate.return_value = True
        trace.svc.check_model.return_value = None
        trace.svc.begin_request.return_value = None  # monitor off
        trace.openai.side_effect = raise_this
        H = server.make_handler(trace.svc)
        h = H.__new__(H)
        h.path = "/v1/chat/completions"
        h.record, h.watch_done, h.answer_started = None, None, answer_started
        h._authorized = lambda: True
        h._foreign_page = lambda: False
        h._body = lambda: b'{"messages": []}'
        h.sent = []
        h._json = lambda code, body, headers=None: h.sent.append((code, body))
        h._openai = trace.openai

        # Check the whole path even when _post propagates the injected exception.
        req = {"messages": []}
        self.addCleanup(self.assertEqual, trace.mock_calls, [
            call.svc.reserve_inference(),
            call.svc.try_enter_swap_gate(),
            call.svc.check_model(req),
            call.svc.begin_request(h.path, req),
            call.openai(req),
            call.svc.leave_swap_gate(),
            call.svc.release_inference(),
            call.svc.drop_embeddings(),
        ])
        return h

    def test_unexpected_oserror_is_a_500(self):
        h = self.handler(FileNotFoundError(2, "No such file", "x.sve"))
        h._post()
        self.assertEqual(len(h.sent), 1)
        code, body = h.sent[0]
        self.assertEqual(code, 500)
        self.assertIn("FileNotFoundError", body["error"]["message"])

    def test_other_exception_is_a_500(self):
        h = self.handler(RuntimeError("boom"))
        h._post()
        self.assertEqual(len(h.sent), 1)
        self.assertEqual(h.sent[0][0], 500)
        self.assertIn("boom", h.sent[0][1]["error"]["message"])

    def test_client_gone_is_still_raised(self):
        error = ConnectionResetError()
        h = self.handler(error)
        with self.assertRaises(ConnectionResetError) as caught:
            h._post()
        self.assertIs(caught.exception, error)
        self.assertEqual(h.sent, [])

    def test_begun_answer_is_not_replaced(self):
        error = RuntimeError("late")
        h = self.handler(error, answer_started=True)
        with self.assertRaises(RuntimeError) as caught:
            h._post()
        self.assertIs(caught.exception, error)
        self.assertEqual(h.sent, [])

    def test_bad_body_is_left_to_do_post(self):
        error = server.BadBody(413, "too big")
        h = self.handler(error)
        with self.assertRaises(server.BadBody) as caught:
            h._post()
        self.assertIs(caught.exception, error)
        self.assertEqual(h.sent, [])

    def test_value_error_keeps_its_400(self):
        h = self.handler(ValueError("bad"))
        h._post()
        self.assertEqual(len(h.sent), 1)
        self.assertEqual(h.sent[0][0], 400)
        self.assertEqual(h.sent[0][1]["error"]["message"], "bad")


if __name__ == "__main__":
    unittest.main()
