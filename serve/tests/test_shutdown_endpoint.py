"""POST /shutdown answers, then takes the server down by Ctrl+C's own path."""
import json
import socket
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


def post_shutdown(url, body=b"{}"):
    req = urllib.request.Request(url, method="POST", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status, json.load(r)


class ShutdownEndpoint(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.stop = threading.Event()
        self.httpd.stop_request = self.stop
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_shutdown_answers_and_raises_the_stop_event(self):
        code, body = post_shutdown(self.base + "/shutdown")
        self.assertEqual(code, 200)
        self.assertEqual(body, {"status": "stopping"})
        self.assertTrue(self.stop.wait(5), "POST /shutdown did not set the stop event")

    def test_shutdown_rejects_a_nonempty_body(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            post_shutdown(self.base + "/shutdown", json.dumps({"force": True}).encode())
        self.assertEqual(caught.exception.code, 400)
        self.assertFalse(self.stop.is_set())

    def test_a_server_without_a_stop_event_answers_but_does_not_stop(self):
        self.httpd.stop_request = None
        code, body = post_shutdown(self.base + "/shutdown")
        self.assertEqual(code, 200)
        self.assertEqual(body, {"status": "stopping"})

    def test_the_server_process_exits_after_a_shutdown_request(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port)],
                             cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                if "[server] ready" in line:
                    break
            code, _ = post_shutdown(f"http://127.0.0.1:{port}/shutdown")
            self.assertEqual(code, 200)
            out, _ = p.communicate(timeout=60)
        finally:
            p.kill()
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("[server] stopped", out)
        self.assertNotIn("Traceback", out)


if __name__ == "__main__":
    unittest.main()