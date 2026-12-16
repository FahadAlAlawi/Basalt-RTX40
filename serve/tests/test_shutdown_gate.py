"""POST /shutdown without an API key answers loopback clients only (a configured key is the other way in)."""
import http.client
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.security import loopback_request
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


def headers_of(raw: str):
    return http.client.parse_headers(io.BytesIO(raw.encode()))


class LoopbackRequestCheck(unittest.TestCase):
    """The rule behind the /shutdown gate: this machine, no proxy, a Host only a local client sends."""

    def test_local_clients_pass(self):
        for host in ("127.0.0.1:8090", "localhost:8090", "[::1]:8090"):
            self.assertTrue(loopback_request(("127.0.0.1", 1), headers_of(f"Host: {host}\r\n\r\n")), host)
        self.assertTrue(loopback_request(("::1", 1), headers_of("Host: [::1]:8090\r\n\r\n")))
        self.assertTrue(loopback_request(("::ffff:127.0.0.1", 1), headers_of("Host: 127.0.0.1:8090\r\n\r\n")))
        # the console's own fetch carries Origin and Sec-Fetch-Site: still a client of this machine
        self.assertTrue(loopback_request(("127.0.0.1", 1), headers_of(
            "Host: 127.0.0.1:8090\r\nOrigin: http://127.0.0.1:8090\r\nSec-Fetch-Site: same-origin\r\n\r\n")))

    def test_remote_or_proxied_fails(self):
        self.assertFalse(loopback_request(("192.168.1.20", 1), headers_of("Host: 192.168.1.20:8090\r\n\r\n")))
        self.assertFalse(loopback_request(("127.0.0.1", 1), headers_of("Host: example.com:8090\r\n\r\n")))
        self.assertFalse(loopback_request(("127.0.0.1", 1), headers_of(
            "Host: 127.0.0.1:8090\r\nX-Forwarded-For: 203.0.113.5\r\n\r\n")))
        self.assertFalse(loopback_request(("127.0.0.1", 1), headers_of(
            "Host: 127.0.0.1:8090\r\nForwarded: for=203.0.113.5\r\n\r\n")))
        self.assertFalse(loopback_request(("127.0.0.1", 1), headers_of(
            "Host: 127.0.0.1:8090\r\nHost: evil.example\r\n\r\n")))
        self.assertFalse(loopback_request(("127.0.0.1", 1), None))


class ShutdownGate(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.api_key = ""
        self.httpd = serve(self.svc, port=0)
        self.stop = threading.Event()
        self.httpd.stop_request = self.stop
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, headers=None):
        req = urllib.request.Request(self.base + "/shutdown", method="POST", data=b"{}",
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_a_remote_client_is_refused_without_a_key(self):
        with mock.patch("serve.handler.loopback_request", return_value=False):
            code, body = self.post()
        self.assertEqual(code, 403)
        self.assertIn("loopback", body["error"]["message"])
        self.assertFalse(self.stop.is_set())

    def test_a_loopback_client_stops_the_server(self):
        code, body = self.post()
        self.assertEqual((code, body), (200, {"status": "stopping"}))
        self.assertTrue(self.stop.wait(5), "POST /shutdown did not set the stop event")

    def test_a_configured_key_lets_a_remote_client_stop_it(self):
        self.svc.api_key = "s3cret"
        with mock.patch("serve.handler.loopback_request", return_value=False):
            code, _ = self.post({"Authorization": "Bearer s3cret"})
        self.assertEqual(code, 200)
        self.assertTrue(self.stop.wait(5), "POST /shutdown did not set the stop event")


if __name__ == "__main__":
    unittest.main()
