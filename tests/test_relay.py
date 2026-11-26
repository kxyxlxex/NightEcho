import hashlib
import hmac
import json
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from relay import Household, Relay, make_handler  # noqa: E402


class FakeSender:
    def __init__(self):
        self.sent = []

    def send(self, token, data):
        self.sent.append((token, data))


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.sender = FakeSender()
        self.relay = Relay({"home": Household("s3cret", escalation_s=0.2)}, self.sender)
        self.relay.register("home", "primary", "tok-a")
        self.relay.register("home", "secondary", "tok-b")

    def test_escalates_when_not_acknowledged(self):
        self.relay.alert("home", {"event_id": "e1", "detected_at_ms": int(time.time() * 1000)})
        time.sleep(0.5)
        self.assertEqual([t for t, _ in self.sender.sent], ["tok-a", "tok-b"])
        self.assertTrue(self.relay.alerts["e1"].escalated)

    def test_ack_cancels_escalation_and_records_delay(self):
        self.relay.alert("home", {"event_id": "e2", "detected_at_ms": int(time.time() * 1000) - 1500})
        self.relay.ack("e2")
        time.sleep(0.4)
        self.assertEqual([t for t, _ in self.sender.sent], ["tok-a"])
        d = self.relay.delays()[0]
        self.assertGreaterEqual(d["phone_to_relay_s"], 1.4)
        self.assertFalse(d["escalated"])

    def test_duplicate_alert_is_sent_once(self):
        self.relay.alert("home", {"event_id": "e3"})
        self.relay.alert("home", {"event_id": "e3"})
        self.relay.ack("e3")
        self.assertEqual(len(self.sender.sent), 1)

    def test_http_signature_required(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.relay))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        body = json.dumps({"household": "home", "event_id": "e4", "kind": "bed_exit"}).encode()
        sig = hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
        with urlopen(Request(url + "/v1/alerts", data=body, headers={"X-Signature": sig})) as r:
            self.assertEqual(r.status, 200)
        with self.assertRaises(HTTPError) as e:
            urlopen(Request(url + "/v1/alerts", data=body, headers={"X-Signature": "0" * 64}))
        self.assertEqual(e.exception.code, 401)
        self.relay.ack("e4")
        server.shutdown()
