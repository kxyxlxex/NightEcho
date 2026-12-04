import hashlib
import hmac
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from relay import Household, NoCaregiver, Relay, SendFailed, make_handler  # noqa: E402


class FakeSender:
    def __init__(self):
        self.sent = []
        self.down = set()

    def send(self, token, data):
        if token in self.down:
            raise OSError("fcm unreachable")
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
        self.assertTrue(self.relay.alerts[("home", "e1")].escalated)

    def test_ack_cancels_escalation_and_records_delay(self):
        self.relay.alert("home", {"event_id": "e2", "detected_at_ms": int(time.time() * 1000) - 1500})
        self.relay.ack("home", "e2")
        time.sleep(0.4)
        self.assertEqual([t for t, _ in self.sender.sent], ["tok-a"])
        d = self.relay.delays()[0]
        self.assertGreaterEqual(d["phone_to_relay_s"], 1.4)
        self.assertFalse(d["escalated"])

    def test_duplicate_alert_is_sent_once(self):
        self.relay.alert("home", {"event_id": "e3"})
        self.relay.alert("home", {"event_id": "e3"})
        self.relay.ack("home", "e3")
        self.assertEqual(len(self.sender.sent), 1)

    def test_failed_send_can_be_retried(self):
        self.sender.down.add("tok-a")
        with self.assertRaises(SendFailed):
            self.relay.alert("home", {"event_id": "e5"})
        self.sender.down.clear()
        self.relay.alert("home", {"event_id": "e5"})
        self.relay.ack("home", "e5")
        self.assertEqual([t for t, _ in self.sender.sent], ["tok-a"])

    def test_one_dead_token_does_not_block_the_others(self):
        self.relay.register("home", "primary", "tok-c")
        self.sender.down.add("tok-a")
        self.relay.alert("home", {"event_id": "e6"})
        self.relay.ack("home", "e6")
        self.assertEqual([t for t, _ in self.sender.sent], ["tok-c"])

    def test_ack_is_scoped_to_the_household(self):
        self.relay.households["other"] = Household("x")
        self.relay.alert("home", {"event_id": "e7"})
        self.assertIsNone(self.relay.ack("other", "e7"))
        self.assertIsNotNone(self.relay.ack("home", "e7"))

    def test_no_registered_caregiver(self):
        self.relay.households["empty"] = Household("x")
        with self.assertRaises(NoCaregiver):
            self.relay.alert("empty", {"event_id": "e8"})

    def test_phone_can_turn_off_escalation(self):
        self.relay.alert("home", {"event_id": "e9", "escalate": False})
        time.sleep(0.4)
        self.assertEqual([t for t, _ in self.sender.sent], ["tok-a"])

    def test_registration_moves_a_phone_between_roles(self):
        self.relay.register("home", "secondary", "tok-a")
        self.assertEqual(self.relay.households["home"].tokens, {"primary": [], "secondary": ["tok-b", "tok-a"]})

    def test_registrations_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "state.json"
            r1 = Relay({"home": Household("s3cret")}, self.sender, state_path=str(state))
            r1.register("home", "primary", "tok-z")
            r2 = Relay({"home": Household("s3cret")}, self.sender, state_path=str(state))
            self.assertEqual(r2.households["home"].tokens["primary"], ["tok-z"])

    def _serve(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.relay))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def _post(self, url, obj, secret=b"s3cret"):
        body = json.dumps(obj).encode()
        sig = hmac.new(secret, body, hashlib.sha256).hexdigest()
        try:
            with urlopen(Request(url, data=body, headers={"X-Signature": sig})) as r:
                return r.status
        except HTTPError as e:
            return e.code

    def test_http_errors_get_a_reply(self):
        url = self._serve()
        self.assertEqual(self._post(url + "/v1/register", {"household": "home", "role": "primary"}), 400)
        self.assertEqual(self._post(url + "/v1/register", {"household": "home", "role": "boss", "token": "t"}), 400)
        self.assertEqual(self._post(url + "/v1/alerts", {"household": "home"}), 400)
        self.sender.down.add("tok-a")
        self.assertEqual(self._post(url + "/v1/alerts", {"household": "home", "event_id": "e10"}), 502)
        self.sender.down.clear()
        self.assertEqual(self._post(url + "/v1/alerts", {"household": "home", "event_id": "e10"}), 200)
        self.assertEqual(self._post(url + "/v1/ack", {"household": "home", "event_id": "e10"}), 200)
        self.assertEqual(self._post(url + "/v1/ack", {"household": "home", "event_id": "nope"}), 404)

    def test_http_signature_required(self):
        url = self._serve()
        body = json.dumps({"household": "home", "event_id": "e4", "kind": "bed_exit"}).encode()
        sig = hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
        with urlopen(Request(url + "/v1/alerts", data=body, headers={"X-Signature": sig})) as r:
            self.assertEqual(r.status, 200)
        with self.assertRaises(HTTPError) as e:
            urlopen(Request(url + "/v1/alerts", data=body, headers={"X-Signature": "0" * 64}))
        self.assertEqual(e.exception.code, 401)
        self.relay.ack("home", "e4")
