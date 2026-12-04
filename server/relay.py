"""Caregiver alert relay (steps 6.2 and 6.5).

The sleeper's phone posts a signed bed-exit alert; the relay sends a
Firebase Cloud Messaging data message to the primary caregiver and, if
nobody acknowledges within the household's escalation time, to the second
caregiver. Every alert keeps four timestamps (detected on the phone,
received, sent, acknowledged) so the end-to-end delay can be measured.

Standard library only, except ``google-auth`` for the FCM access token.
Requests are authenticated with an HMAC-SHA256 of the body using the
household's shared secret. No health data is stored: only event ids and times.
If ``NIGHTECHO_STATE`` names a file, caregiver registrations are saved there
so a restart does not lose them.

If no caregiver phone of a household is registered, an alert gets 409. If
every send fails, it gets 502 and is forgotten, so the phone's retry with the
same event id is sent again; a repeat after a successful send is not.

Run:  NIGHTECHO_HOUSEHOLDS=households.json FCM_PROJECT=my-project \
      GOOGLE_APPLICATION_CREDENTIALS=service-account.json python server/relay.py
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

MAX_BODY = 64 * 1024


class NoCaregiver(Exception):
    pass


class SendFailed(Exception):
    pass


@dataclass
class Household:
    secret: str
    escalation_s: float = 120.0
    tokens: dict = field(default_factory=lambda: {"primary": [], "secondary": []})


@dataclass
class AlertRecord:
    event_id: str
    household: str
    detected_at_ms: int | None
    received_ms: int
    sent_ms: dict = field(default_factory=dict)
    acked_ms: int | None = None
    escalated: bool = False


class FcmSender:
    """sends data messages through the fcm http v1 api."""

    def __init__(self, project: str):
        self.project = project
        self._creds = None

    def _token(self) -> str:
        if self._creds is None:
            import google.auth
            from google.auth.transport.requests import Request as GRequest
            self._creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/firebase.messaging"])
            self._grequest = GRequest()
        if not self._creds.valid:
            self._creds.refresh(self._grequest)
        return self._creds.token

    def send(self, token: str, data: dict) -> None:
        body = json.dumps({"message": {"token": token, "data": {k: str(v) for k, v in data.items()},
                                       "android": {"priority": "high"}}}).encode()
        req = Request(f"https://fcm.googleapis.com/v1/projects/{self.project}/messages:send", data=body,
                      headers={"Authorization": f"Bearer {self._token()}", "Content-Type": "application/json"})
        with urlopen(req, timeout=10) as r:
            r.read()


class Relay:
    def __init__(self, households: dict[str, Household], sender, clock=time.time, state_path: str | None = None):
        self.households = households
        self.sender = sender
        self.clock = clock
        self.alerts: dict[tuple[str, str], AlertRecord] = {}
        self.timers: dict[tuple[str, str], threading.Timer] = {}
        self.lock = threading.Lock()
        self.state_path = Path(state_path) if state_path else None
        if self.state_path and self.state_path.exists():
            saved = json.loads(self.state_path.read_text())
            for name, toks in saved.items():
                if name in households:
                    households[name].tokens = {r: list(toks.get(r, [])) for r in ("primary", "secondary")}

    def _save(self) -> None:
        if self.state_path is None:
            return
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: h.tokens for k, h in self.households.items()}))
        tmp.replace(self.state_path)

    def now_ms(self) -> int:
        return int(self.clock() * 1000)

    def verify(self, household: str, body: bytes, signature: str) -> bool:
        h = self.households.get(household)
        if h is None:
            return False
        want = hmac.new(h.secret.encode(), body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(want, signature or "")

    def register(self, household: str, role: str, token: str) -> None:
        if role not in ("primary", "secondary"):
            raise ValueError("role must be primary or secondary")
        if not isinstance(token, str) or not token:
            raise ValueError("token must be a non-empty string")
        with self.lock:
            tokens = self.households[household].tokens
            # a phone has one role per household
            for r in ("primary", "secondary"):
                if r != role and token in tokens[r]:
                    tokens[r].remove(token)
            if token not in tokens[role]:
                tokens[role].append(token)
            self._save()

    def _send(self, rec: AlertRecord, role: str, payload: dict) -> int:
        delivered = 0
        for t in list(self.households[rec.household].tokens[role]):
            try:
                self.sender.send(t, {**payload, "role": role})
                delivered += 1
            except Exception as e:
                print(f"send to a {role} phone failed for event {rec.event_id}: {type(e).__name__}", file=sys.stderr)
        rec.sent_ms[role] = self.now_ms()
        return delivered

    def alert(self, household: str, payload: dict) -> AlertRecord:
        event_id = payload["event_id"]
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("event_id must be a non-empty string")
        detected = payload.get("detected_at_ms")
        if detected is not None and not isinstance(detected, (int, float)):
            raise ValueError("detected_at_ms must be a number")
        h = self.households[household]
        key = (household, event_id)
        rec = AlertRecord(event_id, household, detected, self.now_ms())
        with self.lock:
            if key in self.alerts:
                return self.alerts[key]
            if not h.tokens["primary"]:
                raise NoCaregiver(household)
            self.alerts[key] = rec
        if self._send(rec, "primary", payload) == 0:
            with self.lock:
                self.alerts.pop(key, None)
            raise SendFailed(event_id)
        if h.tokens["secondary"] and payload.get("escalate", True) not in (False, "false"):
            t = threading.Timer(h.escalation_s, self._escalate, args=(key, payload))
            t.daemon = True
            self.timers[key] = t
            t.start()
        return rec

    def _escalate(self, key: tuple[str, str], payload: dict) -> None:
        rec = self.alerts.get(key)
        self.timers.pop(key, None)
        if rec is None or rec.acked_ms is not None:
            return
        rec.escalated = True
        self._send(rec, "secondary", {**payload, "escalated": "true"})

    def ack(self, household: str, event_id: str) -> AlertRecord | None:
        rec = self.alerts.get((household, event_id))
        if rec is None:
            return None
        rec.acked_ms = rec.acked_ms or self.now_ms()
        t = self.timers.pop((household, event_id), None)
        if t:
            t.cancel()
        return rec

    def delays(self) -> list[dict]:
        out = []
        for r in self.alerts.values():
            out.append({"event_id": r.event_id,
                        "phone_to_relay_s": (r.received_ms - r.detected_at_ms) / 1000 if r.detected_at_ms else None,
                        "relay_to_send_s": (r.sent_ms.get("primary", r.received_ms) - r.received_ms) / 1000,
                        "ack_after_s": (r.acked_ms - r.received_ms) / 1000 if r.acked_ms else None,
                        "escalated": r.escalated})
        return out


def make_handler(relay: Relay):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/healthz":
                return self._reply(200, {"ok": True})
            self._reply(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._reply(400, {"error": "bad content-length"})
            if n < 0 or n > MAX_BODY:
                return self._reply(413, {"error": "body too large"})
            body = self.rfile.read(n)
            try:
                payload = json.loads(body)
            except ValueError:
                return self._reply(400, {"error": "bad json"})
            if not isinstance(payload, dict):
                return self._reply(400, {"error": "expected a json object"})
            household = payload.get("household", "")
            if not isinstance(household, str) or not relay.verify(household, body, self.headers.get("X-Signature", "")):
                return self._reply(401, {"error": "bad signature"})
            try:
                if self.path == "/v1/register":
                    relay.register(household, payload["role"], payload["token"])
                    return self._reply(200, {"ok": True})
                if self.path == "/v1/alerts":
                    rec = relay.alert(household, payload)
                    return self._reply(200, {"ok": True, "received_ms": rec.received_ms})
                if self.path == "/v1/ack":
                    rec = relay.ack(household, payload["event_id"])
                    return self._reply(200 if rec else 404, {"ok": rec is not None})
            except (KeyError, ValueError, TypeError) as e:
                return self._reply(400, {"error": f"bad request: {e}"})
            except NoCaregiver:
                return self._reply(409, {"error": "no caregiver phone registered"})
            except SendFailed:
                return self._reply(502, {"error": "could not reach any caregiver phone"})
            self._reply(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            pass

    return Handler


def load_households(path: str) -> dict[str, Household]:
    raw = json.loads(Path(path).read_text())
    return {k: Household(v["secret"], float(v.get("escalation_s", 120))) for k, v in raw.items()}


def main():
    households = load_households(os.environ["NIGHTECHO_HOUSEHOLDS"])
    relay = Relay(households, FcmSender(os.environ["FCM_PROJECT"]), state_path=os.environ.get("NIGHTECHO_STATE"))
    port = int(os.environ.get("PORT", "8080"))
    ThreadingHTTPServer(("0.0.0.0", port), make_handler(relay)).serve_forever()


if __name__ == "__main__":
    main()
