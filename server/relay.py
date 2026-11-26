"""Caregiver alert relay (steps 6.2 and 6.5).

The sleeper's phone posts a signed bed-exit alert; the relay sends a
Firebase Cloud Messaging data message to the primary caregiver and, if
nobody acknowledges within the household's escalation time, to the second
caregiver. Every alert keeps four timestamps (detected on the phone,
received, sent, acknowledged) so the end-to-end delay can be measured.

Standard library only, except ``google-auth`` for the FCM access token.
Requests are authenticated with an HMAC-SHA256 of the body using the
household's shared secret. No health data is stored: only event ids and times.

Run:  NIGHTECHO_HOUSEHOLDS=households.json FCM_PROJECT=my-project \
      GOOGLE_APPLICATION_CREDENTIALS=service-account.json python server/relay.py
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen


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
    def __init__(self, households: dict[str, Household], sender, clock=time.time):
        self.households = households
        self.sender = sender
        self.clock = clock
        self.alerts: dict[str, AlertRecord] = {}
        self.timers: dict[str, threading.Timer] = {}
        self.lock = threading.Lock()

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
        toks = self.households[household].tokens[role]
        if token not in toks:
            toks.append(token)

    def _send(self, rec: AlertRecord, role: str, payload: dict) -> None:
        for t in self.households[rec.household].tokens[role]:
            self.sender.send(t, {**payload, "role": role})
        rec.sent_ms[role] = self.now_ms()

    def alert(self, household: str, payload: dict) -> AlertRecord:
        rec = AlertRecord(payload["event_id"], household, payload.get("detected_at_ms"), self.now_ms())
        with self.lock:
            if rec.event_id in self.alerts:
                return self.alerts[rec.event_id]
            self.alerts[rec.event_id] = rec
        self._send(rec, "primary", payload)
        h = self.households[household]
        if h.tokens["secondary"]:
            t = threading.Timer(h.escalation_s, self._escalate, args=(rec.event_id, payload))
            t.daemon = True
            self.timers[rec.event_id] = t
            t.start()
        return rec

    def _escalate(self, event_id: str, payload: dict) -> None:
        rec = self.alerts.get(event_id)
        if rec is None or rec.acked_ms is not None:
            return
        rec.escalated = True
        self._send(rec, "secondary", {**payload, "escalated": "true"})

    def ack(self, event_id: str) -> AlertRecord | None:
        rec = self.alerts.get(event_id)
        if rec is None:
            return None
        rec.acked_ms = rec.acked_ms or self.now_ms()
        t = self.timers.pop(event_id, None)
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
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            try:
                payload = json.loads(body)
            except ValueError:
                return self._reply(400, {"error": "bad json"})
            household = payload.get("household", "")
            if not relay.verify(household, body, self.headers.get("X-Signature", "")):
                return self._reply(401, {"error": "bad signature"})
            if self.path == "/v1/register":
                relay.register(household, payload["role"], payload["token"])
                return self._reply(200, {"ok": True})
            if self.path == "/v1/alerts":
                rec = relay.alert(household, payload)
                return self._reply(200, {"ok": True, "received_ms": rec.received_ms})
            if self.path == "/v1/ack":
                rec = relay.ack(payload["event_id"])
                return self._reply(200 if rec else 404, {"ok": rec is not None})
            self._reply(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            pass

    return Handler


def load_households(path: str) -> dict[str, Household]:
    raw = json.loads(open(path).read())
    return {k: Household(v["secret"], float(v.get("escalation_s", 120))) for k, v in raw.items()}


def main():
    households = load_households(os.environ["NIGHTECHO_HOUSEHOLDS"])
    relay = Relay(households, FcmSender(os.environ["FCM_PROJECT"]))
    port = int(os.environ.get("PORT", "8080"))
    ThreadingHTTPServer(("0.0.0.0", port), make_handler(relay)).serve_forever()


if __name__ == "__main__":
    main()
