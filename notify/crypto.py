"""End-to-end encryption for the notify relay path.

The relay server authenticates connections with the relay token but must not
be able to read message contents. Agent and client share a second secret (the
e2e key file) that the relay never sees; every wire message is encrypted with
it, so the relay only forwards opaque envelopes:

    {"type": "enc", "v": 1, "n": "<b64 12-byte nonce>", "c": "<b64 ciphertext>"}

Scheme: key = HKDF-SHA256(secret, salt="owncoder-notify", info="e2e-v1"),
AES-256-GCM per message with a random nonce, AAD pins the protocol version.
GCM authentication means tampered or wrong-key envelopes fail to decrypt and
are dropped.

Replay: the relay can resend an envelope it has forwarded, so the sender puts
its clock inside the ciphertext ("_ts", epoch seconds) and the agent takes each
message once and only while it is fresh (`E2EBox.receive`). Clients do not
check: the relay legitimately replays recent notices to one that reconnects.

Generate a key:  openssl rand -base64 32 > ~/.config/agent/notify-e2e.key
(any non-empty secret works — HKDF stretches it — but use a random one).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time

logger = logging.getLogger(__name__)

_HKDF_SALT = b"owncoder-notify"
_HKDF_INFO = b"e2e-v1"
_AAD = b"owncoder-notify-v1"
ENC_VERSION = 1

STAMP_KEY = "_ts"
# Allowed age, and clock difference between phone and agent.
FRESH_WINDOW_S = 300.0
# A message stamped before this process started may be one the previous process
# has already acted on. The slack is for clocks that differ a little.
_START_SLACK_S = 2.0
_UNSTAMPED_MEMORY_S = 86400.0


class E2EBox:
    """Symmetric AEAD box derived from a shared secret string."""

    def __init__(self, secret: str) -> None:
        if not secret:
            raise ValueError("e2e secret must not be empty")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.hashes import SHA256
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
        key = HKDF(
            algorithm=SHA256(), length=32, salt=_HKDF_SALT, info=_HKDF_INFO,
        ).derive(secret.encode("utf-8"))
        self._aead = AESGCM(key)
        self._started = time.time()
        self._seen: dict[bytes, float] = {}     # nonce -> when it may be forgotten

    def encrypt(self, message: dict) -> dict:
        nonce = os.urandom(12)
        message = {**message, STAMP_KEY: time.time()}
        ct = self._aead.encrypt(nonce, json.dumps(message).encode("utf-8"), _AAD)
        return {
            "type": "enc",
            "v": ENC_VERSION,
            "n": base64.b64encode(nonce).decode("ascii"),
            "c": base64.b64encode(ct).decode("ascii"),
        }

    def decrypt(self, envelope: dict) -> "dict | None":
        """Returns inner message, or None on any failure (tamper, wrong key,
        malformed envelope). Failures are dropped, never raised.

        Says nothing about freshness: use `receive` for anything acted on."""
        opened = self._open(envelope)
        return opened[0] if opened else None

    def receive(self, envelope: dict, unstamped_ok: tuple = ()) -> "tuple[dict | None, str]":
        """(message, "") the first time a fresh envelope arrives, else (None, why).

        *unstamped_ok*: message types still taken from a client that predates
        the timestamp, because repeating them does no harm.
        """
        opened = self._open(envelope)
        if opened is None:
            return None, "undecryptable"
        inner, stamp, nonce = opened
        now = time.time()
        self._seen = {n: t for n, t in self._seen.items() if t > now}
        if nonce in self._seen:
            return None, "replayed"
        if stamp is None:
            if inner.get("type") not in unstamped_ok:
                return None, "without a timestamp (client too old — update it)"
            self._seen[nonce] = now + _UNSTAMPED_MEMORY_S
            return inner, ""
        oldest = max(now - FRESH_WINDOW_S, self._started - _START_SLACK_S)
        if not isinstance(stamp, (int, float)) or not oldest <= stamp <= now + FRESH_WINDOW_S:
            return None, "stale or from a clock that is off"
        self._seen[nonce] = stamp + FRESH_WINDOW_S
        return inner, ""

    def _open(self, envelope: dict) -> "tuple[dict, object, bytes] | None":
        """(message, its timestamp or None, nonce). The nonce is the decoded
        one: base64 text can be respelled without changing what it decodes to."""
        try:
            if envelope.get("type") != "enc" or envelope.get("v") != ENC_VERSION:
                return None
            nonce = base64.b64decode(envelope["n"])
            ct = base64.b64decode(envelope["c"])
            inner = json.loads(self._aead.decrypt(nonce, ct, _AAD))
            if not isinstance(inner, dict):
                return None
            return inner, inner.pop(STAMP_KEY, None), nonce
        except Exception:
            return None


def load_box(key_file: str) -> "E2EBox | None":
    """Build E2EBox from a key file. Returns None (with log) when the key file
    is unreadable/empty or cryptography is not installed — callers must treat
    that as 'channel disabled', never as 'continue in plaintext'."""
    from pathlib import Path
    try:
        secret = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning("notify: cannot read e2e_key_file %s: %s", key_file, exc)
        return None
    if not secret:
        logger.warning("notify: e2e_key_file %s is empty", key_file)
        return None
    try:
        return E2EBox(secret)
    except ImportError:
        logger.warning("notify: cryptography not installed (pip install 'local-code-agent[notify]')")
        return None
