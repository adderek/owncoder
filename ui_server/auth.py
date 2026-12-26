"""HTTP auth helpers for the multi-project router and project processes (s5).

Origin/Host validation blocks DNS-rebinding (foreign domain → 127.0.0.1).
Session tokens protect against unauthorised cross-project access.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from http.server import BaseHTTPRequestHandler


def _extra_allowed_hosts() -> set[str]:
    """Additional allowed hosts from the AGENT_ALLOWED_HOSTS env var.

    Set from config.ui.allowed_hosts at server startup (see
    agent/ui/http_loop.py) so the allow-list is configurable via agent.toml /
    agent.yaml or the --allow-host CLI flag instead of being hardcoded. The
    env var is inherited by router-spawned project processes, so both the
    router and the project processes honour it.
    """
    raw = os.environ.get("AGENT_ALLOWED_HOSTS", "")
    return {h.strip() for h in raw.split(",") if h.strip()}


def _host_name(host: str) -> str:
    """Hostname part of a Host header value: port and IPv6 brackets removed."""
    host = host.strip()
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    if host.count(":") == 1:
        return host.split(":", 1)[0]
    if host.count(":") > 1:
        # Unbracketed IPv6, as address:port (some clients) or bare. Port
        # first: `::1:8180` also parses whole, as a different address. Either
        # way the result is an IP literal, never a name DNS could repoint.
        import ipaddress
        for cand in (host.rsplit(":", 1)[0], host):
            try:
                ipaddress.ip_address(cand)
                return cand
            except ValueError:
                continue
    return host


def _name_allowed(name: str, allowed: set[str]) -> bool:
    """Is *name* this server: an allow-listed name or a loopback IP literal.

    Loopback is decided by parsing the address, never by prefix: `127.evil.com`
    is a hostname an attacker can point at 127.0.0.1, which is exactly the
    DNS-rebinding request this check exists to refuse.
    """
    import ipaddress
    name = name.strip().lower().rstrip(".")
    if name in {a.lower() for a in allowed}:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _rejected_name(handler: BaseHTTPRequestHandler) -> str:
    """The Host/Origin hostname that failed the allow-list, sanitised for echoing."""
    from urllib.parse import urlparse
    allowed = {"127.0.0.1", "localhost", "::1"} | _extra_allowed_hosts()
    names = []
    host = handler.headers.get("Host", "")
    if host:
        names.append(_host_name(host))
    origin = handler.headers.get("Origin", "")
    if origin:
        try:
            names.append(urlparse(origin).hostname or "")
        except ValueError:
            pass
    for n in names:
        if n and not _name_allowed(n, allowed):
            clean = "".join(c for c in n if c.isalnum() or c in ".-:")[:80]
            return clean
    return ""


def origin_host_error(handler: BaseHTTPRequestHandler) -> dict:
    """403 body for a failed Origin/Host check, naming the flag that fixes it.

    The allow-list holds the name the BROWSER typed for this server (what
    arrives in Host), not the client's own address — the common mix-up.
    """
    name = _rejected_name(handler)
    msg = "forbidden — bad Origin/Host"
    if name:
        msg += (f": '{name}' is not allowed. This list names the SERVER as typed in the "
                f"address bar (not your client's IP). If '{name}' is this server, restart "
                f"with --allow-host {name} (or [ui] allowed_hosts in agent.toml/agent.yaml).")
    return {"error": msg}


def validate_origin_host(handler: BaseHTTPRequestHandler) -> bool:
    """Reject if Origin or Host header points to a non-loopback / foreign host.

    Called on EVERY request, even single-project on loopback.
    Blocks DNS-rebinding: a foreign domain resolving to 127.0.0.1 is rejected
    because the browser's Origin header reflects the foreign domain.
    """
    host = handler.headers.get("Host", "")
    origin = handler.headers.get("Origin", "")

    # Loopback or localhost are always allowed; extra hosts come from config.
    allowed_hosts = {"127.0.0.1", "localhost", "::1"} | _extra_allowed_hosts()

    if host:
        if not _name_allowed(_host_name(host), allowed_hosts):
            return False

    if origin:
        # Origin is a full URL: https://example.com:8080
        # Extract the hostname portion.
        try:
            from urllib.parse import urlparse
            parsed = urlparse(origin)
            origin_host = parsed.hostname or ""
        except Exception:
            origin_host = ""
        if origin_host and not _name_allowed(origin_host, allowed_hosts):
            return False

    return True


def foreign_origin_write(handler: BaseHTTPRequestHandler) -> bool:
    """Is this a write sent by a page of another server on the same host?
    Such a request is refused even when it carries a valid cookie.

    Cookies ignore ports, and SameSite counts every port of a host as one site.
    So a page on `127.0.0.1:3000` (say, the dev server the agent has just
    started) can POST here with our cookie attached and approve the agent's own
    prompts. Browsers always send Origin with such a POST. "null" is what a page
    that hides its origin sends; ours never does.

    An allowed Origin under another name than Host is a reverse proxy that
    rewrites Host, and stays accepted: SameSite keeps the cookie from it if it
    is not.
    """
    if getattr(handler, "command", "GET") in ("GET", "HEAD"):
        return False
    origin = handler.headers.get("Origin", "")
    if not origin:
        return False            # not a browser; the token still applies
    from urllib.parse import urlsplit
    default = {"https": 443}.get(origin.split(":", 1)[0].lower(), 80)
    try:
        o = urlsplit(origin)
        h = urlsplit("//" + handler.headers.get("Host", ""))
        o_name, o_port = _site_name(o.hostname or ""), o.port or default
        h_name, h_port = _site_name(h.hostname or ""), h.port or default
    except ValueError:
        return True
    return not o_name or (o_name == h_name and o_port != h_port)


FOREIGN_ORIGIN_ERROR = {"error": (
    "forbidden — sent by a page that is not the one served here (Origin and Host "
    "differ in port). Behind a reverse proxy, pass the browser's Host header on "
    "with its port.")}


def _site_name(name: str) -> str:
    """*name* for comparison; every loopback spelling is one name."""
    name = name.lower().rstrip(".")
    return "localhost" if _name_allowed(name, {"localhost"}) else name


# ── Session token ────────────────────────────────────────────────────────────

_QUERY_RE = re.compile(r"\?[^\s\"]*")


def redact_query(value):
    """*value* with every URL query string replaced by `?…`.

    For access-log lines: the bootstrap URL carries `?token=…`, and the log is
    readable from inside the sandbox — a token there is the whole UI API,
    permission prompts included. Non-strings pass through.
    """
    return _QUERY_RE.sub("?…", value) if isinstance(value, str) else value

# Cookie name for the double-submit token.
_TOKEN_COOKIE = "owncoder_auth"
# Header name for the double-submit token (CSRF protection).
_TOKEN_HEADER = "X-Owncoder-Auth"
# Token TTL (seconds) — regenerated on login.
_TOKEN_TTL = 86400 * 7  # 7 days


def generate_auth_token(secret: bytes | None = None) -> str:
    """Generate a random session token (URL-safe, 43 chars)."""
    return secrets.token_urlsafe(32)


def constant_time_compare(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


class AuthState:
    """Per-process auth state: token + secret for router↔project trust."""

    def __init__(self, *, token: str = "", project_secret: str = ""):
        self.token = token or generate_auth_token()
        self.project_secret = project_secret or secrets.token_urlsafe(32)
        self._hash = hashlib.sha256(self.token.encode()).hexdigest()

    def validate_token(self, candidate: str) -> bool:
        return constant_time_compare(
            hashlib.sha256(candidate.encode()).hexdigest(), self._hash)

    def validate_request(self, handler: BaseHTTPRequestHandler) -> bool:
        """Full validation for a project process: Origin/Host + token or secret.

        Returns True if the request is authorised.
        """
        if not validate_origin_host(handler):
            return False

        # Project secret (router↔project, §7.1) — set via X-Project-Secret header.
        if self.project_secret:
            given = handler.headers.get("X-Project-Secret", "")
            if constant_time_compare(given, self.project_secret):
                return True

        # Session token — cookie double-submit.
        cookie_token = _extract_cookie(handler, _TOKEN_COOKIE)
        header_token = handler.headers.get(_TOKEN_HEADER, "")

        if cookie_token and header_token and cookie_token == header_token:
            return self.validate_token(cookie_token)

        # Query-string token — SSE only (GET /api/events), with TTL check.
        if handler.command == "GET" and handler.path.startswith("/api/events"):
            qs_token = _extract_query_param(handler.path, "token")
            if qs_token and self.validate_token(qs_token):
                return True

        return False

    def session_cookie_header(self) -> str:
        """Set-Cookie value carrying the per-process token."""
        return (f"{_TOKEN_COOKIE}={self.token}; Path=/; HttpOnly; "
                "SameSite=Strict; Max-Age=604800")

    def validate_cookie(self, handler: BaseHTTPRequestHandler) -> bool:
        """Authorised by the token cookie alone.

        SameSite=Strict covers other sites: their requests do not carry the
        cookie at all. It does not cover other ports of this host;
        foreign_origin_write catches writes from those.
        """
        tok = _extract_cookie(handler, _TOKEN_COOKIE)
        return bool(tok) and self.validate_token(tok)

    def validate_bootstrap(self, handler: BaseHTTPRequestHandler) -> bool:
        """One-shot `?token=…` from the URL printed at startup (GET only).

        This is how the browser gets its first cookie: the token is only ever
        printed to the terminal, so a process that did not read the terminal
        cannot present it. GET-only because it may appear in URLs/logs.
        """
        if handler.command != "GET":
            return False
        tok = _extract_query_param(handler.path, "token")
        return bool(tok) and self.validate_token(tok)

    def auth_required(self, project_count: int, bind_host: str) -> bool:
        """Whether auth is required given the current state."""
        if project_count > 1:
            return True
        if bind_host not in ("127.0.0.1", "localhost", "::1"):
            return True
        return False

    def set_auth_cookie(self, handler: BaseHTTPRequestHandler) -> None:
        """Set the double-submit cookie and return the header token for the client."""
        handler.send_header(
            "Set-Cookie",
            f"{_TOKEN_COOKIE}={self.token}; "
            "Path=/; HttpOnly; SameSite=Strict; Max-Age=604800",
        )
        handler.send_header(_TOKEN_HEADER, self.token)


def _extract_cookie(handler: BaseHTTPRequestHandler, name: str) -> str:
    cookie_header = handler.headers.get("Cookie", "")
    if not cookie_header:
        return ""
    for part in cookie_header.split(";"):
        part = part.strip()
        if part.startswith(name + "="):
            return part[len(name) + 1:]
    return ""


def _extract_query_param(path: str, name: str) -> str:
    from urllib.parse import parse_qs, urlparse
    qs = parse_qs(urlparse(path).query)
    return (qs.get(name) or [""])[0]
