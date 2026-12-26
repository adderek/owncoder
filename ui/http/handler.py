"""HTTP routes: thin, everything they need is on the _HttpUI object."""
from __future__ import annotations

import json
import logging
import os
import queue
from http.server import BaseHTTPRequestHandler
from typing import TYPE_CHECKING

from agent.ui.http.page import _MANIFEST, _PAGE, _STATIC_ASSETS, _icon_png
from agent.ui.http.slash import _known_slash, _slash_catalog

if TYPE_CHECKING:
    from agent.ui.http.state import _HttpUI

logger = logging.getLogger(__name__)


def _make_handler(ui: _HttpUI):
    def _clients():
        # Absent on test doubles and router-managed processes: token-only access.
        return getattr(ui, "clients", None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # silence per-request stderr noise
            # Query stripped: `/?token=…` must not reach agent.log (sandbox-readable).
            from agent.ui_server.auth import redact_query
            logger.debug("http ui: %s " + fmt, self.client_address[0],
                         *(redact_query(a) for a in args))

        def _check_auth(self) -> bool:
            """Origin/Host + per-process token on every request.

            Origin/Host is the DNS-rebinding guard; the token is the
            authorisation: loopback alone lets any local process in, so a
            request must additionally carry the token printed at startup,
            either as `?token=…` (the page load, which is then handed the
            cookie) or as the cookie on every later request. A router-proxied
            request is authorised by the project secret instead (s5).
            Returns True if the request is allowed, False if it should be rejected.
            """
            from agent.ui_server.auth import constant_time_compare, origin_host_error, validate_origin_host
            if not getattr(ui, "any_host", False) and not validate_origin_host(self):
                self._json(origin_host_error(self), 403)
                return False
            # Project secret (s5): if running under a router, reject unproxied requests.
            secret = os.environ.get("AGENT_PROJECT_SECRET", "")
            if secret:
                given = self.headers.get("X-Project-Secret", "")
                if not given or not constant_time_compare(given, secret):
                    self._json({"error": "forbidden — direct access blocked (use router)"}, 403)
                    return False
                return True
            from agent.ui_server.auth import FOREIGN_ORIGIN_ERROR, foreign_origin_write
            if foreign_origin_write(self):
                self._json(FOREIGN_ORIGIN_ERROR, 403)
                return False
            if ui.auth.validate_cookie(self):
                return True
            if _clients() is not None:
                from agent.ui_server.auth import _extract_cookie
                from agent.ui_server.client_auth import COOKIE
                if _clients().validate(_extract_cookie(self, COOKIE) or "") is not None:
                    return True
            if ui.auth.validate_bootstrap(self):
                # Serve the response, and leave the cookie behind so the page's
                # fetch()/EventSource calls authorise without the URL.
                self._auth_cookie = ui.auth.session_cookie_header()
                return True
            if _clients() is not None and self.command == "GET" and \
                    self.path.split("?", 1)[0] in ("", "/", "/index.html"):
                # Unknown browser opening the page: ask the operator instead of a 403.
                from agent.ui_server.client_auth import WAIT_PAGE
                self._bytes(WAIT_PAGE.encode(), "text/html; charset=utf-8")
                return False
            self._json({"error": "forbidden — token required. Open the URL "
                                 "printed in the terminal at startup (it ends "
                                 "in /?token=…), or append ?token=… to this "
                                 "address."
                                 + (" Or open / to ask the operator for access."
                                    if _clients() is not None else "")}, 403)
            return False

        def _connect_api(self) -> bool:
            """Unauthenticated connect-request endpoints (Origin/Host still enforced).

            Returns True when the request was handled here.
            """
            path = self.path.split("?", 1)[0]
            if _clients() is None or path not in ("/api/connect", "/api/connect/status"):
                return False
            from agent.ui_server.auth import origin_host_error, validate_origin_host
            if not getattr(ui, "any_host", False) and not validate_origin_host(self):
                self._json(origin_host_error(self), 403)
                return True
            if os.environ.get("AGENT_PROJECT_SECRET", ""):
                return False   # router-managed: the router authenticates
            if path == "/api/connect" and self.command == "POST":
                p, claim, err = _clients().request(self.client_address[0],
                                                   self.headers.get("User-Agent", ""),
                                                   # Host only matters once any name is admitted.
                                                   self.headers.get("Host", "") if ui.any_host else "")
                self._json({"error": err} if err else
                           {"id": p.id, "code": p.code, "claim": claim}, 429 if err else 200)
                return True
            if path == "/api/connect/status" and self.command == "GET":
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                state, token, remember = _clients().status((q.get("id") or [""])[0],
                                                           (q.get("claim") or [""])[0])
                if token:
                    self._auth_cookie = _clients().cookie_header(token, remember, getattr(ui, 'tls', False))
                self._json({"state": state})
                return True
            return False

        def _emit_auth_cookie(self) -> None:
            """Hand over the token cookie after a ?token=… bootstrap."""
            hdr = getattr(self, "_auth_cookie", "")
            if hdr:
                self._auth_cookie = ""
                self.send_header("Set-Cookie", hdr)

        def _bytes(self, body: bytes, ctype: str, cache: str = "") -> None:
            # A browser that navigates away mid-response drops the socket; the
            # write then raises and the stdlib server dumps a traceback with
            # request locals in it. Nothing to do about it but note it.
            try:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if cache:
                    self.send_header("Cache-Control", cache)
                self._emit_auth_cookie()
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                logger.debug("http ui: client dropped during response: %s", exc)

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._emit_auth_cookie()
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                logger.debug("http ui: client dropped during response: %s", exc)

        def do_GET(self):
            if self._connect_api():
                return
            if not self._check_auth():
                return
            # The startup URL carries ?token=…, so match on the path alone.
            page_path = self.path.split("?", 1)[0]
            if page_path in ("", "/") or page_path.startswith("/index"):
                self._bytes(_PAGE.encode(), "text/html; charset=utf-8")
            elif self.path in _STATIC_ASSETS:
                content_type, body = _STATIC_ASSETS[self.path]
                self._bytes(body, content_type, cache="no-cache")
            elif self.path == "/api/state":
                self._json(ui.state())
            elif self.path == "/api/clients":
                self._json({"enabled": _clients() is not None, "clients": [
                    {"id": c.id, "ip": c.ip, "agent": c.agent, "remember": c.remember,
                     "last_seen": c.last_seen, "expires": c.expires}
                    for c in (_clients().clients() if _clients() else [])],
                    "pending": [p.public() for p in (_clients().pending() if _clients() else [])]})
            elif self.path == "/api/context":
                self._json(ui.context_info())
            elif self.path == "/api/modelcalls":
                self._json(ui.modelcalls_info())
            elif self.path == "/api/stats":
                self._json(ui.stats_info())
            elif self.path.startswith("/api/memory"):
                from urllib.parse import parse_qs, urlparse
                parsed = urlparse(self.path)
                q = parse_qs(parsed.query)
                one = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
                if parsed.path == "/api/memory/tiers":
                    self._json(ui.memory_tiers())
                elif parsed.path == "/api/memory/browse":
                    raw = one("limit", "50")
                    limit = int(raw) if raw.isdigit() else 50
                    self._json(ui.memory_browse(
                        one("tier", "note"), one("q"), max(1, min(500, limit))))
                elif parsed.path == "/api/memory/item":
                    self._json(ui.memory_item(one("tier", "note"), one("id")))
                else:
                    self._json(ui.memory_info(deep=one("deep", "0") == "1"))
            elif self.path.startswith("/api/units/"):
                from urllib.parse import parse_qs, urlparse
                parsed = urlparse(self.path)
                self._json(ui.units_api(parsed.path.removeprefix("/api/units/"),
                                        parse_qs(parsed.query)))
            elif self.path.startswith("/api/sessions"):
                from urllib.parse import parse_qs, urlparse
                _qs = parse_qs(urlparse(self.path).query)
                q = (_qs.get("q") or [""])[0]
                sort = (_qs.get("sort") or ["updated"])[0]
                self._json(ui.sessions_info(q, sort))
            elif self.path.startswith("/api/history"):
                from urllib.parse import parse_qs, urlparse
                sid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
                self._json(ui.history_info(sid))
            elif self.path.startswith("/api/tokstats"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                self._json(ui.tokstats_info((qs.get("id") or [""])[0],
                                            (qs.get("seq") or [""])[0]))
            elif self.path.startswith("/api/qa"):
                from urllib.parse import parse_qs, urlparse
                sid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
                self._json(ui.qa_info(sid))
            elif self.path.startswith("/api/diff"):
                from urllib.parse import parse_qs, urlparse
                fp = (parse_qs(urlparse(self.path).query).get("file") or [""])[0]
                self._json(ui.diff_info(fp))
            elif self.path.startswith("/api/changeset"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                turn = (qs.get("turn") or [""])[0]
                fp = (qs.get("file") or [""])[0]
                sid = (qs.get("id") or [""])[0]
                self._json(ui.changeset_info(turn, fp, sid))
            elif self.path == "/manifest.webmanifest":
                self._bytes(_MANIFEST.encode(), "application/manifest+json")
            elif self.path in ("/icon-192.png", "/icon-512.png"):
                size = 512 if "512" in self.path else 192
                self._bytes(_icon_png(size), "image/png",
                            cache="public, max-age=86400")
            elif self.path.startswith("/api/search"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                self._json(ui.search_session((qs.get("q") or [""])[0],
                                             (qs.get("id") or [""])[0]))
            elif self.path.startswith("/api/files"):
                from urllib.parse import parse_qs, urlparse
                q = (parse_qs(urlparse(self.path).query).get("q") or [""])[0]
                self._json(ui.file_list(q))
            elif self.path == "/api/triggers":
                self._json(ui.triggers_info())
            elif self.path == "/api/plan":
                self._json(ui.plan_info())
            elif self.path == "/api/models":
                self._json(ui.models_info())
            elif self.path == "/api/model_setup":
                self._json(ui.model_setup_info())
            elif self.path == "/api/slash":
                self._json({"commands": _slash_catalog(),
                            "known": sorted(_known_slash())})
            elif self.path == "/api/heal":
                self._json(ui.heal_info())
            elif self.path == "/api/grants":
                self._json(ui.grants_info())
            elif self.path == "/api/remote":
                self._json(ui.remote_info())
            elif self.path == "/api/usb":
                self._json(ui.usb_info())
            elif self.path.startswith("/api/usb/snippet"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                g = lambda k: (q.get(k) or [""])[0]
                self._json(ui.usb_snippet(g("dev"), g("name"), g("desc"), g("serial") != "0"))
            elif self.path.startswith("/api/todos"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                self._json(ui.todos_info(status=(q.get("status") or [""])[0],
                                         kind=(q.get("type") or [""])[0],
                                         limit=int((q.get("limit") or ["100"])[0] or 100)))
            elif self.path.startswith("/api/todo"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                self._json(ui.todo_info((q.get("id") or [""])[0]))
            elif self.path == "/api/background":
                try:
                    self._json({"jobs": ui.server.background_info()})
                except Exception as exc:
                    self._json({"jobs": [], "error": str(exc)})
            elif self.path.startswith("/api/gitlog"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                n = (qs.get("n") or ["50"])[0]
                n = int(n) if str(n).isdigit() else 50
                all_b = (qs.get("all") or ["1"])[0] in ("1", "true", "yes")
                sub = (qs.get("sub") or [""])[0]
                self._json(ui.git_log_info(n=n, all_branches=all_b, sub=sub))
            elif self.path == "/api/events":
                self._sse()
            else:
                self._json({"error": "not found"}, 404)

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._emit_auth_cookie()
            self.end_headers()
            q = ui.bus.subscribe()
            ui.beacon()
            ui.bus.publish({"type": "live"})
            try:
                while True:
                    try:
                        ev = q.get(timeout=15)
                        data = json.dumps(ev)
                    except queue.Empty:
                        data = None
                    try:
                        if data is None:
                            self.wfile.write(b": keepalive\n\n")
                        else:
                            self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
            finally:
                ui.bus.unsubscribe(q)
                ui.beacon()
                ui.bus.publish({"type": "live"})

        def do_POST(self):
            if self._connect_api():
                return
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                self._json({"error": "bad json"}, 400)
                return
            if self.path == "/api/tokstats":
                self._json(ui.set_token_stats(bool(payload.get("enabled"))))
                return
            if self.path == "/api/connect/decide":
                if _clients() is None:
                    self._json({"error": "connection approval is off"}, 400)
                    return
                ok = _clients().decide(str(payload.get("id") or ""), bool(payload.get("allow")),
                                       bool(payload.get("remember")))
                if ok:
                    ui.bus.publish({"type": "connect_done", "id": str(payload.get("id") or "")})
                self._json({"ok": ok} if ok else {"error": "no such pending request (expired?)"})
                return
            if self.path == "/api/clients/revoke":
                ok = _clients() is not None and _clients().revoke(str(payload.get("id") or ""))
                self._json({"ok": bool(ok)})
                return
            if self.path.startswith("/api/units/"):
                self._json(ui.units_action(self.path.removeprefix("/api/units/"), payload))
                return
            if self.path == "/api/chat":
                text = str(payload.get("text") or "").strip()
                if not text:
                    self._json({"error": "empty"}, 400)
                    return
                sid = str(payload.get("session_id") or "")
                if text.startswith("/") and not sid:
                    self._json({"ok": True, "injected": False,
                                "slash": ui.submit_slash(text)})
                elif sid:
                    self._json({"ok": True, "status": ui.submit_to(sid, text)})
                else:
                    self._json({"ok": True, "injected": ui.submit(text)})
            elif self.path == "/api/stop":
                mode = str(payload.get("mode") or "soft").lower()
                ui.request_stop("hard" if mode == "hard" else "soft")
                self._json({"ok": True})
            elif self.path == "/api/loopguard":
                choice = str(payload.get("choice") or "stop")
                if choice not in ("continue", "stop", "kill"):
                    self._json({"ok": False, "msg": f"bad choice {choice!r}"}, 400)
                elif ui.loop_guard_choice(choice):
                    self._json({"ok": True})
                else:
                    self._json({"ok": False, "msg": "no loop-guard prompt pending"})
            elif self.path == "/api/permission":
                choice = str(payload.get("choice") or "")
                if ui.permissions.answer(str(payload.get("id") or ""), choice):
                    self._json({"ok": True})
                else:
                    self._json({"ok": False, "msg": "this permission prompt is no longer "
                                                    "waiting, or unknown choice"}, 400)
            elif self.path == "/api/model":
                self._json(ui.model_action(payload))
            elif self.path == "/api/background":
                jid = payload.get("id")
                try:
                    ok = bool(jid is not None and ui.server.kill_background(int(jid)))
                except Exception:
                    ok = False
                self._json({"ok": ok} if ok else
                           {"ok": False, "msg": f"job {jid} not found or not killable"})
            elif self.path == "/api/session":
                self._json(ui.session_action(payload))
            elif self.path == "/api/regenerate":
                if ui.busy:
                    self._json({"ok": False, "msg": "a turn is running"})
                else:
                    self._json(ui.drop_last_exchange())
            elif self.path == "/api/rewind":
                if ui.busy:
                    self._json({"ok": False, "msg": "a turn is running"})
                else:
                    self._json(ui.rewind_to_user(payload.get("from_end"),
                                                 str(payload.get("text") or "")))
            elif self.path == "/api/upload":
                fname = str(payload.get("filename") or "")
                data = str(payload.get("data") or "")
                self._json(ui.upload_file(fname, data))
            elif self.path == "/api/voice":
                self._json(ui.voice_feed(payload))
            elif self.path == "/api/heal":
                self._json(ui.heal_action(payload))
            elif self.path == "/api/grants":
                self._json(ui.grant_action(payload))
            elif self.path == "/api/remote":
                self._json(ui.remote_action(payload))
            elif self.path == "/api/usb":
                self._json(ui.usb_action(payload))
            elif self.path == "/api/todo":
                self._json(ui.todo_action(payload))
            else:
                self._json({"error": "not found"}, 404)

    return Handler
