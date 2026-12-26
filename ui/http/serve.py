"""Binding the port: addresses, TLS, pidfile, approval of new clients."""
from __future__ import annotations

import logging
import os
import threading
from http.server import ThreadingHTTPServer

logger = logging.getLogger(__name__)


def _write_project_pidfile_if_enabled(agent, port: int) -> str | None:
    """Write a per-project pidfile (0600) so the multi-project router
    can discover this process.

    Enabled when AGENT_PROJECT_PIDFILE_DIR is set in the environment, or
    when the router is controlling this process (AGENT_ROUTER_MANAGED=1).
    Returns the pidfile path or None.
    """
    if not os.environ.get("AGENT_PROJECT_PIDFILE_DIR") and not os.environ.get("AGENT_ROUTER_MANAGED"):
        return None
    try:
        from agent.ui_server.router import _write_project_pidfile
        workdir = getattr(agent.config.tools, "working_dir", os.getcwd())
        pidfile_dir = os.environ.get("AGENT_PROJECT_PIDFILE_DIR")
        return _write_project_pidfile(workdir, port, pidfile_dir=pidfile_dir)
    except Exception:
        logger.debug("http ui: project pidfile write failed", exc_info=True)
        return None


def _own_ips() -> list[str]:
    """Non-loopback IP literals of this machine (LAN, docker, VPN)."""
    import ipaddress
    from agent.ui_server.tls import local_names
    out = []
    for name in local_names():
        try:
            ip = ipaddress.ip_address(name)
        except ValueError:
            continue
        if not ip.is_loopback:
            out.append(name)
    return out


def _bind_server(handler, host: str, port: int,
                 tls_cert: str = "", tls_key: str = "") -> ThreadingHTTPServer:
    """Bind requested port; walk forward a little if it's taken.

    With a cert+key the socket is wrapped for HTTPS. Browsers only expose
    ``navigator.mediaDevices`` in a secure context, so dictation from a phone
    over a LAN IP needs TLS (loopback is exempt).
    """
    from agent.ui_server.quiet_http import QuietThreadingHTTPServer
    from agent.ui_server.tls import DualProtocolServer, server_context

    ctx = server_context(tls_cert, tls_key) if (tls_cert and tls_key) else None

    last_exc: OSError | None = None
    for p in range(port, port + 20):
        try:
            if ctx is not None:
                # Same port answers plain http:// with a redirect to https://.
                httpd = DualProtocolServer((host, p), handler)
                httpd.ssl_context = ctx
            else:
                httpd = QuietThreadingHTTPServer((host, p), handler)
        except OSError as exc:
            last_exc = exc
            continue
        return httpd
    raise last_exc  # type: ignore[misc]


def _start_connect_approvers(ui, console) -> None:
    """Route connection requests to the operator: open browser tabs (SSE) and,
    when stdin is a terminal, a prompt in the agent's own console."""
    import sys

    def _to_browsers(p) -> None:
        ui.bus.publish({"type": "connect_request", **p.public()})

    ui.clients.on_request(_to_browsers)

    def _external(p, allow, remember) -> None:
        console.print((f"[green]✓ {p.ip} allowed from a shell"
                       f"{' and remembered' if remember else ' for this session'}[/green]")
                      if allow else f"[red]✗ {p.ip} denied from a shell[/red]")
        ui.bus.publish({"type": "connect_done", "id": p.id})

    ui.clients.on_external_decision(_external)
    try:
        interactive = sys.stdin is not None and sys.stdin.isatty()
    except (ValueError, OSError):
        interactive = False
    if not interactive:
        return

    def _prompt(p) -> None:
        # User-Agent comes from a browser nobody has approved yet: as console
        # markup it could restyle or rewrite the prompt the operator answers.
        from rich.markup import escape as _esc
        console.print(f"\n[bold yellow]⚠ Connection attempt[/bold yellow] from [bold]{p.ip}[/bold] "
                      f"— code [bold cyan]{p.code}[/bold cyan]"
                      + (f" via Host [bold]{_esc(p.host)}[/bold]" if p.host else "")
                      + f"\n  [dim]{_esc(p.agent or 'unknown browser')}[/dim]\n"
                      "  Allow? [bold]s[/bold] = this session · [bold]r[/bold] = remember "
                      f"{ui.clients.remember_days} days · [bold]d[/bold] = deny  (then Enter)")

    def _reader() -> None:
        # Answers apply to the oldest pending request; nothing else reads stdin
        # once the HTTP UI is up.
        while True:
            try:
                line = sys.stdin.readline()
            except (ValueError, OSError):
                return
            if not line:
                return
            ans = line.strip().lower()
            pend = ui.clients.pending()
            if not pend:
                if ans:
                    console.print("[dim]no connection request is waiting[/dim]")
                continue
            p = min(pend, key=lambda x: x.created)
            if ans in ("s", "a", "y", "yes", "r"):
                ui.clients.decide(p.id, True, remember=(ans == "r"))
                console.print(f"[green]✓ {p.ip} allowed"
                              f"{' and remembered' if ans == 'r' else ' for this session'}[/green]")
            elif ans in ("d", "n", "no"):
                ui.clients.decide(p.id, False)
                console.print(f"[red]✗ {p.ip} denied[/red]")
            else:
                _prompt(p)
                continue
            ui.bus.publish({"type": "connect_done", "id": p.id})

    ui.clients.on_request(_prompt)
    threading.Thread(target=_reader, daemon=True, name="http-ui-connect-approver").start()


def _auto_tls(cfg, host: str, extra_hosts: list[str]) -> tuple[str, str, str]:
    """Self-signed cert per [ui] http_tls_auto: "lan" (default — only when the
    UI is reachable beyond loopback), "always", or "off". Returns
    (cert, key, fingerprint), or empty strings for plain HTTP."""
    mode = str(getattr(cfg, "http_tls_auto", "lan") or "off").lower()
    loopback = host in ("127.0.0.1", "localhost", "::1")
    if mode == "off" or (mode == "lan" and loopback):
        return "", "", ""
    try:
        from agent.ui_server.tls import ensure_cert, local_names
        cert, key, fp = ensure_cert(local_names(extra_hosts))
        return str(cert), str(key), fp
    except ImportError:
        logger.warning("http ui: self-signed TLS needs the 'cryptography' package — serving plain HTTP")
    except Exception:
        logger.warning("http ui: could not create a self-signed certificate — serving plain HTTP",
                       exc_info=True)
    return "", "", ""
