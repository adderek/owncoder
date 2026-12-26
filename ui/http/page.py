"""The page itself: HTML, icons, manifest and static files."""
from __future__ import annotations

import json
from pathlib import Path


def _png_icon(size: int, bg=(0x1c, 0x1f, 0x26), fg=(0x6a, 0xa6, 0xff)) -> bytes:
    """The favicon as a real PNG, rasterised here rather than shipped.

    Android takes the SVG in the manifest, but iOS only accepts PNG for a
    home-screen icon, and a LAN agent on a phone is exactly where "add to home
    screen" earns its keep. A rounded square with a dot is little enough to
    draw by hand: no image library, no binary blob in the tree.
    """
    import struct
    import zlib

    r = size * 0.22          # corner radius
    cx = cy = (size - 1) / 2
    rad = size * 0.25        # dot radius
    rows = bytearray()
    for y in range(size):
        rows.append(0)       # PNG filter type 0 for this scanline
        for x in range(size):
            # Rounded-rect mask: only the corner quadrants are curved.
            dx = max(r - x, x - (size - 1 - r), 0.0)
            dy = max(r - y, y - (size - 1 - r), 0.0)
            inside = (dx * dx + dy * dy) <= r * r
            if not inside:
                rows.extend((0, 0, 0, 0))
                continue
            if (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad:
                rows.extend((*fg, 255))
            else:
                rows.extend((*bg, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)   # 8-bit RGBA
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
            + chunk(b"IEND", b""))


_ICON_CACHE: dict[int, bytes] = {}


def _icon_png(size: int) -> bytes:
    if size not in _ICON_CACHE:
        _ICON_CACHE[size] = _png_icon(size)
    return _ICON_CACHE[size]


_MANIFEST = json.dumps({
    "name": "owncoder",
    "short_name": "owncoder",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#16181d",
    "theme_color": "#1e2128",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png",
         "purpose": "any maskable"},
    ],
})


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>owncoder</title>
<link rel="icon" id="favicon" href="data:,">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="apple-touch-icon" href="/icon-192.png">
<meta name="theme-color" content="#1e2128">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="stylesheet" href="/static/app.css">
</head>
<body data-layout="center">
<div id="header">
  <button class="icon" id="lefttoggle" title="Sessions panel — Ctrl+B toggles, Alt+↑/↓ switches session" aria-label="Toggle sessions panel">☰</button>
  <b id="brand" data-hprio="0">owncoder</b>
  <button type="button" class="chip btn" id="model" data-hprio="3" title="Click to manage models"></button>
  <select class="chip btn unset" id="modepick" data-hprio="4" title="Work mode for this session — pick one" aria-label="Work mode" style="display:none"></select>
  <button type="button" class="chip btn" id="simplechip" data-hprio="3" title="Model choice: where · model · effort — click to change" aria-haspopup="menu" aria-expanded="false" style="display:none"></button>
  <button type="button" class="chip btn" id="session" data-hprio="2" title="Current session — click for the sessions panel"></button>
  <button type="button" class="chip btn" id="workdir" title="Project directory (session-scoped) — click to manage access"></button>
  <button type="button" class="chip btn" id="privchip" data-hprio="2" title="Session privacy mode — click for off-the-record options" aria-haspopup="menu" aria-expanded="false">▪ standard ▾</button>
  <div id="statuswrap" data-hprio="3"><span id="dot"></span><span id="status" role="status" aria-live="polite">idle</span></div>
  <button type="button" class="chip btn" id="layout" title="Cycle chat width: centered / wide / full">center</button>
  <button type="button" class="chip btn" id="cmdmenu" title="All commands, grouped — no need to know the names (Ctrl+K)">☰ commands</button>
  <button type="button" class="chip btn" id="viewchip" title="What the main panel is showing — click to go back to the conversation" style="display:none"></button>
  <button type="button" class="chip btn" id="condchip" title="Condensed Q/A view — one line per turn, click rows to expand">≣ Q/A</button>
  <button type="button" class="chip btn" id="iostats" title="Session totals: prompt in / completion out / est. USD cost (paid-tier only). Click for per-model split">↑0 ↓0</button>
  <button type="button" class="chip btn" id="bgchip" title="Background jobs running — click to review / kill" style="display:none">⚙0</button>
  <button type="button" class="chip btn" id="planchip" title="Active plan — click for the steps" style="display:none">◑</button>
  <button type="button" id="tokenwrap" data-hprio="2" title="Click for context buffer breakdown" aria-label="Context buffer usage — click for the breakdown"><div id="tokenbar"><div id="tokenfill"></div></div><span id="tokens"></span></button>
  <button type="button" class="chip btn" id="compact" title="Summarise the oldest messages to free context" style="display:none">⇘ compact</button>
  <button class="icon on" id="tokstatstoggle" title="Token confidence overlay: off — click to capture per-token logprobs (perplexity, entropy) for new model calls" aria-label="Toggle token confidence overlay">ppl</button>
  <button class="icon" id="notifytoggle" title="Notify me when the agent needs an answer or finishes" aria-label="Toggle desktop notifications">🔕</button>
  <button class="icon" id="themetoggle" title="Theme: dark (click to cycle)" aria-label="Cycle theme">◐</button>
  <button type="button" class="chip btn" id="editdone" title="Leave layout edit mode (Esc)">✓ done editing</button>
  <button class="icon" id="hdrmenu" title="More — header items that did not fit or were tucked away; layout editing" aria-label="More header items" aria-haspopup="menu" aria-expanded="false">⋯</button>
  <button class="icon" id="righttoggle" title="Details panel" aria-label="Toggle details panel">☰</button>
</div>
<!-- Header overflow menu. Holds header items that did not fit the bar (moved
     here automatically, back when there is room) and the ones tucked away in
     layout edit mode. The items are the real elements, moved — not copies. -->
<div id="hdrpanel" class="hidden" role="menu" aria-label="More header items">
  <button type="button" class="sbtn" id="editlayout" title="Edit layout: drag drawer sections by ⠿ (also between drawers); click a header item to tuck it into this menu or put it back">✎ edit layout</button>
  <div id="hdritems"></div>
  <div id="hdrempty" class="dim">nothing tucked away</div>
</div>
<!-- Command menu. The slash palette only helps someone who already knows the
     name; this is the same catalogue arranged by what each command is for. -->
<div id="cmdsheet" class="hidden" role="dialog" aria-modal="true" aria-label="Commands">
  <div id="cmdpanel">
    <div id="cmdhead">
      <input id="cmdfilter" placeholder="filter commands…" aria-label="Filter commands">
      <button class="sbtn" id="cmdclose" title="Close (Esc)">✕</button>
    </div>
    <div id="cmdlist">—</div>
  </div>
</div>
<div id="main">
<div id="backdrop"></div>
<aside id="left"><div class="aside-inner">
  <div class="ptitle">Sessions <button class="sbtn" id="sessnew" title="Start a fresh session">＋ new</button><button class="sbtn" id="sesscopyid" title="Copy the current session ID to the clipboard">⧉ id</button></div>
  <div class="dsec"><pre id="sessinfo">—</pre></div>
  <div class="foldzone" data-zone="left">
  <details id="sessfold" class="dfold">
    <summary class="dhead">recent sessions <span id="sesscount" class="chip"></span></summary>
    <input id="sessfilter" placeholder="search sessions — name, topic, tags…" class="sess-filter">
    <div class="sess-sortbar">
      <label for="sesssort">sort</label>
      <select id="sesssort" class="sess-sort" title="Order of the session list">
        <option value="updated">last activity</option>
        <option value="created">started</option>
        <option value="name">name</option>
        <option value="tag">kind &amp; tags</option>
        <option value="messages">size</option>
        <option value="relevance">best match</option>
      </select>
    </div>
    <div id="sesslist" class="sess-list">—</div>
  </details>
  <details id="accessfold" class="dfold">
    <summary class="dhead">access — allowed paths <span id="d-access" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="accessbody">—</div>
    <div class="acc-add">
      <input id="accpath" placeholder="/path or relative to project">
      <select id="accmode"><option value="ro">ro</option><option value="rw">rw</option></select>
      <button class="sbtn" id="accadd">add</button>
    </div>
  </details>
  <details id="remotefold" class="dfold">
    <summary class="dhead">remote — SSH hosts <span id="remotecount" class="chip"></span><span id="d-remote" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="remotebody">—</div>
  </details>
  <details id="usbfold" class="dfold">
    <summary class="dhead">usb — devices <span id="usbcount" class="chip"></span><span id="d-usb" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="usbbody">—</div>
  </details>
  <details id="planfold" class="dfold">
    <summary class="dhead">plan &amp; goal <span id="plancount" class="chip"></span><span id="d-plan" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="planbody">—</div>
  </details>
  <details id="trigfold" class="dfold">
    <summary class="dhead">schedules &amp; watches <span id="trigcount" class="chip"></span><span id="d-trig" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="trigbody">—</div>
  </details>
  <details id="todofold" class="dfold">
    <summary class="dhead">backlog <span id="todocount" class="chip"></span><span id="d-todo" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div class="todo-filters">
      <select id="todostatus" title="Filter by status"><option value="">open</option></select>
      <select id="todotype" title="Filter by type"><option value="">all types</option></select>
    </div>
    <div id="todobody">—</div>
    <div class="todo-add">
      <input id="todotitle" placeholder="new item…">
      <select id="todonewtype"></select>
      <select id="todopri" title="Priority"><option value="1">P1</option><option value="2">P2</option><option value="3" selected>P3</option><option value="4">P4</option><option value="5">P5</option></select>
      <button class="sbtn" id="todoadd">add</button>
    </div>
  </details>
  </div>
  <div class="placeholder">Attach files with the 📎 button by the message box.</div>
</div></aside>
<div class="resizer hidden" id="resize-left" title="Drag to resize; drag past the edge to close"></div>
<div id="center">
<!-- Task editor. Takes over the centre column instead of overlaying the chat:
     managing work and talking to the agent are different activities, and the
     description field is unusable at drawer width. -->
<div id="taskpane" class="hidden">
  <div id="taskbar">
    <button class="sbtn" id="taskback" title="Back to the conversation">← chat</button>
    <span id="taskid" class="dim"></span>
    <span id="tasksaved" class="dim"></span>
  </div>
  <input id="tasktitle" placeholder="Title">
  <textarea id="taskbody" placeholder="Description — what, why, how it will be checked."></textarea>
  <div id="taskmeta">
    <label>type <select id="tasktype"></select></label>
    <label>status <select id="taskstatus"></select></label>
    <label>priority <select id="taskpri"><option value="1">P1</option><option value="2">P2</option><option value="3">P3</option><option value="4">P4</option><option value="5">P5</option></select></label>
    <label>tags <input id="tasktags" placeholder="comma,separated"></label>
  </div>
  <div id="taskactions">
    <button class="sbtn" id="tasksave">Save</button>
    <span id="taskinfo" class="dim"></span>
  </div>
</div>
<!-- Memory browser. Same centre-column takeover as the task editor: reading
     what the agent remembers is its own activity, and a drawer is too narrow
     for a note body. -->
<div id="mempane" class="hidden">
  <div id="membar">
    <button class="sbtn" id="memback" title="Back to the conversation">← chat</button>
    <b>🧠 Memory &amp; indexes</b>
    <button class="sbtn" id="memunits" title="Navigate described code units: files, parent/children, calls, source">🧬 explore units</button>
    <input id="memsearch" placeholder="search this tier…">
  </div>
  <div id="memmain">
    <div id="memrail">—</div>
    <div id="memlist">—</div>
    <div id="memdetail" class="dim">Pick an entry to read it.</div>
  </div>
</div>
<!-- Code-unit explorer: the AI descriptions of code (any language, asm,
     binaries) navigated the way the code is — file, roll-up → parts, calls —
     with the code the description is about beside it. -->
<div id="unitpane" class="hidden">
  <div id="unitbar">
    <button class="sbtn" id="unitback" title="Back to the conversation">← chat</button>
    <b>🧬 Code units</b>
    <select id="unittier" title="Which unit store"></select>
    <input id="unitsearch" placeholder="search descriptions / names…">
    <label class="unit-sem" title="Search by meaning (embeds the query) instead of by words">
      <input type="checkbox" id="unitsem"> ≈ meaning</label>
    <select id="unitlevel" title="Level filter"><option value="">any level</option></select>
    <select id="unitstatus" title="Status filter"><option value="">any status</option>
      <option>described</option><option>grouped</option><option>pending</option>
      <option>stale</option></select>
    <select id="unitconf" title="Model confidence"><option value="">any confidence</option>
      <option>low</option><option>medium</option><option>high</option></select>
    <select id="unitreview" title="Reviewer state"><option value="">any review</option>
      <option value="wrong">✗ judged wrong</option><option value="ok">✓ judged right</option>
      <option value="human">✎ corrected</option></select>
  </div>
  <div id="unitmain">
    <div id="unitfilescol">
      <input id="unitfileq" placeholder="filter files…">
      <div id="unitfiles">—</div>
    </div>
    <div id="unittree">Pick a file, or search.</div>
    <div id="unitdetail" class="dim">Pick a unit to read its description.</div>
  </div>
</div>
<!-- Model setup editor: role pins, hand-ordered ladder, effort, named
     profiles. Drag model chips onto the ladder or a role slot; everything is a
     draft until "Apply to session". -->
<div id="setuppane" class="hidden">
  <div id="setupbar">
    <button class="sbtn" id="setupback" title="Back to the conversation">← chat</button>
    <b>🧩 Model setup</b>
    <span class="ms-prof">profile
      <select id="msprof"></select>
      <button class="sbtn" id="msload" title="Load the profile into the editor (Apply to use it)">load</button>
      <button class="sbtn" id="mssave" title="Save the editor contents as a named profile">save as…</button>
      <button class="sbtn" id="msdel" title="Delete the selected profile">delete</button>
    </span>
  </div>
  <div id="msnote" class="dim"></div>
  <div id="setupmain">
    <section class="ms-col"><h4>Models <span class="dim">drag →</span></h4>
      <div id="mspalette" class="ms-zone" data-zone="palette"></div></section>
    <section class="ms-col"><h4>Ladder <span class="dim">weak ↓ strong</span>
      <button class="sbtn" id="msauto" title="Forget the hand order — rank by model power">auto order</button></h4>
      <div id="msladder" class="ms-zone" data-zone="ladder"></div></section>
    <section class="ms-col"><h4>Role pins <span class="dim">drop a model on a role</span>
      <button class="sbtn" id="msunpin" title="Unpin every role">clear</button></h4>
      <div id="mspins"></div></section>
  </div>
  <div id="setupfoot">
    <span>effort <span id="mseffort" class="ms-seg"></span></span>
    <span id="msdirty" class="dim"></span>
    <button class="sbtn" id="msrevert">revert</button>
    <button class="sbtn ms-primary" id="msapply">Apply to session</button>
  </div>
</div>
<div id="log"></div>
<button id="jumpdown" class="hidden" title="Jump to latest">↓ new output</button>
<div id="turnnav" class="hidden">
  <button type="button" id="turnprev" title="Previous question ( [ )" aria-label="Previous question">↑</button>
  <button type="button" id="turnnext" title="Next question ( ] )" aria-label="Next question">↓</button>
</div>
<button type="button" id="tobottom" class="at-end" title="Scroll to bottom" aria-label="Scroll to bottom">⤓</button>
<div id="inputrow"><div class="row">
  <input type="file" id="attachfile" multiple style="display:none">
  <button class="icon" id="attach" title="Attach a file — saved under .agent/uploads, a reference is inserted into your message">📎</button>
  <button class="icon" id="mic" title="Dictate — press to record; a pause ends it">🎤</button>
  <select id="miclang" title="Dictation language — auto lets the model detect it" style="max-width:5.5em">
    <option value="">auto</option>
    <option value="pl">pl</option>
    <option value="en">en</option>
    <option value="de">de</option>
    <option value="es">es</option>
    <option value="fr">fr</option>
    <option value="uk">uk</option>
  </select>
  <textarea id="input" rows="1" placeholder="Message… (Enter to send, Shift+Enter for newline, / for commands)"></textarea>
  <button id="send" class="ctl" title="Send (Enter)">Send</button>
  <div class="ctlgroup" role="group" aria-label="Turn controls">
    <button id="continue" class="ctl inert" title="Nudge the agent to keep going (sends 'continue')" aria-label="Continue"><span class="ci">▶</span><span class="cl">Continue</span></button>
    <button id="heal" class="ctl" title="Something is going wrong? Have the agent stop and diagnose itself: root cause, fix, durable rule. Runs in this session." aria-label="Heal"><span class="ci">⚕</span><span class="cl">Heal</span></button>
    <button id="stop" class="ctl" title="Soft stop: finish current iteration, then stop" aria-label="Stop"><span class="ci">■</span><span class="cl">Stop</span></button>
    <button id="kill" class="ctl" title="Hard stop: abort the turn immediately (may leave the last exchange incomplete)" aria-label="Kill"><span class="ci">✕</span><span class="cl">Kill</span></button>
  </div>
</div></div>
</div>
<div class="resizer hidden" id="resize-right" title="Drag to resize; drag past the edge to close"></div>
<aside id="right"><div class="aside-inner">
  <div class="ptitle">Details</div>
  <div class="foldzone" data-zone="right">
  <details id="modelsfold" class="dfold" open>
    <summary class="dhead">Models <span id="d-models" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="modelsbody">—</div>
  </details>
  <details id="statsfold" class="dfold" open>
    <summary class="dhead">Session stats <span id="d-stats" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="statsbody">—</pre>
  </details>
  <details id="mcfold" class="dfold" open>
    <summary class="dhead">LLM calls this session <span id="d-mc" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="mcbody">—</pre>
  </details>
  <details id="ctxfold" class="dfold" open>
    <summary class="dhead">Context buffer <span id="d-ctx" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="ctxbody">—</pre>
  </details>
  <details id="memfold" class="dfold">
    <summary class="dhead">Memory &amp; indexes <span id="memcount" class="chip"></span><span id="d-mem" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="membody">—</pre>
    <button class="sbtn" id="memopen" title="Browse the stored entries in the main panel">open in main panel</button>
    <button class="sbtn" id="memdeep" title="Walk the project tree and report files the code index has not seen yet">check index freshness</button>
  </details>
  <details id="bgfold" class="dfold" open>
    <summary class="dhead">Background jobs <span id="d-bg" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="bgbody">—</div>
  </details>
  <details id="gitfold" class="dfold">
    <summary class="dhead">Git history <span id="d-git" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="gitsubwrap" class="gitsubwrap" hidden>
      <label for="gitsub">repo</label>
      <select id="gitsub"></select>
    </div>
    <div id="gitbody" class="gittree">—</div>
  </details>
  </div>
</div></aside>
</div>
<script src="/static/md.js" defer></script>
<script src="/static/app.js" defer></script>
</body>
</html>
"""

_STATIC_DIR = Path(__file__).parent.parent / "static"
_STATIC_ASSETS = {
    "/static/app.css": ("text/css; charset=utf-8", (_STATIC_DIR / "app.css").read_bytes()),
    "/static/md.js": ("application/javascript; charset=utf-8", (_STATIC_DIR / "md.js").read_bytes()),
    "/static/app.js": ("application/javascript; charset=utf-8", (_STATIC_DIR / "app.js").read_bytes()),
}
