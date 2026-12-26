const log = document.getElementById('log');
const input = document.getElementById('input');

// Only auto-follow new output when the user is already near the bottom —
// otherwise appending streamed text keeps yanking them back down while
// they're reading scrollback. When it doesn't, surface a "jump to latest"
// button instead so new output isn't silently missed.
const jumpBtn = document.getElementById('jumpdown');
const bottomBtn = document.getElementById('tobottom');
function atEnd() { return log.scrollHeight - log.scrollTop - log.clientHeight < 80; }
// Follow state lives in the scroll listener, not in a check at append time: a
// whole answer bubble mounted at once grows the log by far more than the 80px
// slack, so measuring after the append read "user scrolled away" and left the
// final answer below the fold. Growth fires no scroll event, so this only
// changes when someone (or a clamp) actually moves the view.
let following = true;
function stickScroll() {
  followWork();
  if (following) {
    // Instant, not the log's smooth behaviour: mid-animation scroll events
    // would read as "scrolled away" and drop following.
    log.scrollTo({top: log.scrollHeight, behavior: 'instant'});
    jumpBtn.classList.add('hidden');
  } else {
    jumpBtn.classList.remove('hidden');
  }
  if (bottomBtn) bottomBtn.classList.toggle('at-end', following);
}
function toBottom() {
  following = true;
  log.scrollTop = log.scrollHeight;
  jumpBtn.classList.add('hidden');
}
jumpBtn.addEventListener('click', toBottom);
if (bottomBtn) bottomBtn.addEventListener('click', toBottom);
log.addEventListener('scroll', () => {
  const end = atEnd();
  following = end;
  if (end) jumpBtn.classList.add('hidden');
  if (bottomBtn) bottomBtn.classList.toggle('at-end', end);
});
// Floating controls sit just above the input row, whose height changes (the
// textarea grows, buttons wrap on a phone): publish it as --inputh.
if (window.ResizeObserver) {
  const inputRow = document.getElementById('inputrow');
  new ResizeObserver(() => {
    document.getElementById('center').style.setProperty('--inputh', inputRow.offsetHeight + 'px');
  }).observe(inputRow);
}
const statusEl = document.getElementById('status');
const dot = document.getElementById('dot');
let streamEl = null;      // assistant bubble being streamed into
let thinkEl = null;       // open reasoning fold being streamed into
let pendingTools = {};    // name -> [tool detail elements awaiting result]
let turn = null;          // active work fold: {details, body, tools, steps, t0, userToggled}
let lastTurn = null;      // the round before it, still open until this one starts
let lastAnswer = null;    // newest answer balloon, folds when the next round starts
let foldJournal = 'on_next_round';  // from /api/state; see _HttpUI._fold_journal
let busyFlag = false;
let visionOn = false;   // active model accepts image blocks (drives the attach notice)

// Markdown rendering (esc / renderMd) lives in md.js, loaded before this file.

// A long session appended rows for hours and never dropped one, so the DOM
// grew without bound and scrolling, find and re-render all paid for it. Only
// the browser forgets: the session on disk still holds everything, and a
// reload replays it (and trims again).
const LOG_MAX_ROWS = 600;
let logTrimmed = 0;

function trimLog() {
  let notice = document.getElementById('logtrim');
  // The notice is not scrollback, so it does not count towards the cap and is
  // never the row that gets dropped.
  let over = log.childElementCount - LOG_MAX_ROWS - (notice ? 1 : 0);
  if (over <= 0) return;
  while (over > 0) {
    const first = log.firstElementChild === notice
      ? notice.nextElementSibling : log.firstElementChild;
    if (!first) break;
    first.remove();
    logTrimmed++;
    over--;
  }
  if (!notice) {
    notice = document.createElement('div');
    notice.id = 'logtrim';
    log.insertBefore(notice, log.firstChild);
  }
  notice.textContent = '⋯ ' + logTrimmed + ' earlier lines dropped from this view — ' +
                       'reload to replay the session, /export for the full record';
}

function row(cls, html, text, ts) {
  const wrap = document.createElement('div');
  wrap.className = 'row';
  const d = document.createElement('div');
  d.className = cls;
  if (html !== null) d.innerHTML = html; else d.textContent = text;
  wrap.appendChild(d);
  if (cls === 'msg user') foldLastAnswer();   // a new round starts
  if (cls.indexOf('msg') === 0) {
    // When it happened: now when live, the server's Q/A-log time (*ts*) when
    // replayed. A replayed message without one gets none — stamping it with
    // the time of the reload would be a plausible lie.
    const t = ts || (replaying ? 0 : Date.now());
    if (t) {
      const sent = cls.indexOf('user') > 0;
      d.dataset.ts = t;
      d.title = (sent ? 'sent ' : 'answered ') + isoDate(t) + ' ' + fmtClock(t);
      // Beside the bubble, not in it: copy, reuse and rewind read .msg text.
      const w = document.createElement('div');
      w.className = 'when' + (sent ? ' sent' : '');
      w.textContent = fmtMsgTime(t);
      wrap.appendChild(w);
    }
    const b = document.createElement('button');
    b.className = 'copy'; b.type = 'button'; b.title = 'Copy message';
    b.textContent = '⧉';
    wrap.appendChild(b);
    // Your own message, back in the box to fix a typo or change one word and
    // run again. It loads the draft rather than sending: re-running a turn is
    // expensive enough that it should take a deliberate Enter.
    if (cls.indexOf('user') > 0) {
      const e = document.createElement('button');
      e.className = 'copy reuse'; e.type = 'button';
      e.title = 'Edit and send again';
      e.textContent = '✎';
      wrap.appendChild(e);
      // Edit the conversation itself: everything from this message on leaves
      // the model's context, so a hallucinated answer stops being an example
      // for the next one. Files those turns wrote stay written.
      const w = document.createElement('button');
      w.className = 'copy rewind'; w.type = 'button';
      w.title = 'Rewind here: drop this and everything after, then edit it';
      w.textContent = '⤾';
      wrap.appendChild(w);
    } else if (cls.indexOf('assistant') > 0) {
      const r = document.createElement('button');
      r.className = 'copy regen'; r.type = 'button';
      r.title = 'Discard this answer and ask again';
      r.textContent = '↻';
      wrap.appendChild(r);
    }
  }
  log.appendChild(wrap);
  trimLog();
  turnNavSync();
  stickScroll();
  return d;
}

function copyText(text, btn) {
  const done = () => {
    const orig = btn.textContent;
    btn.textContent = '✓';
    setTimeout(() => { btn.textContent = orig === '✓' ? '⧉' : orig; }, 900);
  };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(done);
  } else {
    // http:// over LAN is not a secure context — fall back to execCommand.
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); done(); } catch (e) {}
    ta.remove();
  }
}

log.addEventListener('click', (e) => {
  const cb = e.target.closest('.codecopy');
  if (cb) {
    const pre = cb.parentElement.querySelector('pre');
    if (pre) copyText(pre.innerText, cb);
    return;
  }
  const db = e.target.closest('.diffcopy');
  if (db) {
    const box = db.nextElementSibling;
    if (box) copyText(box.innerText, db);
    return;
  }
  const fb = e.target.closest('.fold');
  const folded = !fb && e.target.closest('.msg.assistant.folded');
  if (fb || folded) {
    const msg = (fb ? fb.parentElement : folded.parentElement).querySelector('.msg');
    msg.dataset.userToggled = '1';
    setAnswerFolded(msg, !msg.classList.contains('folded'));
    return;
  }
  const gb = e.target.closest('.regen');
  if (gb) {
    // Only the newest answer: re-running an older one would leave every turn
    // after it answering a question that no longer exists.
    const rows = log.querySelectorAll('.msg.assistant');
    if (rows[rows.length - 1] !== gb.parentElement.querySelector('.msg')) {
      row('sys', null, 'only the last answer can be regenerated');
      return;
    }
    regenerate(gb);
    return;
  }
  const wb = e.target.closest('.rewind');
  if (wb) {
    const msg = wb.parentElement.querySelector('.msg');
    rewindTo(wb, msg);
    return;
  }
  const rb = e.target.closest('.reuse');
  if (rb) {
    const msg = rb.parentElement.querySelector('.msg');
    reuseMessage(msg.innerText);
    return;
  }
  const b = e.target.closest('.copy');
  if (!b) return;
  const msg = b.parentElement.querySelector('.msg');
  copyText(msg.innerText, b);
});

// Ask the same question again on the same history. The server drops the last
// exchange first: left in place, the model reads its own answer and agrees
// with it instead of reconsidering.
async function regenerate(btn) {
  if (busyFlag) { row('sys', null, 'wait for the running turn to finish'); return; }
  btn.disabled = true;
  try {
    const r = await (await fetch('/api/regenerate', {method: 'POST'})).json();
    if (!r.ok) { row('sys error', null, 'regenerate: ' + (r.msg || 'failed')); return; }
    await resyncView();          // the dropped exchange leaves the log too
    row('sys', null, '↻ asking again');
    await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: r.text}),
    });
  } catch (e) {
    row('sys error', null, 'regenerate failed: ' + e);
  } finally {
    btn.disabled = false;
  }
}

// Drop this message and everything after it from the model's context, then put
// its text in the box to edit. Counted from the end so the server can match the
// row to its message without the page tracking history indices.
async function rewindTo(btn, msg) {
  if (busyFlag) { row('sys', null, 'wait for the running turn to finish'); return; }
  const rows = Array.from(log.querySelectorAll('.msg.user'));
  const fromEnd = rows.length - rows.indexOf(msg);
  if (fromEnd < 1) return;
  btn.disabled = true;
  try {
    const r = await (await fetch('/api/rewind', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({from_end: fromEnd, text: msg.innerText}),
    })).json();
    if (!r.ok) { row('sys error', null, 'rewind: ' + (r.msg || 'failed')); return; }
    await resyncView();
    input.value = r.text;
    input.dispatchEvent(new Event('input'));
    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
    row('sys', null, '⤾ rewound — ' + r.dropped + ' message(s) dropped from the context. '
        + 'Files those turns changed are unchanged (/undo).');
  } catch (e) {
    row('sys error', null, 'rewind failed: ' + e);
  } finally {
    btn.disabled = false;
  }
}

// Put an earlier message back in the box, keeping whatever was already
// typed — dropping someone's half-written draft to make room would be a
// worse trade than an extra line to delete.
function reuseMessage(text) {
  const cur = input.value.trim();
  input.value = cur && cur !== text ? cur + '\n' + text : text;
  input.dispatchEvent(new Event('input'));
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}

function assistantMd(text, ts) {
  const d = row('msg assistant', '<div class="md">' + renderMd(text) + '</div>', null, ts);
  const f = document.createElement('button');
  f.className = 'copy fold'; f.type = 'button';
  d.parentElement.appendChild(f);
  setAnswerFolded(d, false);
  lastAnswer = d;
  stickScroll();
  return d;
}

// Answer balloons fold like the work journal: the newest stays open, and the
// one before it folds when the next round starts — once. A balloon the user
// folded or unfolded by hand is never auto-folded again.

function setAnswerFolded(d, folded) {
  d.classList.toggle('folded', folded);
  const f = d.parentElement.querySelector('.fold');
  if (!f) return;
  f.textContent = folded ? '▾' : '▴';
  f.title = folded ? 'Unfold this answer' : 'Fold this answer';
}

function foldLastAnswer() {
  const d = lastAnswer;
  lastAnswer = null;
  if (!d || !d.isConnected || d.dataset.userToggled) return;
  // Nothing to gain folding an answer that is already about one line tall.
  if (d.scrollHeight < 110) return;
  setAnswerFolded(d, true);
}

// ── Activity + stall watchdog ────────────────────────────────────────────────
// `liveActivity` is what the last event said the agent is doing; the watchdog
// can override it with "stalled" when nothing arrives for a while. The pair is
// published as body[data-activity], which drives the header activity bar, the
// work-fold spinner and the caret (see app.css).
//   thinking  — turn running, model has not produced output yet
//   streaming — tokens arriving
//   tool      — a tool call is outstanding
//   waiting   — blocked on the user (permission / ask / loop guard): NOT a stall
//   stalled   — busy but silent past STALL_MS, or the server said so
// The thresholds below are the fallback used until the server says otherwise.
// Its stall heartbeats carry "Ns of Ms", where M is the budget derived from
// that model's own measured prefill history scaled to the prompt size
// (metrics/ttft_expect.py) — a 27B on a cold LAN box legitimately needs
// minutes on a big prompt, while a warm small model should answer in seconds,
// and one fixed number cannot be right for both.
const QUIET_MS = 12000;    // start showing "quiet Ns" in the status line
const STALL_MS = 45000;    // declare the backend stalled
let stallBudgetMs = 0;     // server-supplied budget for the current wait (0 = none)
const CARET_PAUSE_MS = 1500;  // stream gap after which the caret changes shape
let liveActivity = 'idle';
let lastEventAt = Date.now();
let lastTokenAt = 0;
let statusBase = 'idle';

function effectiveActivity() {
  if (!busyFlag) return 'idle';
  if (liveActivity === 'waiting') return 'waiting';   // us waiting on the user
  const limit = stallBudgetMs || STALL_MS;
  return (Date.now() - lastEventAt >= limit) ? 'stalled' : liveActivity;
}

function renderActivity() {
  const act = effectiveActivity();
  if (document.body.dataset.activity !== act) document.body.dataset.activity = act;
  if (streamEl) {
    streamEl.classList.toggle('paused',
      lastTokenAt > 0 && Date.now() - lastTokenAt > CARET_PAUSE_MS);
  }
  // While the SSE stream is down the status line belongs to the reconnect
  // logic — don't overwrite its message with a stale activity label.
  if (dot.className === 'down') return;
  let text = statusBase;
  if (busyFlag && liveActivity !== 'waiting') {
    const quiet = Math.round((Date.now() - lastEventAt) / 1000);
    const budget = stallBudgetMs ? Math.round(stallBudgetMs / 1000) : 0;
    // Stalled replaces the label rather than appending to it: the phase text
    // it would append to is long, and the status field ellipsises.
    if (act === 'stalled') {
      text = 'stalled — no output for ' + quiet + 's' +
             (budget ? ' (budget ' + budget + 's)' : '') + ' — Stop or wait';
    } else if (quiet * 1000 >= QUIET_MS) {
      text += '  · quiet ' + quiet + 's' + (budget ? ' / ' + budget + 's' : '');
    }
  }
  if (statusEl.textContent !== text) statusEl.textContent = text;
  statusEl.title = busyFlag
    ? act + ' — last event ' + Math.round((Date.now() - lastEventAt) / 1000) + 's ago'
    : '';
}

function setActivity(kind) {
  liveActivity = kind;
  renderActivity();
}

// One timer for every time-based part of the indicator: the "quiet Ns"
// counter, the stall escalation and the caret shape. Cheap enough to run
// always — it does nothing while idle.
setInterval(renderActivity, 1000);

function setBusy(busy, label) {
  statusBase = label || (busy ? 'working…' : 'idle');
  statusEl.textContent = statusBase;
  dot.className = busy ? 'busy' : '';
  // Stop/Kill stay enabled even when this UI thinks it's idle: background
  // QA rounds / delegated turns run without a busy event here, and hard
  // stop cancels background tasks server-side. Idle clicks are no-ops.
  document.getElementById('stop').classList.toggle('inert', !busy);
  document.getElementById('kill').classList.toggle('inert', !busy);
  // Continue is the inverse: only useful when the turn ended (possibly
  // prematurely — model stalled mid-task) and there is history to resume.
  document.getElementById('continue').classList.toggle(
    'inert', busy || !log.childElementCount);
  renderActivity();
}

// ── Live markdown ──────────────────────────────────────────────────────────
// A streamed answer used to arrive as raw text and reflow into markdown only
// when the turn ended, which made a long code answer unreadable for exactly
// as long as it took to produce. The raw text is kept aside (it is what the
// fold keeps, and what renderMd needs) and re-rendered on a timer.
let streamRaw = '';
let streamTimer = null;
const STREAM_RENDER_MS = 120;
const STREAM_MD_LIMIT = 400000;   // past this, re-rendering costs more than it gives

// A fence still being typed would swallow the rest of the document; close it
// for the render only, never in the buffer.
function balancedMd(text) {
  const fences = (text.match(/```/g) || []).length;
  return fences % 2 ? text + '\n```' : text;
}

function renderStream() {
  if (!streamEl) return;
  if (streamRaw.length > STREAM_MD_LIMIT) {
    streamEl.textContent = streamRaw;
    return;
  }
  streamEl.innerHTML = '<div class="md">' + renderMd(balancedMd(streamRaw)) + '</div>';
}

function scheduleStreamRender() {
  if (streamTimer) return;
  streamTimer = setTimeout(() => {
    streamTimer = null;
    renderStream();
    stickScroll();
  }, STREAM_RENDER_MS);
}

function stopStreamRender() {
  if (streamTimer) { clearTimeout(streamTimer); streamTimer = null; }
}

function endStream() {
  stopStreamRender();
  if (streamEl) {
    // Re-render the finished stream as markdown (intermediate agent text —
    // stays inside the work fold as a drill-down detail).
    const text = streamRaw || streamEl.textContent;
    streamEl.classList.remove('streaming');
    streamEl.style.whiteSpace = '';
    streamEl.innerHTML = '<div class="md">' + renderMd(text) + '</div>';
    streamEl = null;
  }
  streamRaw = '';
  thinkEl = null;
}

function dropStream() {
  stopStreamRender();
  streamRaw = '';
  // Discard the streaming bubble: its raw content is superseded by the
  // cleaned final `response` event (fixes the doubled output).
  if (streamEl) { streamEl.remove(); streamEl = null; }
  thinkEl = null;
}

function mount(el) {
  const wrap = document.createElement('div');
  wrap.className = 'row';
  wrap.appendChild(el);
  log.appendChild(wrap);
  trimLog();
  stickScroll();
  return el;
}


// While a turn runs, meta-steps mount inside the turn's work fold so the
// whole "agent working" phase collapses to one line when the answer lands.
const WORK_VIEWS_HTML = '<span class="wviews">' +
  '<button type="button" data-v="scroll" title="Scrollable pane that follows the agent">⇕</button>' +
  '<button type="button" data-v="full" title="Show full height">⤢</button>' +
  '<button type="button" data-v="fold" title="Fold">▸</button></span>';

function beginTurn() {
  if (turn) return turn;
  foldLastAnswer();   // rounds without a user message (scheduled, injected)
  // The previous round is no longer the current one: fold its journal away,
  // unless the user opened it by hand — a manual toggle always wins.
  if (lastTurn && foldJournal === 'on_next_round' && !lastTurn.userToggled) {
    lastTurn.details.open = false;
  }
  const d = document.createElement('details');
  d.className = 'work';
  d.open = true;
  d.innerHTML = '<summary><span class="wspin"></span>' +
    '<span class="wlabel working">working</span>' +
    '<span class="wmeta"></span><span class="wwatch"></span>' +
    WORK_VIEWS_HTML + '</summary>' +
    '<div class="wbody"></div>';
  mount(d);
  turn = {details: d, body: d.querySelector('.wbody'), follow: true,
          tools: 0, steps: 0, changeset: null, t0: Date.now(), userToggled: false};
  // Bound to the turn record, not to whichever turn happens to be active: the
  // old handler compared against the live `turn`, so a click on an already
  // finished round never registered and its fold state was not respected.
  const rec = turn;
  d.querySelector('summary').addEventListener('click', () => {
    rec.userToggled = true;
  });
  d.querySelector('summary').title = 'started ' + fmtClock(turn.t0);
  d.querySelector('.wviews').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-v]');
    if (!b) return;
    e.preventDefault();      // not a summary click: don't toggle the fold
    e.stopPropagation();
    rec.userToggled = true;
    setWorkView(rec, b.dataset.v, true);
  });
  // Scrolled up inside the pane to read: stop following until back at its end.
  rec.body.addEventListener('scroll', () => {
    const b = rec.body;
    rec.follow = b.scrollHeight - b.scrollTop - b.clientHeight < 40;
  });
  d.addEventListener('toggle', () => syncWorkView(rec));
  setWorkView(rec, workViewDefault, false);
  return turn;
}

// Work fold view: scroll (bounded pane, follows the agent) | full | fold.
// The last scroll/full picked becomes the default for new rounds; fold is a
// per-round choice and the auto-fold (foldJournal) stays in charge of it.
let workViewDefault = 'scroll';
try {
  const v = localStorage.getItem('oc-workview');
  if (v === 'scroll' || v === 'full') workViewDefault = v;
} catch (e) {}

function setWorkView(rec, view, chosen) {
  if (view === 'fold') {
    rec.details.open = false;
  } else {
    rec.details.dataset.view = view;
    rec.details.open = true;
    if (chosen) {
      workViewDefault = view;
      try { localStorage.setItem('oc-workview', view); } catch (e) {}
    }
    if (view === 'scroll') { rec.follow = true; rec.body.scrollTop = rec.body.scrollHeight; }
  }
  syncWorkView(rec);
}

function syncWorkView(rec) {
  const cur = rec.details.open ? (rec.details.dataset.view || 'scroll') : 'fold';
  rec.details.querySelectorAll('.wviews button').forEach(b =>
    b.classList.toggle('on', b.dataset.v === cur));
}

// Keep the live round's pane pinned to its newest line (called from stickScroll).
function followWork() {
  const t = turn;
  if (!t || !t.follow || !t.details.open || t.details.dataset.view !== 'scroll') return;
  t.body.scrollTop = t.body.scrollHeight;
}

function metaMount(el) {
  if (busyFlag) {
    beginTurn().body.appendChild(el);
    stickScroll();
    return el;
  }
  return mount(el);
}

function endTurn() {
  if (!turn) return;
  const t = turn;
  turn = null;
  if (!t.body.childElementCount) {         // nothing worth drilling into
    const wrap = t.details.closest('.row');
    (wrap || t.details).remove();
    return;
  }
  const secs = ((Date.now() - t.t0) / 1000).toFixed(1);
  const label = t.details.querySelector('.wlabel');
  label.textContent = 'worked';
  label.classList.remove('working');
  const bits = [];
  if (t.steps) bits.push(t.steps + (t.steps === 1 ? ' step' : ' steps'));
  if (t.tools) bits.push(t.tools + (t.tools === 1 ? ' tool' : ' tools'));
  // A replayed turn happened whenever it happened; the wall clock of the
  // replay would be a lie, so it gets counts only.
  if (!t.replay) bits.push(secs + 's');
  t.details.querySelector('.wmeta').textContent = bits.join(' · ');
  t.details.querySelector('summary').title = t.replay
    ? 'replayed from the session transcript'
    : 'started ' + fmtClock(t.t0) + '  ·  ended ' + fmtClock(Date.now()) +
      '  ·  ' + secs + 's';
  t.details.classList.add('done');
  // The round that just ended is still the current one — its journal is the
  // freshest thing on screen, so by default it stays open until the next round
  // starts (see beginTurn). "immediately" folds it here instead.
  if (!t.userToggled && foldJournal === 'immediately') t.details.open = false;
  lastTurn = t;
  if (t.changeset) mount(renderChangeset(t.changeset));
}

// Every step inside the work fold (phase lines, tool folds, reasoning, signals)
// carries a hover tooltip saying when it happened: wall clock plus the offset
// into the turn, so a long "backend quiet" line can be placed in time without
// reading the log. The timestamp is stashed on the element so later updates
// (a tool result) can extend the same tooltip with a duration.
// ISO-8601, local time, never the browser locale: a US locale would print
// m/d/y and AM/PM.
const pad2 = n => String(n).padStart(2, '0');
function isoDate(t) {
  const d = new Date(t);
  return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate());
}
function isoHm(t) {
  const d = new Date(t);
  return pad2(d.getHours()) + ':' + pad2(d.getMinutes());
}
function fmtClock(t) {
  return isoHm(t) + ':' + pad2(new Date(t).getSeconds());
}

// Message time label: clock only for today, date + clock for anything older —
// a resumed session spans days.
function fmtMsgTime(t, now) {
  return isoDate(t) === isoDate(now || Date.now()) ? isoHm(t) : isoDate(t) + ' ' + isoHm(t);
}

function stamp(el, t) {
  t = t || Date.now();
  el.dataset.ts = t;
  const target = el.tagName === 'DETAILS' ? (el.querySelector('summary') || el) : el;
  let title = fmtClock(t);
  if (turn) title += '  ·  +' + ((t - turn.t0) / 1000).toFixed(1) + 's into turn';
  target.title = title;
  return el;
}

// What the turn changed, as sent by the server (core.changeset.Changeset,
// core/changeset.py:to_json) on the `changeset` event — the single
// authoritative parse of which files a round touched, replacing a client-side
// re-derivation from tool-call arguments that used to drift out of sync with
// the server's own list of file-mutating tool names.
function csHeadline(cs) {
  const files = cs.files || [];
  const n = files.length;
  let head = n.toLocaleString() + (n === 1 ? ' file changed' : ' files changed');
  const added = files.reduce((s, f) => s + (f.added || 0), 0);
  const removed = files.reduce((s, f) => s + (f.removed || 0), 0);
  if (added || removed) head += ', +' + added.toLocaleString() + ' -' + removed.toLocaleString();
  if (cs.truncated) head += ' (diffs truncated)';
  return head;
}

// A file changed by somebody other than this agent while the round ran —
// rebuilt client-side from foreign_actors so the warning survives even for
// history read back before this field existed server-side is not asked to.
function csForeignNote(f) {
  if (!f.foreign_edit) return '';
  if (f.foreign_actors && f.foreign_actors.length) {
    return 'also edited by ' + f.foreign_actors.map(esc).join(', ');
  }
  return 'changed outside any agent (user or external tool); diff shown is ' +
         'this agent&#39;s edit only';
}

// Fills a file row's diff box: inline when the round already carried the
// text, otherwise a lazy fetch of the stored per-round diff (never the
// working tree — /api/diff answers a different question, see toggleDiff).
function csLoadDiff(f, turnId, box) {
  if (f.diff != null) {
    box.innerHTML = f.diff.trim() ? renderDiff(f.diff) : '<i>no diff</i>';
    return;
  }
  if (f.binary) { box.innerHTML = '<i>binary file</i>'; return; }
  if (!f.diff_ref) { box.innerHTML = '<i>no diff</i>'; return; }
  box.textContent = 'loading diff…';
  fetch('/api/changeset?turn=' + encodeURIComponent(turnId) +
        '&file=' + encodeURIComponent(f.path))
    .then(r => r.json())
    .then(d => { box.innerHTML = d.error ? esc(d.error)
      : (d.diff && d.diff.trim() ? renderDiff(d.diff) : '<i>no diff</i>'); })
    .catch(e => { box.textContent = 'diff failed: ' + e; });
}

// One file row: name + churn in the summary, a foreign-edit warning when
// present, and the diff behind the fold. `eager` expands it immediately —
// used for the `inline` tier, where the whole point is to show the diff.
function csFileRow(f, turnId, eager) {
  const d = document.createElement('details');
  d.className = 'cs-file' + (f.foreign_edit ? ' cs-foreign' : '');
  const stat = f.binary ? 'binary' : ('+' + (f.added || 0) + ' -' + (f.removed || 0));
  const note = csForeignNote(f);
  d.innerHTML = '<summary>' + esc(f.path) +
    ' <span class="cs-stat">' + esc(stat) + '</span></summary>' +
    (note ? '<div class="cs-warn">⚠ ' + note + '</div>' : '') +
    '<div class="diff-box cs-diff-box"></div>';
  const box = d.querySelector('.cs-diff-box');
  let loaded = false;
  d.addEventListener('toggle', () => {
    if (d.open && !loaded) { loaded = true; csLoadDiff(f, turnId, box); }
  });
  if (eager) { d.open = true; loaded = true; csLoadDiff(f, turnId, box); }
  return d;
}

// Pinned under the work fold: three tiers of disclosure, chosen server-side
// by core.changeset.pick_tier from the size of the round's change.
//   inline — few files, small diffs: shown expanded
//   list   — one row per file, each unfolding to its diff
//   count  — one summary line, unfolding to the file list, then to a diff
// The session total, pinned under the round's block (server-side
// core.changeset.SessionRollup, so it counts rounds from before this page was
// opened too). Absent when the rollup is switched off or nothing changed yet.
function csRollup(cs) {
  if (!cs.rollup || !cs.rollup.line) return null;
  const el = document.createElement('div');
  el.className = 'cs-rollup';
  el.textContent = cs.rollup.line;
  el.title = 'every file this session has touched, churn summed';
  return el;
}

function renderChangeset(cs) {
  const files = cs.files || [];
  const headline = csHeadline(cs);
  const rollup = csRollup(cs);
  const wrap = document.createElement('div');
  wrap.className = 'files-changed';
  if (cs.tier === 'count') {
    const outer = document.createElement('details');
    outer.className = 'cs-summary';
    const summary = document.createElement('summary');
    summary.textContent = headline;
    outer.appendChild(summary);
    for (const f of files) outer.appendChild(csFileRow(f, cs.turn_id, false));
    wrap.appendChild(outer);
    if (rollup) wrap.appendChild(rollup);
    return wrap;
  }
  const label = document.createElement('span');
  label.className = 'fc-label';
  label.textContent = headline;
  wrap.appendChild(label);
  for (const f of files) wrap.appendChild(csFileRow(f, cs.turn_id, cs.tier === 'inline'));
  if (rollup) wrap.appendChild(rollup);
  return wrap;
}

// Folded tool row: the server's segments (ui/tool_summary.py) laid out as
// flex items sharing the row by weight w (w:1 + w:1 = half each). A segment
// is capped at its own text width (max-content), so a short one shows whole
// and its unused share goes to the others; min (ch) = floor before ellipsis.
// Old servers send only the args string.
function toolArgsHTML(args, summary) {
  const segs = summary && summary.segs;
  if (!segs) return '<span class="toolargs">' + esc(args || '') + '</span>';
  return '<span class="toolargs segs">' + segs.map(s => {
    const style = 'flex-grow:' + (s.w || 1) + ';min-width:' + (s.min || 0) + 'ch';
    const cls = 'seg' + (s.st ? ' seg-' + s.st : '') + (s.fmt === 'path' ? ' seg-path' : '');
    const label = s.k ? '<span class="seg-k">' + esc(s.k) + '=</span>' : '';
    // seg-path: rtl ellipsis cuts the left end; the inner bdi keeps the text order.
    const text = s.fmt === 'path' ? '<bdi>' + esc(s.t) + '</bdi>' : esc(s.t);
    return '<span class="' + cls + '" style="' + style + '" title="' + esc(s.t) +
           '">' + label + text + '</span>';
  }).join('') + '</span>';
}

function toolSummaryHTML(name, args, summary) {
  const hide = summary && summary.hide_name ? ' data-hide-below="' + (summary.hide_name | 0) + '"' : '';
  return '<summary><span class="toolname"' + hide + '>⚙ <span class="toolname-t">' + esc(name) +
    '</span></span>' + toolArgsHTML(args, summary) +
    '<span class="mark pend">●</span></summary>';
}

// Tool name drops (icon stays) once the row is narrower than hide_below ch.
// One observer for all folds; a fold inside a closed parent measures 0 and is
// re-measured when it becomes visible.
let _chPx = 0;
const toolRowObserver = typeof ResizeObserver === 'undefined' ? null :
  new ResizeObserver(entries => {
    for (const e of entries) {
      const tn = e.target.querySelector('.toolname[data-hide-below]');
      if (!tn) continue;
      const w = e.contentRect.width;
      if (!w) continue;
      if (!_chPx) {
        const probe = document.createElement('span');
        probe.style.cssText = 'position:absolute;visibility:hidden;width:10ch';
        e.target.appendChild(probe);
        _chPx = probe.getBoundingClientRect().width / 10 || 7;
        probe.remove();
      }
      tn.classList.toggle('narrow', w / _chPx < Number(tn.dataset.hideBelow));
    }
  });

function toolFold(name, args, argsFull, summary) {
  const d = document.createElement('details');
  d.className = 'tool';
  const full = argsFull || args || '';
  d.innerHTML = toolSummaryHTML(name, args, summary) +
    (full ? '<div class="body">' + esc(full) + '</div>' : '');
  if (toolRowObserver && summary && summary.hide_name) {
    toolRowObserver.observe(d.querySelector('summary'));
  }
  return d;
}

function toolCall(name, args, argsFull, summary) {
  const d = toolFold(name, args, argsFull, summary);
  stamp(metaMount(d));   // stamp after mount: the fold (turn.t0) may start here
  if (turn) turn.tools++;
  (pendingTools[name] = pendingTools[name] || []).push(d);
}

// Folds whose ✓/✗ has landed but whose output has not: the result event and
// the record carrying the text are published separately, in that order.
let resolvedTools = {};

function toolResult(name, ok) {
  const list = pendingTools[name];
  const d = list && list.shift();
  if (d) {
    const q = (resolvedTools[name] = resolvedTools[name] || []);
    q.push(d);
    // A backend that never sends the text (older agent, relay bridge) must not
    // grow this without bound.
    if (q.length > 20) q.shift();
    const mark = d.querySelector('.mark');
    mark.textContent = ok ? '✓' : '✗';
    mark.className = 'mark ' + (ok ? 'ok' : 'fail');
    // Same tooltip, now with how long the call took — that is usually the
    // question being asked when hovering a slow-looking tool.
    const started = Number(d.dataset.ts) || 0;
    const summary = d.querySelector('summary');
    if (started && summary) {
      summary.title += '  ·  took ' + ((Date.now() - started) / 1000).toFixed(1) + 's';
    }
  } else {
    metaRow('phase', (ok ? '✓ ' : '✗ ') + name);
  }
}

function metaRow(cls, text) {
  const d = document.createElement('div');
  d.className = cls;
  d.textContent = text;
  return stamp(metaMount(d));
}

// Loop-guard prompt: the turn is paused server-side awaiting a decision.
// Mounted outside the work fold so it cannot be missed; a countdown shows
// the auto-stop deadline. Choice posts to /api/loopguard.
let lgEl = null;
let lgTimer = null;
// Both countdown prompts answer to the keyboard: they expire into a DENY or a
// stopped turn, and hunting for a small button with the mouse is the slowest
// way to answer the most time-critical question this UI asks.
function armPromptKeys(box) {
  const btns = Array.from(box.querySelectorAll('button'));
  btns.forEach((b, i) => {
    if (i < 9) {
      b.insertAdjacentHTML('afterbegin', '<span class="key">' + (i + 1) + '</span>');
      b.title = (b.title ? b.title + ' — ' : '') + 'press ' + (i + 1);
    }
  });
  // Focus the first choice so Enter and Tab work without a click, but only
  // when the message box is not where someone is already typing.
  if (btns.length && document.activeElement !== input) btns[0].focus();
}

// Digit shortcuts, guarded so they never eat a keystroke meant for the text.
document.addEventListener('keydown', (e) => {
  const box = permEl() || lgEl;
  if (!box || e.ctrlKey || e.metaKey || e.altKey) return;
  const el = document.activeElement;
  if (el && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')) return;
  const n = parseInt(e.key, 10);
  if (!n || n < 1 || n > 9) return;
  const btn = box.querySelectorAll('button')[n - 1];
  if (!btn) return;
  e.preventDefault();
  btn.click();
});

function loopGuardPrompt(ev) {
  resolveLoopGuard(null);   // stale prompt (reconnect edge) — clear it
  const d = document.createElement('div');
  d.className = 'loopguard';
  d.innerHTML = '⚠ loop guard: agent repeats tool calls (' + esc(ev.summary || '?') +
    ') — deadloop?' +
    '<div class="lg-acts">' +
    '<button class="sbtn" data-lg="continue" title="Let it keep going">▶ continue</button>' +
    '<button class="sbtn" data-lg="stop" title="Finish this iteration, then stop the turn">■ soft stop</button>' +
    '<button class="sbtn" data-lg="kill" title="Abort the turn immediately">✖ hard kill</button>' +
    '<span class="lg-note"></span></div>';
  d.querySelectorAll('[data-lg]').forEach(b => b.addEventListener('click', () => {
    fetch('/api/loopguard', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({choice: b.dataset.lg}),
    }).catch(e => row('sys error', null, 'loop-guard answer failed: ' + e));
  }));
  mount(d);
  lgEl = d;
  armPromptKeys(d);
  let left = ev.timeout || 120;
  const note = d.querySelector('.lg-note');
  const tick = () => {
    note.textContent = 'auto-stops in ' + left + 's';
    if (left-- <= 0) resolveLoopGuard('stop');
  };
  tick();
  lgTimer = setInterval(tick, 1000);
}
function resolveLoopGuard(choice) {
  if (lgTimer) { clearInterval(lgTimer); lgTimer = null; }
  if (!lgEl) return;
  settlePrompt(lgEl, '⚠ loop guard → ' +
    (choice === 'continue' ? 'continuing' :
     choice === 'kill' ? 'hard kill' : 'stopped'));
  lgEl = null;
}

// An answered prompt has done its job: drop the box and leave a one-line
// record in the turn's work fold. A 100-iteration round with a prompt per
// iteration otherwise stacks 100 boxes under the conversation.
function settlePrompt(box, summary) {
  (box.closest('.row') || box).remove();
  metaRow('phase', summary);
}

// Permission prompt ([permissions] ask verdict): the tool call is held
// server-side until answered. Same shape as the loop-guard prompt — mounted
// outside the work fold, with a countdown, because no answer means DENY.
// Parallel tool calls ask at the same time, so there can be several, by id.
const permPrompts = new Map();
// The oldest waiting prompt: the one the number keys answer.
function permEl() {
  const first = permPrompts.values().next().value;
  return first ? first.el : null;
}
// Another browser asks to connect (ui_server/client_auth.py). Same code is on
// its waiting page — approve only if it matches the device you are holding.
const connectEls = {};
function connectPrompt(ev) {
  if (connectEls[ev.id]) return;
  const d = document.createElement('div');
  d.className = 'loopguard';
  d.innerHTML = '🔌 Connection attempt from <b>' + esc(ev.ip) + '</b> — code <b>' + esc(ev.code) +
    '</b>' + (ev.host ? ' via Host <b>' + esc(ev.host) + '</b>' : '') + '<div class="dim">' + esc(ev.agent || 'unknown browser') + '</div><div class="lg-acts">' +
    '<button class="sbtn" data-c="session">allow this session</button>' +
    '<button class="sbtn" data-c="remember">allow &amp; remember</button>' +
    '<button class="sbtn" data-c="deny">deny</button></div>';
  d.querySelectorAll('[data-c]').forEach(b => b.addEventListener('click', async () => {
    const c = b.dataset.c;
    try {
      const r = await (await fetch('/api/connect/decide', {method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id: ev.id, allow: c !== 'deny', remember: c === 'remember'})})).json();
      if (r.error) metaRow('sys', r.error);
    } catch (e) { row('sys error', null, 'connect decision failed: ' + e); }
  }));
  connectEls[ev.id] = mount(d);
  setTimeout(() => { const el = connectEls[ev.id]; if (el) { (el.closest('.row') || el).remove(); delete connectEls[ev.id]; } },
             125000);
}

function permissionPrompt(ev) {
  if (permPrompts.has(ev.id)) return;   // already shown (state + live event)
  const opts = ev.options || [];
  const d = document.createElement('div');
  d.className = 'loopguard';
  d.innerHTML = '🔒 ' + esc(ev.question || 'permission required') +
    '<div class="lg-acts">' +
    opts.map((o, i) => '<button class="sbtn" data-perm="' + i + '">' + esc(o) + '</button>').join('') +
    '<span class="lg-note"></span></div>';
  d.querySelectorAll('[data-perm]').forEach(b => b.addEventListener('click', () => {
    fetch('/api/permission', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id: ev.id, choice: opts[Number(b.dataset.perm)]}),
    }).then(r => {
      if (!r.ok) row('sys error', null, 'permission answer not accepted: this prompt is no longer waiting');
    }).catch(e => row('sys error', null, 'permission answer failed: ' + e));
  }));
  mount(d);
  const p = {el: d, timer: null};
  permPrompts.set(ev.id, p);
  d.dataset.q = (ev.question || 'permission required').split('\n')[0];
  armPromptKeys(d);
  const note = d.querySelector('.lg-note');
  if (ev.timeout == null) { note.textContent = 'no timeout'; return; }
  let left = Math.round(ev.timeout);
  const tick = () => {
    note.textContent = 'denies in ' + left + 's';
    if (left-- <= 0) resolvePermission(ev.id, '');
  };
  p.timer = setInterval(tick, 1000);
  tick();
}
function resolvePermission(id, choice) {
  const p = permPrompts.get(id);
  if (!p) return;
  clearInterval(p.timer);
  permPrompts.delete(id);
  settlePrompt(p.el, '🔒 ' + p.el.dataset.q.replace(/^Permission:\s*/, '') + ' → ' +
    (choice ? choice : 'denied (no answer)'));
}
function dropPermissions() {
  permPrompts.forEach(p => clearInterval(p.timer));
  permPrompts.clear();
}

// What the tool actually returned. Folded away with everything else, but
// there: "⚙ read_file ✓" alone never answered the question being asked.
// Action-classifier verdict as a tooltip on the fold's ✓/✗ mark — nothing on
// screen until hovered. Calls the classifier did not see carry no verdict.
function classifyTitle(c) {
  if (!c) return '';
  if (!c.label) return 'classifier: not classified — ' + (c.error || c.action);
  const pct = x => (Number(x) || 0).toFixed(2);
  const dist = Object.keys(c.dist || {})
    .sort((a, b) => c.dist[b] - c.dist[a])
    .map(k => k + ' ' + pct(c.dist[k])).join('  ·  ');
  return 'classifier: ' + c.label + '  p=' + pct(c.p) + '  conf=' + pct(c.confidence) +
    '  →  ' + c.action + '\n' + dist + '\n' +
    (c.backend || '') + (c.model ? ':' + c.model : '') + (c.ms ? '  ·  ' + c.ms + ' ms' : '');
}

function toolOutput(name, ok, text, ms, cls, toModel) {
  const q = resolvedTools[name];
  const d = q && q.shift();
  if (d && cls) {
    const mark = d.querySelector('.mark');
    if (mark) mark.title = classifyTitle(cls);
  }
  if (!d) return;
  if (text) {
    const body = document.createElement('div');
    body.className = 'toolout' + (ok ? '' : ' fail');
    body.textContent = text;
    d.appendChild(body);
  }
  // A failed call is answered: the harness hands the model the error plus what
  // to do next. Without this the fold showed the refusal and nothing else, and
  // a model retrying the same mistake looked unexplained.
  if (toModel) {
    const note = document.createElement('div');
    note.className = 'toolreply';
    note.textContent = '→ sent to the model: ' + toModel;
    d.appendChild(note);
  }
}

// Replay counterparts of toolCall/toolResult: same fold, but the outcome is
// already known, so nothing is left pending.
function replayToolCall(name, args, argsFull, summary) {
  const d = toolFold(name, args, argsFull, summary);
  // Not metaMount: that routes by busyFlag, which is false while replaying, so
  // the fold would land beside the work fold instead of inside it.
  if (turn) { turn.body.appendChild(d); turn.tools++; } else { mount(d); }
  return d;
}

function replayToolResult(d, ok, text) {
  const mark = d.querySelector('.mark');
  mark.textContent = ok ? '✓' : '✗';
  mark.className = 'mark ' + (ok ? 'ok' : 'fail');
  if (text) {
    const body = document.createElement('div');
    body.className = 'toolout' + (ok ? '' : ' fail');
    body.textContent = text;
    d.appendChild(body);
  }
}

// A note the turn wrote into its own history — a failing verify command, a
// goal check, a loop-guard switch. It goes into history as a user message, but
// the user did not write it, and its body is often a whole test log: shown as
// a labelled fold, closed, headline first.
function injectedNote(kind, text) {
  const body = String(text || '');
  const d = document.createElement('details');
  d.className = 'think inject';
  d.innerHTML = '<summary></summary><div class="body"></div>';
  d.querySelector('summary').textContent =
    '⚙ ' + (kind || 'agent') + ' — ' + injectedHeadline(body);
  d.querySelector('.body').textContent = body;
  stamp(metaMount(d));
  return d;
}

// First non-empty line, minus the bracketed kind prefix it usually opens with.
function injectedHeadline(text) {
  let line = (text.split('\n').find(l => l.trim()) || '').trim();
  line = line.replace(/^\[[^\]]*\]\s*/, '');
  return line.length > 110 ? line.slice(0, 110) + '…' : (line || 'note');
}

// The compaction boundary: a closed fold saying the earlier rounds are now a
// summary, with the summary itself inside for anyone who wants it.
function replayCompaction(text) {
  const d = document.createElement('details');
  d.className = 'think';
  d.innerHTML = '<summary>⇘ earlier rounds compacted into a summary</summary>' +
                '<div class="body"></div>';
  d.querySelector('.body').textContent = text;
  mount(d);
  return d;
}

// Replay counterpart of reasoning(): the whole trace is known already, so it
// mounts as one closed fold inside the work fold rather than streaming in.
function replayReasoning(text) {
  const d = document.createElement('details');
  d.className = 'think';
  d.innerHTML = '<summary>thinking…</summary><div class="body"></div>';
  d.querySelector('.body').textContent = text;
  if (turn) turn.body.appendChild(d); else mount(d);
  return d;
}

// Token confidence (core/token_stats.py; [token_stats] enabled). One fold per
// model call, raw tokens as the server sent them — no attempt to align with
// the rendered markdown. Single-hue shading (not green→red: colour-blind
// safe), darker = worse on the chosen metric; wavy underline = sampled from
// outside the top-k list. Rows: [text, logprob, entropy, margin, rank, kind].
const TOK_METRICS = {
  p: {label: 'improbability (1 − p)', bad: (r) => r[1] == null ? null : 1 - Math.exp(r[1])},
  H: {label: 'entropy / hesitation', bad: (r) => r[2] == null ? null : Math.min(1, r[2] / 2.3)},
  m: {label: 'thin margin (1 − top1+top2 gap)', bad: (r) => r[3] == null ? null : 1 - r[3]},
};
let tokMetric = 'p';
try { tokMetric = localStorage.getItem('oc-tok-metric') || 'p'; } catch (e) {}
if (!TOK_METRICS[tokMetric]) tokMetric = 'p';

// Header toggle: capture on/off for new model calls (server config, session
// only). Folds already recorded stay; nothing is captured retroactively.
let tokStats = {enabled: false, available: false};
function renderTokStatsBtn() {
  const b = document.getElementById('tokstatstoggle');
  if (!b) return;
  b.style.display = tokStats.available ? '' : 'none';
  b.classList.toggle('on', !!tokStats.enabled);
  b.classList.toggle('off', !tokStats.enabled);
  b.classList.toggle('inactive', !!(tokStats.enabled && tokStats.inactive_reason));
  b.setAttribute('aria-pressed', tokStats.enabled ? 'true' : 'false');
  b.title = 'Token confidence overlay: ' + (tokStats.enabled ? 'ON' : 'off') +
    (tokStats.inactive_reason ? ' — but inactive: ' + tokStats.inactive_reason : '') +
    ' — click to toggle. When on, each model call gets a ◔ fold with perplexity, ' +
    'lowest p, entropy and the raw tokens shaded by confidence.';
}
async function toggleTokStats() {
  try {
    const r = await (await fetch('/api/tokstats', {method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({enabled: !tokStats.enabled})})).json();
    if (r.error) { row('sys error', null, r.error); return; }
    tokStats = r; renderTokStatsBtn();
    metaRow('sys', 'token confidence overlay ' + (r.enabled ? 'on' : 'off') +
      (r.inactive_reason ? ' (inactive: ' + r.inactive_reason + ')' : ''));
  } catch (e) { row('sys error', null, 'toggle failed: ' + e); }
}
document.getElementById('tokstatstoggle').addEventListener('click', toggleTokStats);

// token_watch scenarios (core/token_watch.py) found in a model call.
const WATCH_SEV = {info: 0, warn: 1, alert: 2};
function watchSeverity(events) {
  let best = 'info';
  for (const e of events || []) if ((WATCH_SEV[e.severity] || 0) > WATCH_SEV[best]) best = e.severity;
  return best;
}
function watchKinds(events) {
  return [...new Set((events || []).map((e) => e.kind))].join(', ');
}
// Flag the turn's work fold: it collapses when the answer lands, and an
// alert inside a closed fold would otherwise go unseen.
function noteWatch(events, t) {
  if (!events || !events.length) return;
  t = t || turn;
  if (!t) return;
  t.watch = (t.watch || []).concat(events);
  const sev = watchSeverity(t.watch);
  t.details.classList.add('watch');
  t.details.classList.toggle('watch-alert', sev === 'alert');
  t.details.classList.toggle('watch-warn', sev === 'warn');
  const w = t.details.querySelector('.wwatch');
  if (w) {
    w.textContent = '⚠ ' + watchKinds(t.watch);
    w.title = 'token watch: ' + t.watch.map((e) => e.kind + ' → ' + e.action +
      (e.detail ? ' (' + e.detail + ')' : '')).join('\n');
  }
}

function tokSummaryText(sum, truncated, events) {
  const warn = events && events.length ? '⚠ ' + watchKinds(events) + ' · ' : '';
  if (!sum) return warn + 'token confidence';
  const bits = [sum.n + ' tok'];
  if (sum.ppl != null) bits.push('ppl ' + sum.ppl.toFixed(2));
  if (sum.min_p != null) bits.push('min p ' + sum.min_p.toFixed(3));
  if (sum.low_p) bits.push(sum.low_p + ' below p½');
  if (sum.mean_H != null) bits.push('H̄ ' + sum.mean_H.toFixed(2));
  if (sum.tool_ppl != null) bits.push('tool ppl ' + sum.tool_ppl.toFixed(2));
  if (truncated) bits.push('first ' + truncated + ' dropped');
  return warn + 'token confidence · ' + bits.join(' · ');
}

function tokRender(body, rec) {
  body.innerHTML = '';
  const bar = document.createElement('div');
  bar.className = 'tokbar';
  for (const k of Object.keys(TOK_METRICS)) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'sbtn' + (k === tokMetric ? ' on' : '');
    b.textContent = TOK_METRICS[k].label;
    b.addEventListener('click', () => {
      tokMetric = k;
      try { localStorage.setItem('oc-tok-metric', k); } catch (e) {}
      tokRender(body, rec);
    });
    bar.appendChild(b);
  }
  body.appendChild(bar);
  // token_watch events: one line each, and their token spans outlined below.
  const flagged = {};
  if (rec.watch && rec.watch.length) {
    const ul = document.createElement('div');
    ul.className = 'watchlist';
    for (const e of rec.watch) {
      const li = document.createElement('div');
      li.className = 'wev sev-' + e.severity;
      li.textContent = '⚠ ' + e.kind + ' → ' + e.action + (e.cut ? ' (cut mid-stream)' : '') +
        ' · ' + e.detail + (e.text ? ' · «' + e.text + '»' : '');
      ul.appendChild(li);
      const spans = e.spans || (e.start != null ? [[e.start, e.end]] : []);
      for (const [a, b] of spans) {
        for (let i = a; i <= b; i++) (flagged[i] = flagged[i] || []).push(e.kind);
      }
    }
    body.appendChild(ul);
  }
  const pre = document.createElement('div');
  pre.className = 'toks';
  const bad = TOK_METRICS[tokMetric].bad;
  (rec.tokens || []).forEach((r, idx) => {
    const sp = document.createElement('span');
    sp.className = 'tok k' + (r[5] || 'c') + (r[4] === -1 ? ' tail' : '') +
      (flagged[idx] ? ' flag' : '');
    // A token ending mid UTF-8 character has no text of its own (the row
    // that completes the character shows it) — mark it so it can be hovered.
    if (r[0] === '') sp.classList.add('partial');
    sp.textContent = r[0] === '' ? '·' : r[0];
    const v = bad(r);
    if (v != null) sp.style.setProperty('--a', Math.round(Math.max(0, Math.min(1, v)) * 70) + '%');
    sp.title = 'p=' + (r[1] == null ? '?' : Math.exp(r[1]).toFixed(3)) +
      '  H=' + (r[2] == null ? '?' : r[2].toFixed(2)) +
      '  margin=' + (r[3] == null ? '?' : r[3].toFixed(3)) +
      '  rank=' + r[4] + '  ' + ({c: 'content', r: 'reasoning', t: 'tool args'}[r[5]] || '') +
      (r[0] === '' ? '  (partial UTF-8 byte(s))' : '') + tokAlts(r) +
      (flagged[idx] ? '\ntoken watch: ' + flagged[idx].join(', ') : '');
    pre.appendChild(sp);
  });
  body.appendChild(pre);
}

// What else the model considered at this step (server top_logprobs). The
// sampled candidate is marked ✓; when it is missing (rank -1) it came from
// outside the top-k list.
function tokAlts(r) {
  const alts = r[6];
  if (!alts || !alts.length) return '';
  const lines = alts.map((a, i) => (i === r[4] ? '✓ ' : '   ') +
    JSON.stringify(a[0]) + '  ' + Math.exp(a[1]).toFixed(3));
  if (r[4] === -1) lines.push('✓ (sampled outside this list)');
  return '\nconsidered:\n' + lines.join('\n');
}

// rec = full record (live event) or null + a side-log ref to fetch on open.
// watch = compact token_watch events for a replayed fold (rows not loaded yet).
function tokstatsFold(rec, ref, watch) {
  const d = document.createElement('details');
  d.className = 'think tokstats';
  d.innerHTML = '<summary></summary><div class="body"></div>';
  const events = rec ? rec.watch : watch;
  if (events && events.length) d.classList.add('watch', 'sev-' + watchSeverity(events));
  d.querySelector('summary').textContent = rec ? tokSummaryText(rec.summary, rec.truncated, events)
                                               : tokSummaryText(null, 0, events);
  const body = d.querySelector('.body');
  let loaded = !!rec;
  if (rec) tokRender(body, rec);
  d.addEventListener('toggle', async () => {
    if (!d.open || loaded) return;
    loaded = true;
    body.textContent = 'loading…';
    try {
      const sid = previewing || currentSessionId;
      const r = await (await fetch('/api/tokstats?id=' + encodeURIComponent(sid) +
                                   '&seq=' + encodeURIComponent(ref))).json();
      if (r.error) { body.textContent = r.error; return; }
      d.querySelector('summary').textContent = tokSummaryText(r.summary, r.truncated, r.watch);
      tokRender(body, r);
    } catch (e) { body.textContent = 'failed: ' + e; loaded = false; }
  });
  return d;
}

function reasoning(text) {
  if (!thinkEl) {
    const d = document.createElement('details');
    d.className = 'think';
    d.innerHTML = '<summary>thinking…</summary><div class="body"></div>';
    stamp(metaMount(d));
    thinkEl = d;
  }
  thinkEl.querySelector('.body').textContent += text;
  stickScroll();
}

// Server phases that mean "the backend went quiet" — core/turn.py emits them
// from the stream stall detector, so the UI can flag a wedge before the local
// watchdog threshold is reached.
const STALL_PHASES = ['waiting', 'stall_retry'];

function handle(ev) {
  // Any event is proof of life: it resets the stall watchdog. Ignore the
  // periodic header chip refreshes (tokens/stats) — they keep flowing while a
  // turn is genuinely wedged and would mask it.
  if (['tokens', 'stats'].indexOf(ev.type) < 0) lastEventAt = Date.now();
  // History preview is read-only: drop render events while it's open (header
  // chips still update); count them so the banner shows activity happened.
  if (previewing && ['tokens','stats','state','switched','mode','token_stats','simple','modepick','connect_request','connect_done',
                     'loopguard','loopguard_done','permission','permission_done',
                     'grants_changed'].indexOf(ev.type) < 0) {
    missedLive++;
    const lv = document.querySelector('#previewbar .pb-live');
    if (lv) lv.textContent = '· ' + missedLive + ' live event' +
      (missedLive > 1 ? 's' : '') + ' hidden';
    return;
  }
  if (ev.type === 'token') {
    thinkEl = null;
    if (!streamEl) {
      // Stream inside the open work fold: visible while it runs, folded away
      // once the cleaned final response replaces it below the fold.
      streamEl = document.createElement('div');
      streamEl.className = 'msg assistant streaming';
      streamRaw = '';
      stamp(metaMount(streamEl));   // hover → when the first token landed
    }
    streamRaw += ev.text;
    scheduleStreamRender();
    lastTokenAt = Date.now();
    stallBudgetMs = 0;   // prefill budget spent; the inter-token fuse is short
    streamEl.classList.remove('paused');
    setActivity('streaming');
    stickScroll();
  } else if (ev.type === 'connect_request') {
    connectPrompt(ev);
    notify('Connection attempt from ' + ev.ip + ' (code ' + ev.code + ')');
  } else if (ev.type === 'connect_done') {
    const el = connectEls[ev.id];
    if (el) { (el.closest('.row') || el).remove(); delete connectEls[ev.id]; }
  } else if (ev.type === 'token_stats') {
    tokStats = ev; renderTokStatsBtn();
  } else if (ev.type === 'simple') {
    simpleState = ev; renderSimpleChip();
  } else if (ev.type === 'modepick') {
    modePickState = ev; renderModePick();
  } else if (ev.type === 'tokstats') {
    stamp(metaMount(tokstatsFold(ev, null)));
    noteWatch(ev.watch);
  } else if (ev.type === 'changeset') {
    // Fires once at round end, before `response` — stash it on the open work
    // fold so endTurn() renders it under that round, not the next one.
    if (turn) turn.changeset = ev;
  } else if (ev.type === 'response') {
    dropStream();
    endTurn();
    if (ev.text) assistantMd(ev.text);
  } else if (ev.type === 'user') {
    endTurn();
    busyFlag = true;
    lastTokenAt = 0;
    stallBudgetMs = 0;
    setActivity('thinking');
    row('msg user', null, ev.text);
  } else if (ev.type === 'injected') {
    // Not the user's words: the turn's own note (verify failure, goal check).
    endStream();
    injectedNote(ev.kind, ev.text);
  } else if (ev.type === 'tool_call') {
    endStream();
    setActivity('tool');
    toolCall(ev.name, ev.args, ev.args_full, ev.summary);
  } else if (ev.type === 'tool_result') {
    toolResult(ev.name, ev.ok);
    // Back to the model unless other calls of this batch are still running.
    if (!Object.keys(pendingTools).some(n => pendingTools[n].length))
      setActivity('thinking');
  } else if (ev.type === 'tool_io') {
    toolOutput(ev.name, ev.ok, ev.text, ev.ms, ev.classify, ev.to_model);
  } else if (ev.type === 'phase') {
    // A stall heartbeat is not a new step in the turn: keep the half-finished
    // stream bubble (and its caret) open so the gap is visible where the text
    // stopped, instead of closing it as if the model had moved on.
    if (STALL_PHASES.indexOf(ev.label) < 0) endStream();
    metaRow(ev.label.startsWith('token_watch') ? 'phase watch' : 'phase',
            '• ' + ev.label + (ev.detail ? ': ' + ev.detail : ''));
    if (turn) turn.steps++;
    setBusy(true, ev.label + (ev.detail ? ': ' + ev.detail : ''));
    // The server's own stall heartbeat outranks the local watchdog: it knows
    // the stream has been silent even when phases keep arriving.
    if (STALL_PHASES.indexOf(ev.label) >= 0) {
      // "40s of 260s — backend quiet (…)": the server timed the silence and
      // knows this model's budget for it, so both numbers are adopted as-is.
      const m = /(\d+)s(?:\s+of\s+(\d+)s)?/.exec(ev.detail || '');
      const quietS = m ? Number(m[1]) : 0;
      stallBudgetMs = (m && m[2]) ? Number(m[2]) * 1000 : 0;
      lastEventAt = quietS ? Date.now() - quietS * 1000 : Date.now() - STALL_MS;
      renderActivity();
    } else {
      stallBudgetMs = 0;
      setActivity('thinking');
    }
  } else if (ev.type === 'progress') {
    setBusy(true, 'iteration ' + ev.done + '/' + ev.limit + '…');
    if (turn) turn.details.querySelector('.wmeta').textContent =
      'iteration ' + ev.done + '/' + ev.limit;
  } else if (ev.type === 'reasoning') {
    setActivity('thinking');
    reasoning(ev.text);
  } else if (ev.type === 'sys') {
    if (ev.error) row('sys error', null, ev.text);
    else metaRow('sys', ev.text);
  } else if (ev.type === 'retryable') {
    showRetry(ev.text, ev.reason);
  } else if (ev.type === 'grants_changed') {
    if (ev.pending) {
      row('sys', null, '⚑ agent requests access to a new path — grant or ' +
          'reject in the Access section (opened at left)');
      toggleDrawer('left', 'lefttoggle', true, false);
      const fold = document.getElementById('accessfold');
      if (fold) fold.open = true;   // surface the request; toggle → loadGrants
    }
    loadGrants();
  } else if (ev.type === 'permission') {
    endStream();
    permissionPrompt(ev);
    setAttention('wait', '🔒 ' + (ev.question || 'permission required'));
    setActivity('waiting');
    setBusy(true, 'permission — waiting for your decision');
  } else if (ev.type === 'permission_done') {
    resolvePermission(ev.id, ev.choice);
    if (!permPrompts.size) { clearAttention(); setActivity('thinking'); }
  } else if (ev.type === 'loopguard') {
    endStream();
    loopGuardPrompt(ev);
    setAttention('wait', '⚠ loop guard — the agent is repeating itself');
    setActivity('waiting');
    setBusy(true, 'loop guard — waiting for your decision');
  } else if (ev.type === 'loopguard_done') {
    resolveLoopGuard(ev.choice);
    clearAttention();
    setActivity('thinking');
  } else if (ev.type === 'signal') {
    // Keep the raw streamed text as a folded intermediate step; the cleaned
    // final text arrives separately via `response`.
    endStream();
    metaRow('signal', '⚑ ' + ev.kind + (ev.payload ? ': ' + ev.payload : ''));
  } else if (ev.type === 'ask') {
    endStream();
    setActivity('waiting');
    showAsk(ev.kind, ev.text);
    setAttention('wait', '⚑ ' + ev.kind + ': ' + (ev.text || ''));
  } else if (ev.type === 'usage') {
    const bits = [ev.text, ev.tiers].filter(Boolean).join('  ·  ');
    const calls = ev.calls || [];
    if (bits || calls.length) {
      const d = document.createElement('details');
      d.className = 'usage';
      let body = '';
      for (const c of calls) {
        body += '+' + (c.t || 0).toFixed(1) + 's  ' + (c.role || '?') +
                '  ' + (c.model || '?') + '  [' + (c.tier || '?') + ']\n';
      }
      d.innerHTML = '<summary title="Click for per-call LLM detail">' + esc(bits) +
        (body ? ' ▾' : '') + '</summary>' +
        (body ? '<div class="body">' + esc(body) + '</div>' : '');
      mount(d);
    }
  } else if (ev.type === 'state') {
    if (ev.state === 'busy') {
      busyFlag = true;
      if (liveActivity === 'idle') setActivity('thinking');
    } else {
      const wasBusy = busyFlag;
      busyFlag = false;
      setActivity('idle');
      // A turn that was stopped/errored mid-tool leaves calls with no result;
      // drop them so the next turn's activity tracking starts clean.
      pendingTools = {}; resolvedTools = {};
      endStream();   // error/abort path: keep whatever streamed, folded
      endTurn();
      resolveLoopGuard('stop');   // turn over — retire any pending prompt
      // A pending question outranks "finished": it still needs an answer.
      // Only a turn that was actually running counts as finished — the server
      // also reports idle on connect, and that is not news.
      if (document.getElementById('askbox')) setAttention('wait', null);
      else if (wasBusy) setAttention('done', 'turn finished');
      if (wasBusy) loadPlan();   // steps advance as the agent works
      // A new session reaches disk only when its first turn ends; without
      // this it stayed missing from the drawer until something else reloaded it.
      if (wasBusy && drawerOpenFor('sessfold')) loadSessions();
    }
    if (ev.state !== 'busy' && document.getElementById('askbox'))
      setBusy(false, 'waiting for your answer');
    else
      setBusy(ev.state === 'busy', ev.state === 'busy' ? 'working…' : ev.state);
  } else if (ev.type === 'mode') {
    setSessionMode(ev.mode, ev.locked);
  } else if (ev.type === 'live') {
    // A browser tab attached or left: the drawer's "● N" counts changed.
    if (drawerOpenFor('sessfold')) loadSessions();
  } else if (ev.type === 'switched') {
    clearPreview();
    resyncView().then(() => row('sys', null, '⇄ switched to session ' + ev.session));
    if (drawerOpenFor('sessfold')) loadSessions();
  } else if (ev.type === 'openview') {
    // A slash command asked for a centre-column view (e.g. /memory).
    if (ev.view === 'memory') openMemoryView();
  } else if (ev.type === 'stats') {
    setIoChip(ev.in, ev.out, ev.cost_usd);
    // refresh the drawer section if it's visible
    if (drawerOpenFor('statsfold')) loadStats();
  } else if (ev.type === 'tokens') {
    document.getElementById('tokens').textContent =
      ev.used.toLocaleString() + ' / ' + ev.ctx.toLocaleString();
    const pct = ev.ctx ? Math.min(100, 100 * ev.used / ev.ctx) : 0;
    const fill = document.getElementById('tokenfill');
    fill.style.width = pct + '%';
    const wasHot = fill.classList.contains('hot');
    fill.className = pct > 75 ? 'hot' : '';
    // Crossing the line is the moment the bar means something. Mark the
    // crossing, once — a bar that pulses for the rest of the session is a bar
    // nobody looks at.
    if (pct > 75 && !wasHot) {
      const wrap = document.getElementById('tokenwrap');
      wrap.classList.add('crossed');
      setTimeout(() => wrap.classList.remove('crossed'), 1800);
    }
    // A red bar with no next step is just bad news. Past the threshold, offer
    // the thing that fixes it — /compact was a command you had to know.
    const cb = document.getElementById('compact');
    cb.style.display = pct > 75 ? '' : 'none';
    cb.title = 'Context is ' + Math.round(pct) + '% full — summarise the oldest ' +
               'messages to free room (same as /compact)';
  }
}

// Side drawers: left = sessions/upcoming features, right = live details
// (LLM call log + context buffer). Model chip / token bar open the right
// drawer and refresh the matching section.
const MOBILE_MQ = window.matchMedia('(max-width: 720px)');

// persist defaults to true: only *user* toggles should outlive the reload, so
// agent-driven opens (an access request) and the mobile "close the other one"
// pass false — otherwise a permission prompt or a phone visit would rewrite
// the layout the user chose.
function toggleDrawer(id, btnId, force, persist) {
  const el = document.getElementById(id);
  const open = force === undefined ? !el.classList.contains('open') : force;
  if (persist !== false) {
    try { localStorage.setItem('oc-drawer-open-' + id, open ? '1' : '0'); }
    catch (e) {}
  }
  el.classList.toggle('open', open);
  document.getElementById(btnId).classList.toggle('active', open);
  const rz = document.getElementById(id === 'left' ? 'resize-left' : 'resize-right');
  if (rz) rz.classList.toggle('hidden', !open);
  if (MOBILE_MQ.matches) {
    // Overlay drawers on narrow screens: only one open at a time, with a
    // tap-outside backdrop (dragging to resize doesn't apply here).
    if (open) {
      const other = id === 'left' ? 'right' : 'left';
      toggleDrawer(other, other === 'left' ? 'lefttoggle' : 'righttoggle',
                   false, false);
    }
    const backdrop = document.getElementById('backdrop');
    if (backdrop) backdrop.classList.toggle('open', open);
  }
  return open;
}
document.getElementById('backdrop').addEventListener('click', () => {
  toggleDrawer('left', 'lefttoggle', false);
  toggleDrawer('right', 'righttoggle', false);
});

// Draggable drawer width, persisted per side. Dragging the handle past the
// chat edge (width < 10px) folds the drawer, same as its toggle button.
function initResizer(side) {
  const aside = document.getElementById(side);
  const rz = document.getElementById('resize-' + side);
  const btn = side === 'left' ? 'lefttoggle' : 'righttoggle';
  const key = 'oc-drawer-' + side;
  try {
    const saved = parseInt(localStorage.getItem(key) || '', 10);
    if (saved >= 120) aside.style.setProperty('--w', saved + 'px');
  } catch (e) {}
  let startX = 0, startW = 0;
  function onMove(ev) {
    const dx = ev.clientX - startX;
    let w = startW + (side === 'left' ? dx : -dx);
    w = Math.min(700, w);
    if (w < 10) {                       // dragged past the edge → fold
      endDrag();
      toggleDrawer(side, btn, false);
      return;
    }
    aside.style.setProperty('--w', Math.max(120, w) + 'px');
  }
  function endDrag() {
    aside.classList.remove('resizing');
    rz.classList.remove('active');
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', endDrag);
    document.body.style.userSelect = '';
    const cur = parseInt(getComputedStyle(aside).width, 10);
    if (cur >= 120) { try { localStorage.setItem(key, cur); } catch (e) {} }
  }
  rz.addEventListener('pointerdown', (ev) => {
    if (!aside.classList.contains('open')) return;
    ev.preventDefault();
    startX = ev.clientX;
    startW = parseInt(getComputedStyle(aside).width, 10) || 280;
    aside.classList.add('resizing');
    rz.classList.add('active');
    document.body.style.userSelect = 'none';
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', endDrag);
  });
}
initResizer('left');
initResizer('right');
async function loadModelCalls() {
  if (!foldOpen('mcfold')) return;
  const el = document.getElementById('mcbody');
  el.textContent = '…';
  try { el.textContent = (await (await fetch('/api/modelcalls')).json()).text; }
  catch (e) { el.textContent = 'failed: ' + e; }
}
function fmtK(n) {
  n = n || 0;
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(n >= 1e4 ? 0 : 1) + 'k';
  return String(n);
}

function fmtUsd(n) {
  if (!n) return '';
  return n < 0.01 ? ' · <$0.01' : ' · $' + n.toFixed(n < 1 ? 3 : 2);
}

function setIoChip(inTok, outTok, costUsd) {
  document.getElementById('iostats').textContent =
    '↑' + fmtK(inTok) + ' ↓' + fmtK(outTok) + fmtUsd(costUsd);
}

// Session chip: show the human name (fall back to a short id), keep the full
// id in the tooltip, and reflect the name in the window title. The id stays
// reachable via the tooltip and the sessions panel, so it no longer eats the
// header width with a long timestamp id.
// Held so the copy button (and anything else needing the raw id) does not have
// to parse it back out of a tooltip.
let currentSessionId = '';

function setSessionChip(id, name) {
  currentSessionId = id || '';
  setUrlSession(currentSessionId);
  const label = name || (id ? id.slice(0, 8) + '…' : '—');
  const chip = document.getElementById('session');
  chip.textContent = label;
  chip.title = 'session: ' + id + (name ? '\nname: ' + name : '') +
               '\nclick for the sessions panel, where "⧉ id" copies the id';
  titleBase = 'owncoder' + (name || id ? ' — ' + (name || id) : '');
  renderTitle();
}

// ── Attention ──────────────────────────────────────────────────────────────
// A turn can run for minutes, and the permission / loop-guard prompts DENY or
// stop on timeout. Someone who tabbed away has no way to know either happened,
// so the tab itself carries the state: title prefix, favicon colour, and — if
// they asked for it — a desktop notification.
let titleBase = 'owncoder';
let attention = null;          // null | 'wait' (needs an answer) | 'done'

function renderTitle() {
  document.title = (attention === 'wait' ? '● ' : attention === 'done' ? '✓ ' : '') +
                   titleBase;
}

// Drawn rather than shipped as a file: one <link> and no extra request, and
// the colour can follow the state. Without this the page had no icon at all.
function faviconSvg(color) {
  return 'data:image/svg+xml,' + encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">' +
    '<rect width="32" height="32" rx="7" fill="#1c1f26"/>' +
    '<circle cx="16" cy="16" r="8" fill="' + color + '"/></svg>');
}
const FAVICON = {null: '#6aa6ff', wait: '#e0a13a', done: '#4bbf73'};
function renderFavicon() {
  const link = document.getElementById('favicon');
  if (link) link.href = faviconSvg(FAVICON[attention] || FAVICON.null);
}

// Notifications are opt-in behind the 🔔 button: requesting permission
// unprompted on first load is the behaviour every site is disliked for.
function notifyEnabled() {
  return 'Notification' in window && Notification.permission === 'granted' &&
         localStorage.getItem('oc-notify') === '1';
}
function notify(text) {
  if (!notifyEnabled()) return;
  try {
    const n = new Notification(titleBase, {body: text, tag: 'owncoder', renotify: true});
    n.onclick = () => { window.focus(); n.close(); };
  } catch (e) {}
}
function renderNotifyBtn() {
  const b = document.getElementById('notifytoggle');
  if (!b) return;
  const on = notifyEnabled();
  b.classList.toggle('active', on);
  b.textContent = on ? '🔔' : '🔕';
  b.title = !('Notification' in window) ? 'Desktop notifications unsupported here'
    : Notification.permission === 'denied'
      ? 'Desktop notifications blocked for this site — allow them in the browser'
      : on ? 'Desktop notifications on — click to mute'
           : 'Notify me when the agent needs an answer or finishes';
}

// Away = not looking at this tab. document.hidden alone misses the common
// case of a visible-but-unfocused window next to an editor.
function away() {
  return document.hidden || (document.hasFocus && !document.hasFocus());
}

function setAttention(kind, text) {
  if (kind === 'done' && !away()) return;   // they watched it land
  if (attention === kind) return;
  attention = kind;
  renderTitle();
  renderFavicon();
  if (kind && away() && text) notify(text);
}
function clearAttention() {
  if (attention === null) return;
  attention = null;
  renderTitle();
  renderFavicon();
}
// A finished turn is news only until you look; a pending prompt stays flagged
// until it is actually answered.
window.addEventListener('focus', () => { if (attention === 'done') clearAttention(); });
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && attention === 'done') clearAttention();
});

// Unicode sparkline over bucketed values — nulls (buckets with no calls)
// render as a gap so a quiet night doesn't read as a throughput collapse.
// Scaled from 0, not from the minimum, so bar height is proportional to the
// actual rate rather than to variation within the window.
const SPARK = '▁▂▃▄▅▆▇█';
function sparkline(vals) {
  const nums = (vals || []).filter(v => v != null);
  if (nums.length < 2) return '';
  const max = Math.max(...nums);
  if (!max) return '';
  return vals.map(v => v == null ? '·'
    : SPARK[Math.min(7, Math.round((v / max) * 7))]).join('');
}

// Describes the sparkline's window, not its data: the bars always span the
// full 7 days, so labelling it by the oldest sample would disagree with them.
function spanLabel(series) {
  const seen = series.filter(b => b.calls);
  if (!seen.length) return '';
  const ageH = Math.round((Date.now() / 1000 - seen[0].t) / 3600);
  return '  (oldest sample ' +
    (ageH >= 48 ? Math.round(ageH / 24) + 'd' : ageH + 'h') + ' ago)';
}

// Throughput chips for a model row. Values are the EWMA over past calls,
// persisted across sessions in model_stats.json. Rounded to whole tok/s so a
// jittering last-sample doesn't defeat loadModels' unchanged-HTML skip.
function tpsChip(t) {
  if (!t || (!t.in_tps_ewma && !t.tps_ewma)) return '';
  const parts = [];
  if (t.in_tps_ewma) parts.push('↑' + Math.round(t.in_tps_ewma));
  if (t.tps_ewma) parts.push('↓' + Math.round(t.tps_ewma));
  return '<span class="mtps" title="tok/s — prefill (uncached prompt ÷ TTFT) ' +
    'and decode (completion ÷ generation time), EWMA over past calls">' +
    parts.join(' ') + '/s</span>';
}

function tpsTip(t) {
  if (!t || !Object.keys(t).length) return '';
  let s = '\nthroughput (EWMA / avg / last):';
  if (t.in_tps_ewma) s += '\n  in  ' + t.in_tps_ewma + ' / ' +
    (t.in_tps_avg || '–') + ' / ' + (t.in_tps_last || '–') + ' tok/s' +
    ' (' + (t.in_samples || 0) + ' samples, uncached prompt ÷ TTFT)';
  if (t.tps_ewma) s += '\n  out ' + t.tps_ewma + ' / ' +
    (t.tps_avg || '–') + ' / ' + (t.tps_last || '–') + ' tok/s' +
    ' (' + (t.samples || 0) + ' samples)';
  if (t.ttft_ewma) s += '\n  ttft ' + t.ttft_ewma + 's (last ' + (t.ttft_last || '–') + 's)';
  if (t.tokens_in || t.tokens_out) s += '\n  lifetime ↑' + fmtK(t.tokens_in) +
    ' ↓' + fmtK(t.tokens_out);
  if (t.updated) s += '\n  updated ' + t.updated;
  return s;
}

// Models management: switch the active entry, enable/disable entries for the
// session, change model-mode. Actions POST /api/model then reload the panel.
async function modelAction(payload) {
  try {
    const r = await (await fetch('/api/model', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    })).json();
    row('sys' + (r.ok ? '' : ' error'), null, r.msg || (r.ok ? 'ok' : 'failed'));
  } catch (e) {
    row('sys error', null, 'model action failed: ' + e);
  }
  // Silent: a non-silent reload blanks the panel first, which resets its
  // scroll position — so toggling a model halfway down a long list jumped
  // back to the top. Silent keeps the scroll (the panel's own save/restore
  // in loadModels still applies).
  loadModels(true);
}

// Model rows whose details block is open; survives the 2 s poll re-render.
const modelsOpen = new Set();

// Details block for one model row: the human description in full, then every
// declared and measured fact the server sends. Rows left out when unset.
function modelDetails(e) {
  const t = e.tps || {};
  const rows = [
    ['model', e.model],
    ['endpoint', e.base_url],
    ['location', e.location],
    ['tier', e.tier],
    ['ctx', e.ctx ? e.ctx.toLocaleString('en-US').replace(/,/g, ' ') : ''],
    ['max out', e.out ? e.out.toLocaleString('en-US').replace(/,/g, ' ') : ''],
    ['params', e.params_b ? e.params_b + 'B' : ''],
    ['thinking', e.thinking ? 'yes' + (e.think_budget != null ? ', budget ' + e.think_budget : '') : ''],
    ['temperature', e.temperature != null && !e.embeddings ? String(e.temperature) : ''],
    ['vision', e.vision],
    ['tok/s declared', e.declared_tps ? String(e.declared_tps) : ''],
    ['tok/s measured', t.tps_ewma ? '↓' + Math.round(t.tps_ewma) +
      (t.in_tps_ewma ? '  ↑' + Math.round(t.in_tps_ewma) : '') +
      ' (' + (t.samples || 0) + ' samples)' : ''],
    ['indices', [['intel', e.intelligence_index], ['coding', e.coding_index],
                 ['agentic', e.agentic_index]]
      .filter(x => x[1]).map(x => x[0] + ' ' + x[1]).join(', ')],
    ['cost/1k', (e.cost_in_per_1k || e.cost_out_per_1k) ?
      '↑$' + e.cost_in_per_1k + ' ↓$' + e.cost_out_per_1k : ''],
    ['tags', (e.tags || []).join(', ')],
    ['reliability 24h', e.reliability && e.reliability.total ?
      e.reliability.success + ' ok / ' + e.reliability.failure + ' fail / ' +
      e.reliability.rate_limited + ' rate-limited' : ''],
  ].filter(r => r[1]);
  return '<div class="mdet">' +
    (e.description ? '<div class="mdet-desc">' + esc(e.description) + '</div>' : '') +
    rows.map(r => '<span class="mdk">' + esc(r[0]) + '</span><span class="mdv">' +
      esc(r[1]) + '</span>').join('') + '</div>';
}

async function loadModels(silent) {
  if (!foldOpen('modelsfold')) return;
  const el = document.getElementById('modelsbody');
  // Blanking the panel invalidates the unchanged-HTML cache below: without
  // this, re-opening the fold wrote '…', then the poll returned identical
  // HTML and skipped the write, leaving the panel stuck on the ellipsis.
  if (!silent) { el.textContent = '…'; el.dataset.lastHtml = ''; }
  try {
    const d = await (await fetch('/api/models')).json();
    let h = '<div class="modeline">mode <select id="modesel">' +
      (d.modes || []).map(m => '<option' + (m === d.mode ? ' selected' : '') + '>' +
        esc(m) + '</option>').join('') + '</select></div>';
    h += '<div class="mrolesec">active: ' + esc(d.active_model || '?') +
      ' <button class="mbtn" data-setup="1" title="Pins, ladder order, effort, saved profiles — drag and drop">🧩 setup &amp; profiles…</button></div>';
    if (d.roles && d.roles.length) {
      // Same in-flight marker as the model rows: a role with requests running
      // lights here, and its serving model lights in the list below (a ladder
      // role lights whichever entry actually answered, plus every entry in
      // flight when parallel calls landed on different ones).
      h += '<div class="mrolesec">roles' +
        d.roles.map(r => {
          const rn = r.running || 0;
          return '<div class="mrow' + (rn ? ' busy' : '') + '" style="padding-left:8px">' +
            '<span>' + (r.env_locked ? '🔒 ' : (r.pinned ? '📌 ' : '&nbsp;&nbsp; ')) +
            esc(r.role) + ' → ' + esc(r.entry) + ' [' + esc(r.tier) + ']' +
            (r.env_locked ? ' <span style="opacity:.6">env</span>' : '') + '</span>' +
            '<span class="mrun" title="requests in flight"><span class="mrun-dot"></span>' +
            (rn > 1 ? rn : '') + '</span></div>';
        }).join('') + '</div>';
    }
    const eps = d.endpoints || {};
    if (Object.keys(eps).length) {
      h += '<div class="mendpoints">running now: ' +
        Object.entries(eps).map(([label, n]) =>
          '<span class="mep">' + esc(label) + ':' + n + '</span>').join('') +
        (d.workers ? '<span class="mep">agents:' + d.workers + '</span>' : '') +
        '</div>';
    }
    const pinnedMap = {};
    const envLocked = {};
    (d.roles || []).forEach(r => {
      if (r.pinned) pinnedMap[r.role] = r.entry;
      // Env-forced roles cannot be pinned: the server rejects it and the role
      // row shows a lock. Disable the dropdown option rather than offering a
      // choice that silently does nothing.
      if (r.env_locked) envLocked[r.role] = true;
    });
    const roleOpts = (d.roles || []).map(r => r.role).filter(r => r !== 'embeddings');
    h += '<div class="mrolesec"><span style="opacity:.6">pin a model to a role from its ' +
      'dropdown; unpinned roles follow the fallback ladder</span>' +
      '<div style="opacity:.6">on/off is session-scoped</div></div>';
    // Group rows by endpoint location (local / LAN / cloud) so a whole class
    // can be toggled in one click — "disable all remote" over a long model
    // list otherwise means one click per model.
    const groupOrder = ['local', 'remote', 'cloud'];
    const groups = {};
    for (const e of (d.entries || [])) {
      const g = groupOrder.indexOf(e.location) >= 0 ? e.location : 'cloud';
      (groups[g] || (groups[g] = [])).push(e);
    }
    const allGroups = groupOrder.concat(
      Object.keys(groups).filter(k => groupOrder.indexOf(k) < 0));
    for (const g of allGroups) {
      const list = groups[g];
      if (!list || !list.length) continue;
      const names = list.map(e => e.name);
      const allOff = list.every(e => e.status === 'off');
      h += '<div class="mgroup"><span class="mglabel">' + esc(g) + ' (' + list.length +
        ')</span><button class="mbtn" data-bulk="' + esc(names.join(',')) +
        '" data-en="' + (allOff ? '1' : '0') + '">' +
        (allOff ? 'enable all' : 'disable all') + '</button></div>';
      for (const e of list) {
      const off = e.status === 'off';
      const running = e.running || 0;
      const t = e.tps || {};
      h += '<div class="mrow ' + esc(e.status) + (e.active ? ' active' : '') +
        (running ? ' busy' : '') + '"' +
        ' title="' + esc((e.description ? e.description + '\n\n' : '') + e.model + '\n' + e.base_url +
          (e.ctx ? '\nctx: ' + e.ctx.toLocaleString() +
            (e.out ? '  max out: ' + e.out.toLocaleString() : '') : '') +
          ((e.cost_in_per_1k || e.cost_out_per_1k) ?
            '\ncost/1k: ↑$' + e.cost_in_per_1k + ' ↓$' + e.cost_out_per_1k : '') +
          ((e.session_in || e.session_out) ?
            '\nthis session: ↑' + fmtK(e.session_in) + ' ↓' + fmtK(e.session_out) : '') +
          tpsTip(t) +
          (e.tags.length ? '\ntags: ' + e.tags.join(', ') : '')) + '">' +
        '<span class="mst"></span>' +
        '<span class="mname" data-mdet="' + esc(e.name) + '" title="details">' +
          (modelsOpen.has(e.name) ? '▾ ' : (e.active ? '▸ ' : '')) + esc(e.name) + '</span>' +
        '<span class="mtier">[' + esc(e.tier) + ']</span>' +
        '<span class="mid">' + esc(e.model) + '</span>' +
        '<span class="mrun" title="requests in flight"><span class="mrun-dot"></span>' +
          (running > 1 ? running : '') + '</span>' +
        (e.calls ? '<span class="mcalls" title="completed calls this session">×' + e.calls + '</span>' : '') +
        tpsChip(t) +
        (e.reliability && e.reliability.total ? '<span class="mrel" title="' +
          esc(e.reliability.success + ' ok / ' + e.reliability.failure + ' fail / ' +
            e.reliability.rate_limited + ' rate-limited, last 24h') + '">' +
          (e.reliability.success_rate != null ? Math.round(e.reliability.success_rate * 100) + '%' : '–') +
          ' (' + e.reliability.total + ')</span>' : '') +
        (e.embeddings ? '<span class="mtier">emb</span>' :
          '<select class="msel" data-rolefor="' + esc(e.name) + '">' +
          '<option value="">role…</option>' +
          '<option value="*|use_all">pin as ALL roles</option>' +
          (roleOpts.some(r => pinnedMap[r] === e.name)
            ? '<option value="*|release_all">unpin all roles</option>' : '') +
          roleOpts.map(r => {
            const isPinned = pinnedMap[r] === e.name;
            const locked = !!envLocked[r];
            return '<option value="' + esc(r) + '|' + (isPinned ? 'release' : 'use') + '"' +
              (locked ? ' disabled' : '') + '>' +
              esc((isPinned ? 'unpin as ' : 'pin as ') + r) +
              (locked ? ' (env)' : '') + '</option>';
          }).join('') + '</select>') +
        '<button class="mbtn" data-toggle="' + esc(e.name) + '" data-en="' +
          (off ? '1' : '') + '">' + (off ? 'enable' : 'disable') + '</button>' +
        (off ? '<button class="mbtn" data-save="' + esc(e.name) + '" title="persist THIS model as disabled for future sessions (model_state.json) — one entry, not the whole group">keep off</button>' : '') +
        '</div>';
      if (modelsOpen.has(e.name)) h += modelDetails(e);
      else if (e.description) h += '<div class="mdesc' + (off ? ' off' : '') +
        '" data-mdet="' + esc(e.name) + '" title="' + esc(e.description) + '">' +
        esc(e.description) + '</div>';
      }
    }
    // Skip the DOM write entirely when nothing changed — a poll landing on an
    // unchanged panel is the common case, and rewriting innerHTML every 2s
    // was what caused the blink + scroll-to-top even when idle.
    if (h === el.dataset.lastHtml) return;
    el.dataset.lastHtml = h;
    const scrollTop = el.scrollTop;
    el.innerHTML = h;
    el.scrollTop = scrollTop;
    el.querySelectorAll('[data-rolefor]').forEach(sel => sel.addEventListener('change', () => {
      if (!sel.value) return;
      const [role, act] = sel.value.split('|');
      if (act === 'use_all' || act === 'release_all') {
        // role is '*' here — the server expands it to every applicable role
        // (all except the embedding role) and applies it in one action.
        modelAction({action: act, entry: sel.dataset.rolefor});
      } else {
        modelAction({action: act, entry: sel.dataset.rolefor, role: role});
      }
      sel.value = '';
    }));
    // Compare against the literal '1': dataset values are strings, so
    // `!!b.dataset.en` is true for the string '0' too — that made the group
    // "disable all" button send enabled=true and turn everything ON.
    el.querySelectorAll('[data-toggle]').forEach(b => b.addEventListener('click', () =>
      modelAction({action: 'toggle', entry: b.dataset.toggle, enabled: b.dataset.en === '1'})));
    el.querySelectorAll('[data-save]').forEach(b => b.addEventListener('click', () =>
      modelAction({action: 'toggle', entry: b.dataset.save, enabled: false, save: true})));
    el.querySelectorAll('[data-bulk]').forEach(b => b.addEventListener('click', () =>
      modelAction({action: 'toggle_bulk', entries: b.dataset.bulk.split(','),
                   enabled: b.dataset.en === '1'})));
    el.querySelectorAll('[data-setup]').forEach(b => b.addEventListener('click', openSetupView));
    el.querySelectorAll('[data-mdet]').forEach(x => x.addEventListener('click', () => {
      const n = x.dataset.mdet;
      if (modelsOpen.has(n)) modelsOpen.delete(n); else modelsOpen.add(n);
      loadModels(true);
    }));
    document.getElementById('modesel').addEventListener('change', (ev) =>
      modelAction({action: 'mode', mode: ev.target.value}));
  } catch (e) { el.textContent = 'failed: ' + e; }
}

async function loadStats() {
  if (!foldOpen('statsfold')) return;
  const el = document.getElementById('statsbody');
  el.textContent = '…';
  try {
    const d = await (await fetch('/api/stats')).json();
    const s = d.stats || {};
    let out = 'in:  ' + (s.input_tokens || 0).toLocaleString() + ' tok\n' +
              'out: ' + (s.output_tokens || 0).toLocaleString() + ' tok\n' +
              'LLM calls: ' + (s.calls || 0) + '   messages: ' + (d.messages || 0);
    if (s.in_tps) out += '\nin-tok/s:  ' + s.in_tps.toFixed(1);
    if (s.out_tps) out += '\nout-tok/s: ' + s.out_tps.toFixed(1);
    if (d.cost_usd) out += '\nest. cost: $' + d.cost_usd.toFixed(d.cost_usd < 1 ? 3 : 2)
      + ' (paid-tier calls only)';
    setIoChip(s.input_tokens, s.output_tokens, d.cost_usd);
    const rows = d.models || [];
    if (rows.length) {
      out += '\n\nper model (calls, ↑in, ↓out):\n';
      const w = Math.max(...rows.map(r => (r.role + ' ' + r.model).length));
      out += rows.map(r =>
        (r.role + ' ' + r.model).padEnd(w) + '  [' + r.tier + ']  ×' + r.calls +
        ((r.in || r.out) ? '  ↑' + fmtK(r.in) + ' ↓' + fmtK(r.out) : '')
      ).join('\n');
    }
    const tp = d.throughput || [];
    if (tp.length) {
      // in = uncached prompt ÷ TTFT, out = completion ÷ generation time.
      // EWMA first (recent-weighted), lifetime average in parens, then the
      // 7-day sparkline of decode rate from the sample history.
      out += '\n\ntok/s per model — EWMA (lifetime avg), 7d decode trend:\n';
      out += tp.map(r => {
        const s = r.series || [];
        let line = r.name +
          '\n  ↑' + (r.in_tps_ewma ? r.in_tps_ewma.toFixed(0) : '–') +
          (r.in_tps_avg ? ' (' + r.in_tps_avg.toFixed(0) + ')' : '') +
          '  ↓' + (r.tps_ewma ? r.tps_ewma.toFixed(0) : '–') +
          (r.tps_avg ? ' (' + r.tps_avg.toFixed(0) + ')' : '') +
          (r.ttft_ewma ? '  ttft ' + r.ttft_ewma.toFixed(2) + 's' : '') +
          '  n=' + (r.samples || 0);
        if (r.tokens_in || r.tokens_out) {
          line += '  lifetime ↑' + fmtK(r.tokens_in) + ' ↓' + fmtK(r.tokens_out);
        }
        const spark = sparkline(s.map(b => b.out_tps));
        if (spark) line += '\n  7d ' + spark + spanLabel(s);
        const w = r.week || {}, day = r.day || {};
        if (w.calls) {
          line += '\n  ↓24h ' + (day.out_tps != null ? day.out_tps : '–') +
            '  7d ' + (w.out_tps != null ? w.out_tps : '–') +
            (w.out_tps_min != null ?
              ' (' + w.out_tps_min + '–' + w.out_tps_max + ')' : '') +
            '  ' + w.calls + ' calls/7d';
        }
        return line;
      }).join('\n');
    }
    const ob = (d.output || []).filter(r => r.tokens);
    if (ob.length) {
      out += '\n\noutput breakdown:\n' +
        ob.map(r => r.label.padEnd(10) + fmtK(r.tokens)).join('\n');
    }
    el.textContent = out;
  } catch (e) { el.textContent = 'failed: ' + e; }
}

async function loadContext() {
  if (!foldOpen('ctxfold')) return;
  const el = document.getElementById('ctxbody');
  el.textContent = '…';
  try {
    const c = await (await fetch('/api/context')).json();
    let s = 'tokens: ' + c.tokens.toLocaleString() + ' / ' + c.ctx.toLocaleString();
    if (c.ctx) s += '  (' + (100 * c.tokens / c.ctx).toFixed(1) + '%)';
    if (c.compaction_threshold) s += '\ncompaction at ' + Math.round(c.compaction_threshold * 100) + '%';
    if (c.peak) s += '\npeak: round=' + c.peak.round + '  last_round=' + c.peak.last_round;
    if (c.breakdown && c.breakdown.length) {
      s += '\n\n' + c.breakdown.map(r =>
        Object.entries(r).map(([k, v]) => k + '=' + v).join('  ')).join('\n');
    }
    el.textContent = s;
  } catch (e) { el.textContent = 'failed: ' + e; }
}
// What the agent remembers, one line per tier: cross-session notes, session
// summaries, facts rounds, skills, the code index, the KB. Counts and paths
// only — the content lives behind the tools and the /api/qa view.
function fmtBytes(n) {
  if (!n) return '';
  if (n >= 1 << 20) return (n / (1 << 20)).toFixed(1) + 'MB';
  if (n >= 1 << 10) return (n / (1 << 10)).toFixed(0) + 'kB';
  return n + 'B';
}

async function loadMemory(deep) {
  if (!foldOpen('memfold')) return;
  const el = document.getElementById('membody');
  el.textContent = deep ? 'scanning the project tree…' : '…';
  try {
    const d = await (await fetch('/api/memory' + (deep ? '?deep=1' : ''))).json();
    const tiers = d.tiers || [];
    let out = '';
    if (tiers.length) {
      const w = Math.max(...tiers.map(t => t.name.length));
      out += tiers.map(t => {
        let line = t.name.padEnd(w) + '  ' + fmtK(t.count).padStart(6);
        const extra = [t.detail, fmtBytes(t.size)].filter(Boolean).join('  ');
        if (extra) line += '   ' + extra;
        return line;
      }).join('\n');
    } else {
      out += 'nothing stored yet';
    }
    const notes = d.notes || [];
    if (notes.length) {
      out += '\n\nrecent notes:\n' + notes.map(n =>
        '· ' + n.title + (n.tags && n.tags.length ? '  [' + n.tags.join(' ') + ']' : '')
      ).join('\n');
    }
    const skills = d.skills || [];
    if (skills.length) {
      out += '\n\nskills:\n' + skills.map(s =>
        '· ' + s.name + (s.description ? ' — ' + s.description : '')).join('\n');
    }
    const idx = d.index;
    if (idx && idx.pending) {
      out += '\n\nnot yet indexed (' + idx.pending + ' of ' + idx.total +
        ' files) — run: agent index --update\n' +
        idx.paths.map(p => '· ' + p).join('\n');
    } else if (idx) {
      out += '\n\ncode index up to date (' + idx.total + ' files on disk)';
    }
    if (d.agent_dir) out += '\n\nagent dir: ' + d.agent_dir;
    (d.warnings || []).forEach(wmsg => { out += '\n! ' + wmsg; });
    el.textContent = out;
    const chip = document.getElementById('memcount');
    if (chip) {
      const notesTier = tiers.filter(t => t.name === 'notes')[0];
      chip.textContent = notesTier ? fmtK(notesTier.count) + ' notes' : '';
    }
  } catch (e) { el.textContent = 'failed: ' + e; }
}
// Memory browser in the centre column. The drawer panel answers "how much is
// stored"; this answers "show me", one tier at a time.
let memTier = 'note';

function memRow(it) {
  const div = document.createElement('div');
  div.className = 'mem-row';
  div.dataset.id = it.id;
  const head = document.createElement('div');
  head.className = 'mem-row-title';
  head.textContent = it.title;
  div.appendChild(head);
  if (it.tags && it.tags.length) {
    const tags = document.createElement('span');
    tags.className = 'mem-tags';
    tags.textContent = it.tags.join(' · ');
    div.appendChild(tags);
  }
  if (it.preview) {
    const p = document.createElement('div');
    p.className = 'mem-prev';
    p.textContent = it.preview;
    div.appendChild(p);
  }
  div.addEventListener('click', () => {
    document.querySelectorAll('#memlist .mem-row.sel').forEach(r =>
      r.classList.remove('sel'));
    div.classList.add('sel');
    openMemItem(it.id);
  });
  return div;
}

async function loadMemTiers() {
  const rail = document.getElementById('memrail');
  rail.textContent = '…';
  try {
    const d = await (await fetch('/api/memory/tiers')).json();
    rail.textContent = '';
    (d.tiers || []).forEach(t => {
      const b = document.createElement('button');
      b.className = 'mem-tier' + (t.key === memTier ? ' sel' : '');
      b.innerHTML = '';
      b.textContent = t.label;
      const c = document.createElement('span');
      c.className = 'mem-count';
      c.textContent = t.count == null ? '–' : fmtK(t.count);
      b.appendChild(c);
      b.addEventListener('click', () => { memTier = t.key; loadMemTiers(); loadMemList(); });
      rail.appendChild(b);
    });
  } catch (e) { rail.textContent = 'failed: ' + e; }
}

async function loadMemList() {
  const list = document.getElementById('memlist');
  list.textContent = '…';
  const q = document.getElementById('memsearch').value.trim();
  try {
    const d = await (await fetch('/api/memory/browse?tier=' +
      encodeURIComponent(memTier) + '&q=' + encodeURIComponent(q))).json();
    list.textContent = '';
    if (d.error) { list.textContent = d.error; return; }
    if (d.note) {
      const n = document.createElement('div');
      n.className = 'dim'; n.textContent = d.note; list.appendChild(n);
    }
    if (!(d.items || []).length) {
      const n = document.createElement('div');
      n.className = 'dim';
      n.textContent = q ? 'nothing matches "' + q + '"' : 'nothing stored in this tier';
      list.appendChild(n);
      return;
    }
    d.items.forEach(it => list.appendChild(memRow(it)));
  } catch (e) { list.textContent = 'failed: ' + e; }
}

async function openMemItem(id) {
  const el = document.getElementById('memdetail');
  el.textContent = '…';
  try {
    const d = await (await fetch('/api/memory/item?tier=' +
      encodeURIComponent(memTier) + '&id=' + encodeURIComponent(id))).json();
    el.textContent = '';
    el.classList.remove('dim');
    if (d.error) { el.textContent = d.error; return; }
    const h = document.createElement('div');
    h.className = 'mem-detail-title';
    h.textContent = d.title || '(untitled)';
    el.appendChild(h);
    const meta = Object.entries(d.meta || {})
      .filter(([, v]) => v !== null && v !== undefined && v !== '')
      .map(([k, v]) => k + '=' + v).join('   ');
    if (meta || (d.tags || []).length) {
      const m = document.createElement('div');
      m.className = 'mem-detail-meta';
      m.textContent = [(d.tags || []).join(' · '), meta].filter(Boolean).join('   ');
      el.appendChild(m);
    }
    const body = document.createElement('pre');
    body.className = 'mem-detail-body';
    body.textContent = d.body || '';
    el.appendChild(body);
    if (memTier === 'unit' || memTier === 'asm_unit') {
      const x = document.createElement('button');
      x.className = 'sbtn'; x.textContent = '🧬 open in unit explorer';
      x.title = 'Parent, parts, calls and the code beside the description';
      x.addEventListener('click', () => openUnitView(memTier, id));
      el.insertBefore(x, body);
    }
  } catch (e) { el.textContent = 'failed: ' + e; }
}

function openMemoryView(tier) {
  if (tier) memTier = tier;
  showView('memory');
  loadMemTiers();
  loadMemList();
  document.getElementById('memsearch').focus();
}

document.getElementById('memback').addEventListener('click', () => showView('chat'));
document.getElementById('viewchip').addEventListener('click', () => showView('chat'));
document.getElementById('mempane').addEventListener('keydown', (e) => {
  if (e.key === 'Escape') showView('chat');
});
(() => {
  // Search re-runs on a short debounce: the store is local and the lists are
  // capped, so typing straight into results beats a submit button.
  let t = null;
  const inp = document.getElementById('memsearch');
  if (inp) inp.addEventListener('input', () => {
    clearTimeout(t);
    t = setTimeout(loadMemList, 200);
  });
})();

// ── code-unit explorer ──────────────────────────────────────────────────────
// Described units of any language (asm and binaries included), navigated the
// way the code is: file → roll-up → parts, calls / called-by, and the code the
// description is about beside it. A reviewer can correct, judge and
// re-describe a unit. Backend: agent/memory/units_{explorer,review}.py.
let unitTier = 'unit';
let unitFile = '';
let unitSel = '';
let unitHist = [];
let unitCur = null;          // last node payload, for the action buttons
const UNIT_PAGE = 100;

function unitApi(kind, params) {
  const qs = new URLSearchParams(Object.assign({tier: unitTier}, params || {}));
  return fetch('/api/units/' + kind + '?' + qs).then(r => r.json());
}

function unitPost(kind, body) {
  return fetch('/api/units/' + kind, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(Object.assign({tier: unitTier}, body)),
  }).then(r => r.json());
}

function unitSpan(u) {
  if (!u.lines) return '';
  const [a, b] = u.lines;
  // Binary units keep an address range in the line columns.
  if (u.addr) return '0x' + a.toString(16) + '–0x' + b.toString(16);
  return a === b ? 'L' + a : 'L' + a + '–' + b;
}

function unitShortTitle(u) {
  // The list already says which file; repeating ":line" after the name is noise.
  return (u.title || u.id || '').replace(/ — .*$/, '');
}

// Reviewer state and model confidence as one glyph string: what a reader
// scanning the tree needs to know before trusting a description.
function unitFlags(u) {
  let f = '';
  if (u.human) f += '✎';
  if (u.review === 'wrong') f += '✗';
  else if (u.review === 'ok') f += '✓';
  return f;
}

function unitLink(u, label) {
  const a = document.createElement('a');
  a.href = '#';
  a.className = 'unit-link' + (u.confidence === 'low' ? ' unit-low' : '');
  a.textContent = label || unitShortTitle(u);
  a.title = (u.path ? u.path + ' ' + unitSpan(u) : '') + (u.preview ? '\n' + u.preview : '');
  a.addEventListener('click', (e) => { e.preventDefault(); openUnit(u.id); });
  return a;
}

async function loadUnitSummary() {
  const sel = document.getElementById('unittier');
  try {
    const d = await unitApi('summary');
    sel.textContent = '';
    const tiers = d.tiers || [];
    // Open on a store that has something, unless the reader chose one.
    if (!tiers.some(t => t.key === unitTier && t.count))
      unitTier = (tiers.find(t => t.count) || tiers[0] || {key: unitTier}).key;
    tiers.forEach(t => {
      const o = document.createElement('option');
      o.value = t.key;
      o.textContent = t.label + ' (' + fmtK(t.described) + '/' + fmtK(t.count) + ')';
      o.selected = t.key === unitTier;
      sel.appendChild(o);
    });
  } catch (e) { sel.textContent = ''; }
}

async function loadUnitFiles() {
  const box = document.getElementById('unitfiles');
  box.textContent = '…';
  const q = document.getElementById('unitfileq').value.trim();
  try {
    const d = await unitApi('files', {q});
    box.textContent = '';
    if (d.note) { box.textContent = d.note; return; }
    const lv = document.getElementById('unitlevel');
    const top = Math.max(0, ...(d.files || []).map(f => f.top_level || 0));
    const keep = lv.value;
    lv.length = 1;
    for (let i = 0; i <= top; i++) {
      const o = document.createElement('option');
      o.value = String(i); o.textContent = 'L' + i;
      lv.appendChild(o);
    }
    lv.value = keep;
    (d.files || []).forEach(f => {
      const b = document.createElement('button');
      b.className = 'mem-tier' + (f.path === unitFile ? ' sel' : '');
      b.title = f.path;
      const name = document.createElement('span');
      name.className = 'unit-fname';
      name.textContent = f.path.split('/').slice(-2).join('/');
      const c = document.createElement('span');
      c.className = 'mem-count';
      c.textContent = fmtK(f.described) + '/' + fmtK(f.n);
      b.append(name, c);
      b.addEventListener('click', () => {
        unitFile = f.path;
        box.querySelectorAll('.sel').forEach(x => x.classList.remove('sel'));
        b.classList.add('sel');
        loadUnitTree();
      });
      box.appendChild(b);
    });
    if (d.total > (d.files || []).length) {
      const n = document.createElement('div');
      n.className = 'dim';
      n.textContent = (d.files || []).length + ' of ' + fmtK(d.total) + ' files — filter to narrow';
      box.appendChild(n);
    }
  } catch (e) { box.textContent = 'failed: ' + e; }
}

function unitRow(u, depth) {
  const wrap = document.createElement('div');
  wrap.className = 'unit-node';
  const r = document.createElement('div');
  r.className = 'unit-row' + (u.id === unitSel ? ' sel' : '')
    + (u.confidence === 'low' ? ' unit-low' : '') + (u.review === 'wrong' ? ' unit-wrong' : '');
  r.dataset.id = u.id;
  r.style.paddingLeft = (6 + depth * 14) + 'px';
  const tog = document.createElement('span');
  tog.className = 'unit-tog';
  tog.textContent = u.has_children ? '▸' : '·';
  const t = document.createElement('span');
  t.className = 'unit-title';
  t.textContent = unitShortTitle(u);
  const fl = document.createElement('span');
  fl.className = 'unit-flags';
  fl.textContent = unitFlags(u);
  const tags = document.createElement('span');
  tags.className = 'mem-tags';
  tags.textContent = (u.score != null ? u.score.toFixed(2) + ' ' : '')
    + 'L' + u.level + ' ' + u.status + (u.confidence ? ' ' + u.confidence : '')
    + ' ' + unitSpan(u) + (unitFile ? '' : '  ' + u.path.split('/').slice(-2).join('/'));
  r.append(tog, t, fl, tags);
  if (u.preview) r.title = u.preview;
  const kids = document.createElement('div');
  kids.className = 'unit-kids hidden';
  let loaded = false;
  tog.addEventListener('click', async (e) => {
    e.stopPropagation();
    if (!u.has_children) return;
    const open = kids.classList.toggle('hidden') === false;
    tog.textContent = open ? '▾' : '▸';
    if (open && !loaded) {
      loaded = true;
      await unitFill(kids, {parent: u.id}, depth + 1);
    }
  });
  r.addEventListener('click', () => openUnit(u.id));
  wrap.append(r, kids);
  return wrap;
}

async function unitFill(box, params, depth, offset) {
  offset = offset || 0;
  const pending = document.createElement('div');
  pending.className = 'dim'; pending.textContent = '…';
  box.appendChild(pending);
  try {
    const d = await unitApi('list', Object.assign({offset, limit: UNIT_PAGE}, params));
    pending.remove();
    if (d.error || d.note) {
      const n = document.createElement('div');
      n.className = 'dim'; n.textContent = d.error || d.note;
      box.appendChild(n);
    }
    (d.items || []).forEach(u => box.appendChild(unitRow(u, depth)));
    if (!offset && !(d.items || []).length && !(d.error || d.note)) {
      const n = document.createElement('div');
      n.className = 'dim'; n.textContent = 'nothing here';
      box.appendChild(n);
    }
    const shown = offset + (d.items || []).length;
    if (shown < (d.total || 0)) {
      const more = document.createElement('button');
      more.className = 'sbtn unit-more';
      more.style.marginLeft = (6 + depth * 14) + 'px';
      more.textContent = 'more… (' + shown + ' of ' + fmtK(d.total) + ')';
      more.addEventListener('click', () => { more.remove(); unitFill(box, params, depth, shown); });
      box.appendChild(more);
    }
    return d;
  } catch (e) { pending.textContent = 'failed: ' + e; }
}

function unitFilters() {
  const v = id => document.getElementById(id).value;
  return {q: v('unitsearch').trim(), level: v('unitlevel'), status: v('unitstatus'),
          confidence: v('unitconf'), review: v('unitreview'),
          semantic: document.getElementById('unitsem').checked ? '1' : ''};
}

function loadUnitTree() {
  const tree = document.getElementById('unittree');
  tree.textContent = '';
  const f = unitFilters();
  const filtered = f.q || f.level || f.status || f.confidence || f.review;
  if (!unitFile && !filtered) {
    tree.innerHTML = '<div class="dim">Pick a file, or search.</div>';
    return;
  }
  const head = document.createElement('div');
  head.className = 'unit-treehead';
  head.textContent = f.semantic && f.q ? '≈ nearest by meaning: ' + f.q
    : (unitFile ? unitFile : 'search: all files');
  if (unitFile && !(f.semantic && f.q)) {
    const x = document.createElement('button');
    x.className = 'sbtn'; x.textContent = '× all files';
    x.title = 'Search across every file';
    x.addEventListener('click', () => {
      unitFile = '';
      document.querySelectorAll('#unitfiles .sel').forEach(b => b.classList.remove('sel'));
      loadUnitTree();
    });
    head.appendChild(x);
  }
  tree.appendChild(head);
  // A filtered view is flat (matches lose their place in the tree); a bare
  // file shows its roots, expandable. Semantic search ignores the file.
  unitFill(tree, Object.assign({path: f.semantic && f.q ? '' : unitFile}, f), 0);
}

function unitSection(el, label, items, render) {
  if (!items || !items.length) return;
  const h = document.createElement('div');
  h.className = 'unit-sec';
  h.textContent = label;
  el.appendChild(h);
  const box = document.createElement('div');
  box.className = 'unit-links';
  items.forEach(it => box.appendChild(render(it)));
  el.appendChild(box);
}

function unitCallRender(c) {
  const suffix = (c.via === 'jump' ? ' ⤳' : '') + (c.count > 1 ? ' ×' + c.count : '');
  if (c.id) {
    const name = unitShortTitle(c);
    return unitLink(c, (c.label && c.label !== name ? c.label + ' → ' : '') + name + suffix);
  }
  const s = document.createElement('span');
  s.className = 'unit-ext';
  s.textContent = c.label + (c.external ? ' (outside)' : '') + suffix;
  return s;
}

const UNIT_EDGES_FROM = {
  ghidra: 'from Ghidra', code: 'from the code', listing: 'from the code',
  model: 'model guess — not checked against the code',
};

// One-hop neighbourhood: callers left, the unit in the middle, callees right.
// Plain SVG, text in currentColor so both themes work; nodes are links.
function unitGraph(d) {
  const ins = (d.callers || []).slice(0, 10), outs = (d.callees || []).slice(0, 10);
  if (!ins.length && !outs.length) return null;
  const rowH = 22, n = Math.max(ins.length, outs.length, 1);
  const H = n * rowH + 10, W = 640, cx = W / 2, cy = H / 2;
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
  svg.setAttribute('class', 'unit-graph');
  const mk = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
    if (text != null) e.textContent = text;
    svg.appendChild(e);
    return e;
  };
  const cut = (s, k) => s.length > k ? s.slice(0, k - 1) + '…' : s;
  const side = (list, x, anchor, edgeX) => list.forEach((c, i) => {
    const y = (H - list.length * rowH) / 2 + i * rowH + rowH / 2;
    mk('line', {x1: edgeX, y1: y, x2: cx + (anchor === 'end' ? -70 : 70), y2: cy,
                class: 'ug-edge' + (c.via === 'jump' ? ' ug-jump' : '')});
    const t = mk('text', {x, y: y + 4, 'text-anchor': anchor,
                          class: 'ug-node' + (c.id ? ' ug-link' : '')},
                 cut(c.id ? unitShortTitle(c) : c.label, 30));
    if (c.id) t.addEventListener('click', () => openUnit(c.id));
  });
  side(ins, 230, 'end', 236);
  side(outs, W - 230, 'start', W - 236);
  mk('rect', {x: cx - 70, y: cy - 12, width: 140, height: 24, rx: 6, class: 'ug-self'});
  mk('text', {x: cx, y: cy + 4, 'text-anchor': 'middle', class: 'ug-node ug-me'},
     cut(unitShortTitle(d.unit), 20));
  return svg;
}

function unitSource(el, src) {
  const sh = document.createElement('div');
  sh.className = 'unit-sec';
  sh.textContent = (src.pseudo ? 'pseudocode (Ghidra)' : 'code')
    + (src.truncated ? ' (first lines — unit is longer)' : '')
    + (src.stale ? ' — file is shorter than the unit; index is stale' : '');
  el.appendChild(sh);
  if (src.text === undefined) {
    const n = document.createElement('div');
    n.className = 'dim'; n.textContent = src.note || 'no source';
    el.appendChild(n);
    if (src.can_fetch && unitCur && unitCur.unit.addr) {
      const b = document.createElement('button');
      b.className = 'sbtn'; b.textContent = 'fetch pseudocode from REA';
      b.addEventListener('click', async () => {
        b.disabled = true; b.textContent = '…';
        const r = await unitApi('pseudo', {path: unitCur.unit.path, addr: unitCur.unit.addr});
        b.remove(); n.remove();
        unitSource(el, r.text ? {text: r.text, pseudo: true} : {note: r.error});
        sh.remove();
      });
      el.appendChild(b);
    }
    return;
  }
  const pre = document.createElement('pre');
  pre.className = 'unit-src';
  const lines = src.text.replace(/\n$/, '').split('\n');
  const start = src.start || 1;
  const w = String(start + lines.length - 1).length;
  const tg = src.targets || {};
  lines.forEach((l, i) => {
    const n = start + i;
    const ln = document.createElement('span');
    ln.className = 'unit-ln';
    ln.textContent = src.start ? String(n).padStart(w, ' ') + '  ' : '';
    pre.appendChild(ln);
    pre.appendChild(document.createTextNode(l));
    const t = tg[String(n)];
    // A branch whose target lives in another unit reads as a link to it.
    if (t && t.unit && t.unit.id !== unitSel) {
      pre.appendChild(document.createTextNode('  '));
      const a = unitLink({id: t.unit.id, title: t.unit.title}, (t.call ? '→ ' : '⤳ ')
        + unitShortTitle(t.unit));
      a.classList.add('unit-tgt');
      pre.appendChild(a);
    }
    pre.appendChild(document.createTextNode('\n'));
  });
  el.appendChild(pre);
}

function unitButton(label, title, fn) {
  const b = document.createElement('button');
  b.className = 'sbtn'; b.textContent = label; b.title = title;
  b.addEventListener('click', fn);
  return b;
}

function unitActions(d) {
  const bar = document.createElement('div');
  bar.className = 'unit-actions';
  const status = document.createElement('span');
  status.className = 'dim';
  const run = async (b, kind, body, okText) => {
    b.disabled = true; status.textContent = '…';
    const r = await unitPost(kind, Object.assign({id: d.unit.id}, body));
    b.disabled = false;
    if (r.error) { status.textContent = '✗ ' + r.error; return; }
    status.textContent = okText(r);
    openUnit(d.unit.id, true);
    // The row's glyphs changed too.
    const row = document.querySelector('#unittree .unit-row[data-id="' + d.unit.id + '"] .unit-flags');
    if (row) row.textContent = '…';
  };
  bar.appendChild(unitButton('✎ edit', 'Correct the name/description; it wins over the model and survives re-analysis',
    () => unitEditForm(d)));
  const v = (d.review || {}).verdict;
  const ok = unitButton(v === 'ok' ? '✓ ok (undo)' : '✓ ok', 'The description is right', () =>
    run(ok, 'review', {verdict: v === 'ok' ? '' : 'ok'}, () => 'marked'));
  const bad = unitButton(v === 'wrong' ? '✗ wrong (undo)' : '✗ wrong',
    'The description is wrong — say why; the note goes to the next re-description', () => {
      if (v === 'wrong') { run(bad, 'review', {verdict: ''}, () => 'cleared'); return; }
      const note = prompt('What is wrong with it? (goes to the next re-description)', '');
      if (note === null) return;
      run(bad, 'review', {verdict: 'wrong', note}, () => 'marked wrong');
    });
  const re = unitButton('↻ re-describe', 'Describe again with the session\'s current model'
    + (v === 'wrong' ? ', telling it your note' : ''), () =>
    run(re, 'redescribe', {}, r => '↻ ' + (r.model || '') + ': ' + (r.inferred_name || '')));
  const ask = unitButton('💬 ask agent', 'Put a question about this unit into the chat input',
    () => unitAsk(d));
  bar.append(ok, bad, re, ask, status);
  return bar;
}

function unitEditForm(d) {
  const el = document.getElementById('unitdetail');
  if (el.querySelector('.unit-edit')) return;
  const f = document.createElement('div');
  f.className = 'unit-edit';
  const rv = d.review || {};
  const name = document.createElement('input');
  name.value = rv.name || d.unit.inferred_name || '';
  name.placeholder = 'name';
  const desc = document.createElement('textarea');
  desc.rows = 5;
  desc.value = rv.description || d.unit.description || '';
  desc.placeholder = 'description';
  const save = unitButton('save', 'Keep this text over the model\'s', async () => {
    save.disabled = true;
    const r = await unitPost('edit', {id: d.unit.id, name: name.value, description: desc.value});
    if (r.error) { save.disabled = false; alert(r.error); return; }
    openUnit(d.unit.id, true);
  });
  const reset = unitButton('back to model text', 'Drop the correction', async () => {
    await unitPost('edit', {id: d.unit.id, name: '', description: ''});
    openUnit(d.unit.id, true);
  });
  const cancel = unitButton('cancel', '', () => f.remove());
  const btns = document.createElement('div');
  btns.className = 'unit-actions';
  btns.append(save, reset, cancel);
  f.append(name, desc, btns);
  const at = el.querySelector('.unit-desc');
  el.insertBefore(f, at);
  desc.focus();
}

function unitAsk(d) {
  const u = d.unit;
  const where = u.addr ? u.path + ' @ 0x' + u.addr : u.path + ':' + u.lines[0] + '-' + u.lines[1];
  const text = 'About ' + (u.inferred_name || u.id) + ' (' + where + ', '
    + (unitTier === 'asm_unit' ? 'asm unit ' : 'code unit ') + u.id + '): '
    + (u.description ? 'its description says "' + u.description + '". ' : '')
    + '\n\n';
  showView('chat');
  const inp = document.getElementById('input');
  inp.value = text;
  inp.focus();
  inp.setSelectionRange(text.length, text.length);
  if (typeof autoGrow === 'function') autoGrow();
}

function setUrlUnit(id, push) {
  const u = new URL(location.href);
  const want = id ? unitTier + ':' + id : null;
  if ((u.searchParams.get('u') || null) === want) return;
  if (want) u.searchParams.set('u', want); else u.searchParams.delete('u');
  u.searchParams.delete('token');
  // Following a link inside the explorer is navigation: Back returns.
  (push ? history.pushState : history.replaceState).call(history, {unit: want}, '', u);
}

async function openUnit(id, fromHist) {
  const el = document.getElementById('unitdetail');
  if (!fromHist && unitSel && unitSel !== id) unitHist.push(unitSel);
  setUrlUnit(id, !fromHist && unitSel !== id);
  unitSel = id;
  document.querySelectorAll('#unittree .unit-row').forEach(r =>
    r.classList.toggle('sel', r.dataset.id === id));
  el.textContent = '…';
  try {
    const d = await unitApi('node', {id});
    unitCur = d;
    el.textContent = '';
    el.classList.remove('dim');
    if (d.error) { el.textContent = d.error; return; }
    const u = d.unit;
    const nav = document.createElement('div');
    nav.className = 'unit-crumbs';
    if (unitHist.length) {
      nav.appendChild(unitButton('◀', 'Previous unit', () => openUnit(unitHist.pop(), true)));
    }
    d.breadcrumb.forEach(c => {
      nav.appendChild(unitLink(c));
      nav.appendChild(document.createTextNode(' › '));
    });
    const here = document.createElement('b');
    here.textContent = unitShortTitle(u) + ' ' + unitFlags(u);
    nav.appendChild(here);
    el.appendChild(nav);
    const meta = document.createElement('div');
    meta.className = 'mem-detail-meta';
    meta.textContent = [u.path + ' ' + unitSpan(u), 'L' + u.level, u.status,
      ...Object.entries(d.meta || {}).map(([k, v]) => k + '=' + v)].join('   ');
    el.appendChild(meta);
    el.appendChild(unitActions(d));
    const sib = document.createElement('div');
    sib.className = 'unit-sib';
    if (d.prev) sib.appendChild(unitLink(d.prev, '← ' + unitShortTitle(d.prev)));
    if (d.next) sib.appendChild(unitLink(d.next, unitShortTitle(d.next) + ' →'));
    if (u.path !== unitFile) {
      sib.appendChild(unitButton('show file', 'Open this unit\'s file in the tree',
        () => { unitFile = u.path; loadUnitTree(); loadUnitFiles(); }));
    }
    if (sib.childNodes.length) el.appendChild(sib);
    const rv = d.review;
    if (rv && (rv.name || rv.description || rv.verdict)) {
      const box = document.createElement('div');
      box.className = 'unit-review' + (rv.stale ? ' unit-stale' : '');
      const parts = [];
      if (rv.name || rv.description) parts.push('✎ reviewer text'
        + (rv.at ? ' (' + fmtMsgTime(rv.at * 1000) + ')' : ''));
      if (rv.stale) parts.push('⚠ the code changed since — check it still holds');
      if (rv.verdict) parts.push((rv.verdict === 'ok' ? '✓ judged right' : '✗ judged wrong')
        + (rv.note ? ': ' + rv.note : ''));
      box.textContent = parts.join('   ');
      el.appendChild(box);
    }
    const body = document.createElement('div');
    body.className = 'md unit-desc';
    body.innerHTML = u.description ? renderMd(u.description)
      : '<span class="dim">(not described yet)</span>';
    el.appendChild(body);
    if (d.model && (d.model.description || d.model.inferred_name)) {
      const det = document.createElement('details');
      det.className = 'unit-model';
      const s = document.createElement('summary');
      s.textContent = 'model\'s text';
      const p = document.createElement('div');
      p.textContent = [d.model.inferred_name, d.model.description].filter(Boolean).join(' — ');
      det.append(s, p);
      el.appendChild(det);
    }
    Object.entries(d.extra || {}).forEach(([k, v]) => {
      if (v === null || v === '' || (Array.isArray(v) && !v.length)
          || (typeof v === 'object' && !Array.isArray(v) && !Object.keys(v).length)) return;
      const h = document.createElement('div');
      h.className = 'unit-sec'; h.textContent = k.replace(/_/g, ' ');
      const p = document.createElement('pre');
      p.className = 'unit-extra';
      p.textContent = typeof v === 'string' ? v : JSON.stringify(v, null, 2);
      el.append(h, p);
    });
    unitSection(el, 'parts (' + d.children_total + ')', d.children, c => {
      const a = unitLink(c);
      a.textContent = unitShortTitle(c) + ' ' + unitFlags(c) + '  ' + unitSpan(c);
      return a;
    });
    const g = unitGraph(d);
    if (g) {
      const h = document.createElement('div');
      h.className = 'unit-sec';
      h.textContent = 'neighbourhood — ' + (UNIT_EDGES_FROM[d.edges_from] || '');
      el.append(h, g);
    }
    unitSection(el, 'calls (' + (d.callees || []).length + ')', d.callees, unitCallRender);
    unitSection(el, 'called by (' + (d.callers || []).length + ')', d.callers, unitCallRender);
    const rel = d.related || {};
    unitSection(el, 'index chunks over these lines', rel.chunks, c => {
      const a = document.createElement('a');
      a.href = '#'; a.className = 'unit-link'; a.textContent = c.title;
      a.addEventListener('click', e => { e.preventDefault(); openMemoryView('chunk'); openMemItem(c.id); });
      return a;
    });
    unitSection(el, 'kb nodes', rel.kb, c => {
      const a = document.createElement('a');
      a.href = '#'; a.className = 'unit-link'; a.textContent = c.title;
      a.addEventListener('click', e => { e.preventDefault(); openMemoryView('kb'); openMemItem(c.id); });
      return a;
    });
    unitSource(el, d.source || {});
    el.scrollTop = 0;
  } catch (e) { el.textContent = 'failed: ' + e; }
}

async function openUnitView(tier, id) {
  if (tier) unitTier = tier;
  showView('units');
  await loadUnitSummary();
  loadUnitFiles();
  loadUnitTree();
  if (id) {
    unitHist = [];
    unitSel = '';
    await openUnit(id, true);
    // Arriving at one unit (deep link, memory view): show where it sits.
    if (!unitFile && unitCur && unitCur.unit) {
      unitFile = unitCur.unit.path;
      loadUnitFiles();
      loadUnitTree();
    }
  }
}

// ?u=<tier>:<id> opens that unit — a link to one function can be shared.
function openUnitFromUrl() {
  const v = new URLSearchParams(location.search).get('u');
  if (!v || v.indexOf(':') < 0) return false;
  const i = v.indexOf(':');
  openUnitView(v.slice(0, i), v.slice(i + 1));
  return true;
}
window.addEventListener('popstate', () => {
  const v = new URLSearchParams(location.search).get('u');
  if (v) {
    const i = v.indexOf(':');
    if (currentView !== 'units') openUnitView(v.slice(0, i), v.slice(i + 1));
    else { unitTier = v.slice(0, i); openUnit(v.slice(i + 1), true); }
  } else if (currentView === 'units') showView('chat');
});

document.getElementById('memunits').addEventListener('click', () =>
  openUnitView(memTier === 'asm_unit' || memTier === 'unit' ? memTier : null));
document.getElementById('unitback').addEventListener('click', () => showView('chat'));
document.getElementById('unitpane').addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !e.target.closest('.unit-edit')) showView('chat');
});
document.getElementById('unittier').addEventListener('change', (e) => {
  unitTier = e.target.value;
  unitFile = ''; unitSel = ''; unitHist = [];
  document.getElementById('unitdetail').textContent = 'Pick a unit to read its description.';
  loadUnitFiles();
  loadUnitTree();
});
['unitlevel', 'unitstatus', 'unitconf', 'unitreview', 'unitsem'].forEach(id =>
  document.getElementById(id).addEventListener('change', loadUnitTree));
(() => {
  const deb = (fn, ms) => { let t = null; return () => { clearTimeout(t); t = setTimeout(fn, ms); }; };
  // Semantic search embeds the query server-side: wait for the typing to stop.
  const search = deb(loadUnitTree, 250);
  const slow = deb(loadUnitTree, 700);
  document.getElementById('unitsearch').addEventListener('input', () =>
    (document.getElementById('unitsem').checked ? slow : search)());
  document.getElementById('unitfileq').addEventListener('input', deb(loadUnitFiles, 250));
  setTimeout(openUnitFromUrl, 0);
})();

// Fold state for every <details class="dfold"> in both drawers, persisted per
// panel so the drawer comes back the way it was left. Restored at startup
// (see restoreFolds' call site) *after* the lazy-load toggle handlers are
// wired, so a fold that comes back open still loads its content.
function foldOpen(id) {
  const f = document.getElementById(id);
  return !f || f.open;   // no fold element → treat as visible
}
// Sections can be dragged between drawers (layout edit mode), so "is this
// visible" asks the drawer the fold sits in now, never a fixed side.
function drawerOf(id) {
  const f = document.getElementById(id);
  const a = f && f.closest('aside');
  return a ? a.id : 'right';
}
function drawerOpenFor(id) {
  return document.getElementById(drawerOf(id)).classList.contains('open');
}
function foldShown(id) { return foldOpen(id) && drawerOpenFor(id); }

function restoreFolds() {
  document.querySelectorAll('details.dfold').forEach(f => {
    if (!f.id) return;
    const key = 'oc-fold-' + f.id;
    try {
      const saved = localStorage.getItem(key);
      if (saved !== null) f.open = saved === '1';
    } catch (e) {}
    f.addEventListener('toggle', () => {
      try { localStorage.setItem(key, f.open ? '1' : '0'); } catch (e) {}
    });
  });
}

// Refresh (⟳) sits inside the <summary>: clicking it must not toggle the fold.
function wireRefresh(id, loader) {
  const el = document.getElementById(id);
  if (el) el.addEventListener('click', (e) => {
    e.preventDefault(); e.stopPropagation(); loader();
  });
}

function openDetails(loader, foldId) {
  const side = foldId ? drawerOf(foldId) : 'right';
  toggleDrawer(side, side + 'toggle', true);
  const f = foldId ? document.getElementById(foldId) : null;
  if (f && !f.open) { f.open = true; return; }   // toggle → the fold's loader
  loader();
}
// Access panel: allowed paths (grants) of the active session. Pending rows
// are agent requests awaiting a ✓/✗ decision.
async function grantAction(payload) {
  try {
    const r = await (await fetch('/api/grants', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    })).json();
    row('sys' + (r.ok ? '' : ' error'), null, r.msg || (r.ok ? 'ok' : 'failed'));
  } catch (e) {
    row('sys error', null, 'access change failed: ' + e);
  }
  loadGrants();
}

async function loadGrants() {
  const el = document.getElementById('accessbody');
  el.textContent = '…';
  try {
    const d = await (await fetch('/api/grants')).json();
    el.innerHTML = (d.grants || []).map(g => {
      const pend = g.state === 'pending';
      // The agent's stated reason is the only thing that makes an approve/deny
      // decision informed, so it rides along with the path, not just in a tooltip.
      const why = (g.reason || '').trim();
      return '<div class="grow' + (pend ? ' pending' : '') + '" title="' +
        esc(g.path) + (pend ? ' — requested by the agent, no access yet' : '') +
        (why ? ' — ' + esc(why) : '') + '">' +
        '<span class="gmode' + (g.mode === 'rw' ? ' rw' : '') + '">' + esc(g.mode) + '</span>' +
        '<span class="gpath">' + esc(g.path) +
        (why ? '<span class="greason">' + esc(why) + '</span>' : '') + '</span>' +
        (pend
          ? '<button class="sbtn" data-ga="accept" data-p="' + esc(g.path) + '" title="Grant access">✓</button>' +
            '<button class="sbtn" data-ga="reject" data-p="' + esc(g.path) + '" title="Reject request">✗</button>'
          : (g.origin === 'default'
             ? '<span class="gorigin" title="Project root — always granted">root</span>'
             : '<button class="sbtn" data-ga="remove" data-p="' + esc(g.path) + '" title="Revoke access">✗</button>')) +
        '</div>';
    }).join('') || '<div class="grow">project root only</div>';
    el.querySelectorAll('[data-ga]').forEach(b => b.addEventListener('click', () =>
      grantAction({action: b.dataset.ga, path: b.dataset.p})));
  } catch (e) { el.textContent = 'failed: ' + e; }
}
document.getElementById('accadd').addEventListener('click', () => {
  const p = document.getElementById('accpath').value.trim();
  if (!p) return;
  document.getElementById('accpath').value = '';
  grantAction({action: 'add', path: p,
               mode: document.getElementById('accmode').value});
});
document.getElementById('accpath').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') document.getElementById('accadd').click();
});
// ⟳ lives inside the <summary>; refresh without toggling the fold open/shut.
document.getElementById('d-access').addEventListener('click', (e) => {
  e.preventDefault(); e.stopPropagation(); loadGrants();
});

// Remote panel: [remote] SSH hosts from the user config. Buttons only narrow
// (off, revoke) or answer the per-host prompt ahead of time (approve); adding
// hosts and pinning host keys stay in the CLI (`agent remote trust`).
async function remoteAction(payload) {
  try {
    const r = await (await fetch('/api/remote', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    })).json();
    row('sys' + (r.ok ? '' : ' error'), null, r.msg || (r.ok ? 'ok' : 'failed'));
  } catch (e) {
    row('sys error', null, 'remote change failed: ' + e);
  }
  loadRemote();
}

async function loadRemote() {
  const el = document.getElementById('remotebody');
  const cnt = document.getElementById('remotecount');
  el.textContent = '…';
  try {
    const d = await (await fetch('/api/remote')).json();
    const hosts = d.hosts || [];
    const live = hosts.filter(h => d.enabled && h.configured && !h.off && !h.problems.length);
    cnt.textContent = hosts.length ? (live.length + '/' + hosts.length) : '';
    if (d.error) { el.textContent = d.error; return; }
    if (!hosts.length) {
      el.innerHTML = '<div class="grow">no hosts — add them in ~/.config/agent/agent.yaml (see agent/docs/remote.md)</div>';
      return;
    }
    const btn = (a, n, label, title) =>
      '<button class="sbtn" data-ra="' + a + '" data-n="' + esc(n) + '" title="' + esc(title) + '">' + label + '</button>';
    el.innerHTML = (d.enabled ? '<div class="rwarn">commands run on these hosts outside the local sandbox</div>'
                              : '<div class="rwarn">[remote] enabled = false in config — agent sees no hosts</div>') +
      hosts.map(h => {
        let state, cls = '', acts = '';
        if (!d.enabled || !h.configured) { state = 'disabled'; cls = ' off'; }
        else if (h.off) { state = 'off'; cls = ' off'; acts = btn('on', h.name, '▶', 'Switch on for this session'); }
        else if (h.problems.length) { state = 'not ready'; cls = ' pending'; }
        else {
          if (h.confirm === 'never') state = 'no prompt';
          else if (h.confirm === 'always') state = 'asks each time';
          else state = h.approved ? 'approved' : 'will ask';
          if (h.confirm === 'session')
            acts += h.approved ? btn('revoke', h.name, '✗', 'Revoke approval — next command asks again')
                               : btn('approve', h.name, '✓', 'Approve for this session (no further prompts)');
          acts += btn('check', h.name, '⇄', 'Test-connect') +
                  btn('off', h.name, '⏸', 'Switch off for this session');
        }
        const tip = h.target + (h.jump ? ' via ' + h.jump : '') +
          (h.description ? ' — ' + h.description : '');
        return '<div class="grow rhost' + cls + '" title="' + esc(tip) + '">' +
          '<span class="rstate' + (h.approved ? ' ok' : '') + '">' + esc(state) + '</span>' +
          '<span class="gpath">' + esc(h.name) + '<span class="greason">' + esc(h.target +
            (h.jump ? ' via ' + h.jump : '')) + '</span></span>' + acts + '</div>' +
          (h.problems.length ? '<div class="rprob">' + h.problems.map(esc).join('<br>') + '</div>' : '');
      }).join('');
    el.querySelectorAll('[data-ra]').forEach(b => b.addEventListener('click', () => {
      if (b.dataset.ra === 'approve' && !confirm(
          'Approve ' + b.dataset.n + ' for this session?\nThe agent will run commands there ' +
          'without asking again, outside the local sandbox.')) return;
      remoteAction({action: b.dataset.ra, name: b.dataset.n});
    }));
  } catch (e) { el.textContent = 'failed: ' + e; }
}
document.getElementById('d-remote').addEventListener('click', (e) => {
  e.preventDefault(); e.stopPropagation(); loadRemote();
});
document.getElementById('remotefold').addEventListener('toggle', (e) => {
  if (e.target.open) loadRemote();
});

// USB panel: what is plugged in, what [usb] shares into the sandbox. Sharing
// is the user's own config edit — the panel writes nothing, it shows the text
// to paste (config entry + udev rule) and re-reads the user's files.
const usbOpen = new Set();
let usbCfg = [];
async function loadUsb() {
  const el = document.getElementById('usbbody');
  const cnt = document.getElementById('usbcount');
  let d;
  try { d = await (await fetch('/api/usb')).json(); }
  catch (e) { el.textContent = 'failed: ' + e; return; }
  if (d.error) { el.textContent = d.error; return; }
  const devs = d.devices || [];
  usbCfg = d.configured || [];
  const shared = devs.filter(x => x.shared_as);
  cnt.textContent = d.enabled ? (shared.length + '/' + devs.length) : '';
  const head = d.enabled
    ? '<div class="rwarn">shared devices\' /dev nodes are opened by sandboxed commands</div>'
    : '<div class="rwarn">[usb] off — nothing shared. Pick a device → share… for the config text.</div>';
  const miss = (d.missing || []).map(m => '<div class="grow rhost off"><span class="rstate">absent</span>' +
    '<span class="gpath">' + esc(m.name) + '<span class="greason">' + esc(m.id) +
    (m.serial ? ' #' + esc(m.serial) : '') + ' not connected</span></span></div>').join('');
  el.innerHTML = head + devs.map(x => {
    const state = x.shared_as ? (x.blocked.length ? 'no access' : 'shared') : '—';
    const cls = x.shared_as ? (x.blocked.length ? ' pending' : '') : ' off';
    const label = (x.product || '?') + (x.manufacturer ? ' · ' + x.manufacturer : '');
    return '<div class="grow rhost' + cls + '" title="' + esc(x.id + ' ' + label + ' — bus ' + x.bus + ' dev ' + x.devnum) + '">' +
      '<span class="rstate' + (x.shared_as && !x.blocked.length ? ' ok' : '') + '">' + esc(state) + '</span>' +
      '<span class="gpath">' + esc(x.shared_as || label) + '<span class="greason">' + esc(x.id) + '</span></span>' +
      '<button class="sbtn" data-usb="' + esc(x.sysname) + '">' + (x.shared_as ? 'setup…' : 'share…') + '</button></div>' +
      '<div class="usbbox' + (usbOpen.has(x.sysname) ? '' : ' hidden') + '" data-box="' + esc(x.sysname) + '"></div>';
  }).join('') + miss +
    '<div class="acc-add"><button class="sbtn" id="usbreload" title="Re-read [usb] from your config files">reload [usb] from config</button></div>';
  devs.forEach(x => { if (usbOpen.has(x.sysname)) usbBox(x); });
  el.querySelectorAll('[data-usb]').forEach(b => b.addEventListener('click', () => {
    const sys = b.dataset.usb, box = el.querySelector('[data-box="' + CSS.escape(sys) + '"]');
    if (usbOpen.has(sys)) { usbOpen.delete(sys); box.classList.add('hidden'); return; }
    usbOpen.add(sys); box.classList.remove('hidden');
    usbBox(devs.find(x => x.sysname === sys));
  }));
  document.getElementById('usbreload').addEventListener('click', async () => {
    const r = await (await fetch('/api/usb', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action: 'reload'})})).json();
    row('sys' + (r.ok ? '' : ' error'), null, r.msg || 'failed');
    loadUsb();
  });
}

function usbBox(dev) {
  const box = document.querySelector('#usbbody [data-box="' + CSS.escape(dev.sysname) + '"]');
  if (!box) return;
  const nodes = dev.nodes.map(n => '<div class="usbnode' + (n.shareable && !n.needs_input ? '' : ' off') + '">' +
    (!n.shareable || n.needs_input ? '⛔ ' : (n.readable && n.writable ? '✓ ' : '✗ ')) + esc(n.path) +
    ' <span class="dim">' + esc(n.subsystem) + (!n.shareable ? ' — never shared (raw disk)' :
      n.needs_input ? ' — keys and clicks: shared only with input: true' :
      (n.readable && n.writable ? '' : ' — no rw access for you')) + '</span></div>').join('');
  box.innerHTML =
    '<div class="usbform"><label>name <input data-f="name" value="' + esc(dev.shared_as || '') + '" placeholder="auto"></label>' +
    '<label>description <input data-f="desc" value="' + esc(((usbCfg.find(c => c.name === dev.shared_as) || {}).description) || '') + '" placeholder="what it is, how the agent talks to it"></label>' +
    (dev.serial ? '<label class="usbchk"><input type="checkbox" data-f="serial" checked> this unit only (serial ' + esc(dev.serial) + ')</label>' : '') +
    '</div><div class="usbnodes">' + nodes + '</div><div class="usbsnip">…</div>';
  let t = null;
  const refresh = async () => {
    const v = k => { const i = box.querySelector('[data-f="' + k + '"]'); return i ? (i.type === 'checkbox' ? (i.checked ? '1' : '0') : i.value) : ''; };
    const q = new URLSearchParams({dev: dev.sysname, name: v('name'), desc: v('desc'), serial: v('serial') || '1'});
    const sn = await (await fetch('/api/usb/snippet?' + q)).json();
    const out = box.querySelector('.usbsnip');
    if (sn.error) { out.textContent = sn.error; return; }
    const blk = (title, text) => '<div class="usbstep">' + title + '</div><div class="usbpre"><pre>' + esc(text) +
      '</pre><button class="sbtn usbcp" title="Copy">⧉</button></div>';
    out.innerHTML =
      blk('1. In file <code>' + esc(sn.file) + '</code> — copy and ' + esc(sn.where) + ':', sn.yaml) +
      blk('2. Permissions (once, as root): create <code>' + esc(sn.udev_file) + '</code> with:', sn.udev) +
      blk('then run (or replug the device):', sn.commands) +
      '<div class="usbstep">3. Press <b>reload [usb] from config</b> below. Nodes are looked up per command, so replugging later needs nothing.</div>';
    out.querySelectorAll('.usbcp').forEach(b => b.addEventListener('click', () =>
      copyText(b.previousElementSibling.textContent, b)));
  };
  box.querySelectorAll('input').forEach(i => i.addEventListener('input', () => {
    clearTimeout(t); t = setTimeout(refresh, 250);
  }));
  refresh();
}
document.getElementById('d-usb').addEventListener('click', (e) => {
  e.preventDefault(); e.stopPropagation(); loadUsb();
});
document.getElementById('usbfold').addEventListener('toggle', (e) => {
  if (e.target.open) loadUsb();
});

// Backlog panel: the same store as `agent todo` and /idea. A row is one line;
// clicking it opens the task in the centre column. Nothing destructive is one
// click away — status changes live behind the ⋯ menu, because ✓/✗ sitting in a
// dense list is a mis-click waiting to close someone's task.
const TODO_DONE = ['done', 'rejected'];
let todoOptionsFilled = false;
let todoMeta = {statuses: [], types: []};
let todoDragId = null;

function todoFillOptions(d) {
  if (d.statuses && d.statuses.length) todoMeta = {statuses: d.statuses, types: d.types || []};
  if (todoOptionsFilled || !todoMeta.types.length) return;
  const status = document.getElementById('todostatus');
  todoMeta.statuses.forEach(s => status.add(new Option(s, s)));
  const filter = document.getElementById('todotype');
  const adder = document.getElementById('todonewtype');
  const editorType = document.getElementById('tasktype');
  const editorStatus = document.getElementById('taskstatus');
  todoMeta.types.forEach(t => {
    filter.add(new Option(t, t)); adder.add(new Option(t, t)); editorType.add(new Option(t, t));
  });
  todoMeta.statuses.forEach(s => editorStatus.add(new Option(s, s)));
  adder.value = 'idea';
  todoOptionsFilled = true;
}

function todoRow(item) {
  const done = TODO_DONE.indexOf(item.status) >= 0;
  const tags = (item.tags || []).length ? ' [' + item.tags.join(',') + ']' : '';
  // Agent-filed items stay visually distinct: a proposal the agent wrote is not
  // the same thing as work the user asked for.
  const src = item.source === 'agent' ? '<span class="tsrc" title="Filed by the agent">🤖</span>' : '';
  return '<div class="trow' + (done ? ' tdone' : '') + '" draggable="true" data-id="' + esc(item.id) + '">' +
    '<span class="tgrip" title="Drag to reorder">⠿</span>' +
    '<span class="tpri tp' + (item.priority || 3) + '" title="Priority">P' + (item.priority || 3) + '</span>' +
    '<span class="tstatus">' + esc(item.status) + '</span>' + src +
    '<span class="ttitle" title="' + esc(item.type) + ' — click to open">' + esc(item.title) + esc(tags) + '</span>' +
    '<button class="sbtn tmore" data-more="' + esc(item.id) + '" title="More…">⋯</button>' +
    '</div>';
}

function todoCloseMenus() {
  document.querySelectorAll('.tmenu').forEach(m => m.remove());
}

function todoMenu(button, id, status) {
  todoCloseMenus();
  const done = TODO_DONE.indexOf(status) >= 0;
  const items = done
    ? [['raw', 'Reopen']]
    : [['done', 'Mark done'], ['rejected', 'Reject']];
  const menu = document.createElement('div');
  menu.className = 'tmenu';
  items.forEach(([value, label]) => {
    const entry = document.createElement('button');
    entry.className = 'tmenu-item';
    entry.textContent = label;
    entry.addEventListener('click', (e) => {
      e.stopPropagation();
      todoCloseMenus();
      todoAction({action: 'status', id, status: value});
    });
    menu.appendChild(entry);
  });
  const edit = document.createElement('button');
  edit.className = 'tmenu-item';
  edit.textContent = 'Edit…';
  edit.addEventListener('click', (e) => { e.stopPropagation(); todoCloseMenus(); openTask(id); });
  menu.appendChild(edit);
  button.parentElement.appendChild(menu);   // .trow is position:relative
  // The drawer scrolls: a menu opened on one of the last rows would drop below
  // the panel and be clipped. Flip it above the row instead.
  const panel = button.closest('.aside-inner');
  if (panel && menu.getBoundingClientRect().bottom >
               panel.getBoundingClientRect().bottom) menu.classList.add('up');
}

document.addEventListener('click', (e) => {
  if (!e.target.closest('.tmenu') && !e.target.closest('.tmore')) todoCloseMenus();
});

async function loadTodos() {
  const el = document.getElementById('todobody');
  el.textContent = '…';
  const status = document.getElementById('todostatus').value;
  const type = document.getElementById('todotype').value;
  try {
    const q = new URLSearchParams();
    if (status) q.set('status', status);
    if (type) q.set('type', type);
    const d = await (await fetch('/api/todos?' + q.toString())).json();
    todoFillOptions(d);
    document.getElementById('todocount').textContent =
      d.error ? '!' : (d.open || 0) + '/' + (d.total || 0);
    if (d.error) { el.textContent = d.error; return; }
    let items = d.items || [];
    // The default view is "open": a backlog whose first screen is finished
    // work is one nobody reads.
    if (!status) items = items.filter(i => TODO_DONE.indexOf(i.status) < 0);
    const byId = {};
    items.forEach(i => { byId[i.id] = i; });
    el.innerHTML = items.map(todoRow).join('') ||
      '<div class="trow">' + (status || type ? 'nothing matches' : 'backlog empty') + '</div>';
    el.querySelectorAll('[data-more]').forEach(b => b.addEventListener('click', (e) => {
      e.stopPropagation();
      const id = b.dataset.more;
      todoMenu(b, id, (byId[id] || {}).status || 'raw');
    }));
    el.querySelectorAll('.trow[data-id]').forEach(r => {
      r.addEventListener('click', () => openTask(r.dataset.id));
      todoBindDrag(r);
    });
  } catch (e) { el.textContent = 'failed: ' + e; }
}

// Reordering. The drop is sent as the two items it landed between, never as an
// index: an index means whatever the client had on screen, and a filtered or
// stale list turns it into a move nobody asked for.
function todoBindDrag(row) {
  row.addEventListener('dragstart', (e) => {
    todoDragId = row.dataset.id;
    row.classList.add('tdragging');
    e.dataTransfer.effectAllowed = 'move';
    // Firefox refuses to start a drag without payload.
    try { e.dataTransfer.setData('text/plain', row.dataset.id); } catch (_) {}
  });
  row.addEventListener('dragend', () => {
    todoDragId = null;
    document.querySelectorAll('.tdragging, .tdropbefore, .tdropafter')
      .forEach(n => n.classList.remove('tdragging', 'tdropbefore', 'tdropafter'));
  });
  row.addEventListener('dragover', (e) => {
    if (!todoDragId || todoDragId === row.dataset.id) return;
    e.preventDefault();
    const box = row.getBoundingClientRect();
    const above = (e.clientY - box.top) < box.height / 2;
    row.classList.toggle('tdropbefore', above);
    row.classList.toggle('tdropafter', !above);
  });
  row.addEventListener('dragleave', () => {
    row.classList.remove('tdropbefore', 'tdropafter');
  });
  row.addEventListener('drop', (e) => {
    e.preventDefault();
    e.stopPropagation();
    const target = row.dataset.id;
    const above = row.classList.contains('tdropbefore');
    row.classList.remove('tdropbefore', 'tdropafter');
    if (!todoDragId || todoDragId === target) return;
    todoAction(above
      ? {action: 'reorder', id: todoDragId, before: target}
      : {action: 'reorder', id: todoDragId, after: target});
  });
}

async function todoAction(payload) {
  try {
    const r = await (await fetch('/api/todo', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    })).json();
    if (!r.ok) row('sys error', null, 'backlog: ' + (r.msg || 'failed'));
    else if (payload.action === 'status') row('sys', null, 'backlog: ' + (r.msg || 'updated'));
    return r;
  } catch (e) {
    row('sys error', null, 'backlog change failed: ' + e);
    return {ok: false};
  } finally {
    loadTodos();
  }
}

// Task editor in the centre column. Chat and task management are different
// activities; the transcript stays where it is and comes back untouched.
let taskCurrentId = null;

// The centre column shows one view at a time, and chat is the one that is
// always there — every other view is a takeover that hands it back. The
// header chip names the current view, because the drawers can be closed and
// then nothing else on screen says what you are looking at.
const VIEW_PANES = {task: 'taskpane', memory: 'mempane', setup: 'setuppane', units: 'unitpane'};
const VIEW_LABELS = {task: '✎ task', memory: '🧠 memory', setup: '🧩 model setup', units: '🧬 units'};
let currentView = 'chat';

function showView(name, label) {
  currentView = name;
  if (name !== 'units' && typeof setUrlUnit === 'function') setUrlUnit(null, false);
  Object.entries(VIEW_PANES).forEach(([view, id]) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle('hidden', view !== name);
  });
  const onChat = name === 'chat';
  document.getElementById('log').classList.toggle('hidden', !onChat);
  document.getElementById('inputrow').classList.toggle('hidden', !onChat);
  const jump = document.getElementById('jumpdown');
  if (!onChat && jump) jump.classList.add('hidden');
  const chip = document.getElementById('viewchip');
  if (chip) {
    chip.style.display = onChat ? 'none' : '';
    chip.textContent = label || VIEW_LABELS[name] || name;
  }
}

function showTaskPane(on) {
  showView(on ? 'task' : 'chat',
           on && taskCurrentId ? '✎ ' + taskCurrentId : null);
}

async function openTask(id) {
  try {
    const d = await (await fetch('/api/todo?id=' + encodeURIComponent(id))).json();
    if (d.error) { row('sys error', null, 'backlog: ' + d.error); return; }
    todoFillOptions(d);
    const item = d.item;
    taskCurrentId = item.id;
    document.getElementById('taskid').textContent = item.id;
    document.getElementById('tasktitle').value = item.title || '';
    document.getElementById('taskbody').value = item.body || '';
    document.getElementById('tasktype').value = item.type || 'idea';
    document.getElementById('taskstatus').value = item.status || 'raw';
    document.getElementById('taskpri').value = String(item.priority || 3);
    document.getElementById('tasktags').value = (item.tags || []).join(', ');
    document.getElementById('taskinfo').textContent =
      'filed by ' + (item.source || '?') + (item.plan_ref ? ' · plan ' + item.plan_ref : '');
    document.getElementById('tasksaved').textContent = '';
    showTaskPane(true);
    document.getElementById('tasktitle').focus();
  } catch (e) { row('sys error', null, 'could not open task: ' + e); }
}

async function saveTask() {
  if (!taskCurrentId) return;
  const r = await todoAction({
    action: 'update',
    id: taskCurrentId,
    title: document.getElementById('tasktitle').value,
    body: document.getElementById('taskbody').value,
    type: document.getElementById('tasktype').value,
    status: document.getElementById('taskstatus').value,
    priority: parseInt(document.getElementById('taskpri').value, 10),
    tags: document.getElementById('tasktags').value,
  });
  document.getElementById('tasksaved').textContent = r.ok ? 'saved' : 'not saved';
}

document.getElementById('tasksave').addEventListener('click', saveTask);
document.getElementById('taskback').addEventListener('click', () => {
  taskCurrentId = null;
  showTaskPane(false);
});
document.getElementById('taskpane').addEventListener('keydown', (e) => {
  if (e.key === 'Escape') document.getElementById('taskback').click();
  // Ctrl/Cmd+Enter saves, matching the message box.
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) saveTask();
});

document.getElementById('todoadd').addEventListener('click', () => {
  const input = document.getElementById('todotitle');
  const title = input.value.trim();
  if (!title) return;
  input.value = '';
  todoAction({action: 'add', title,
              type: document.getElementById('todonewtype').value || 'idea',
              priority: parseInt(document.getElementById('todopri').value, 10)})
    .then(r => { if (r && r.id) openTask(r.id); });    // straight into the description
});
document.getElementById('todotitle').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') document.getElementById('todoadd').click();
});
document.getElementById('todostatus').addEventListener('change', loadTodos);
document.getElementById('todotype').addEventListener('change', loadTodos);
document.getElementById('d-todo').addEventListener('click', (e) => {
  e.preventDefault(); e.stopPropagation(); loadTodos();
});
document.getElementById('todofold').addEventListener('toggle', (e) => {
  if (e.target.open) loadTodos();
});
document.getElementById('accessfold').addEventListener('toggle', (e) => {
  if (e.target.open) loadGrants();
});
document.getElementById('planfold').addEventListener('toggle', (e) => {
  if (e.target.open) loadPlan();
});
document.getElementById('workdir').addEventListener('click', () => {
  toggleDrawer('left', 'lefttoggle', true);
  const fold = document.getElementById('accessfold');
  if (fold && !fold.open) fold.open = true;   // fires toggle → loadGrants
  else loadGrants();
});
document.getElementById('lefttoggle').addEventListener('click', () => {
  // Refresh the sections (and their count chips) when the panel opens,
  // rather than waiting for each fold's toggle.
  if (toggleDrawer('left', 'lefttoggle')) loadDrawer('left');
});
document.getElementById('session').addEventListener('click', () => {
  toggleDrawer('left', 'lefttoggle', true);
  const fold = document.getElementById('sessfold');
  if (fold && !fold.open) fold.open = true;   // fires toggle → loadSessions
  else loadSessions();
});
document.getElementById('righttoggle').addEventListener('click', () => {
  if (toggleDrawer('right', 'righttoggle')) loadDrawer('right');
});
document.getElementById('model').addEventListener('click', () => openDetails(loadModels, 'modelsfold'));
document.getElementById('tokenwrap').addEventListener('click', () => openDetails(loadContext, 'ctxfold'));
document.getElementById('iostats').addEventListener('click', () => openDetails(loadStats, 'statsfold'));
// Background jobs: header chip (⚙N, hidden when idle) polled every 5s;
// details-panel section lists jobs with per-job kill.
// Full commit message as a literal-text node: every field goes through
// textContent, so a message containing <script>/<img onerror> is displayed,
// never parsed as markup. esc() only covers &,<,> anyway, so keeping the DOM
// build text-only is the load-bearing part of the injection guard.
function gitMsgEl(c) {
  const pre = document.createElement('div');
  pre.className = 'gitmsg';
  const head = c.subject || '';
  const body = (c.body || '').trim();
  pre.textContent = body ? head + '\n\n' + body : head;
  return pre;
}

// One row per `git log --graph` line, in git's own order — every commit is
// visible at once (no collapsed nesting), the ASCII lane prefix is rendered
// verbatim so branch/merge structure lines up, and the full message is
// revealed on click. `prefix` keeps its trailing spaces: they are the column
// padding that keeps subjects aligned.
function gitRowEl(row, byHash) {
  const node = document.createElement('div');
  node.className = 'gitnode';
  const g = document.createElement('span');
  g.className = 'gitgraph';
  g.textContent = row.prefix || '';
  node.appendChild(g);
  if (!row.hash) { node.classList.add('gitedge'); return node; }
  const c = byHash[row.hash] || row;
  const rowEl = document.createElement('span');
  rowEl.className = 'gitrow';
  const sha = document.createElement('span');
  sha.className = 'gitsha';
  sha.textContent = c.short || (c.hash || '').slice(0, 8);
  const subj = document.createElement('span');
  subj.className = 'gitsubj';
  subj.textContent = c.subject || '';
  const meta = document.createElement('span');
  meta.className = 'gitmeta';
  meta.textContent = (c.author || '') + ' · ' + String(c.adate || '').slice(0, 10);
  rowEl.append(sha, subj, meta);
  node.appendChild(rowEl);
  const full = document.createElement('div');
  full.className = 'gitfull';
  full.hidden = true;
  full.appendChild(gitMsgEl(c));
  node.appendChild(full);
  node.addEventListener('click', () => { full.hidden = !full.hidden; });
  return node;
}

function renderGitTree(el, rows, commits) {
  const byHash = {};
  (commits || []).forEach(c => { byHash[c.hash] = c; });
  if (!rows || !rows.length) {
    rows = (commits || []).map(c => ({ prefix: '* ', hash: c.hash }));
  }
  if (!rows.length) return false;
  rows.forEach(r => el.appendChild(gitRowEl(r, byHash)));
  return true;
}

async function loadGitLog(subArg) {
  const el = document.getElementById('gitbody');
  const wrap = document.getElementById('gitsubwrap');
  const sel = document.getElementById('gitsub');
  try {
    if (!foldShown('gitfold')) return;
    const sub = (subArg !== undefined) ? subArg : (sel ? sel.value : '');
    const d = await (await fetch('/api/gitlog' + (sub ? '?sub=' + encodeURIComponent(sub) : ''))).json();
    const subs = d.submodules || [];
    if (wrap && sel && subs.length) {
      if (sel.options.length !== subs.length + 1) {
        sel.textContent = '';
        const root = document.createElement('option');
        root.value = ''; root.textContent = 'superproject';
        sel.appendChild(root);
        subs.forEach(s => {
          const o = document.createElement('option');
          o.value = s.path; o.textContent = s.path;
          sel.appendChild(o);
        });
      }
      sel.value = d.sub || '';
      wrap.hidden = false;
    } else if (wrap) { wrap.hidden = true; }
    el.textContent = '';
      if (d.error) { el.textContent = 'git log failed: ' + d.error; return; }
      const commits = d.commits || [];
      if (!renderGitTree(el, d.graph_rows || [], commits)) {
        el.textContent = 'no commits';
      }
  } catch (e) { if (el) el.textContent = 'failed: ' + e; }
}

async function loadBg() {
  const el = document.getElementById('bgbody');
  try {
    const d = await (await fetch('/api/background')).json();
    const jobs = d.jobs || [];
    const chip = document.getElementById('bgchip');
    chip.textContent = '⚙' + jobs.length;
    chip.style.display = jobs.length ? '' : 'none';
    if (!foldShown('bgfold')) return;
    if (!jobs.length) { el.textContent = 'none running'; return; }
    el.innerHTML = jobs.map(j =>
      '<div class="grow"><span class="gpath">[' + j.id + '] ' + esc(j.kind) + ' · ' +
      esc(j.label) + ' · ' + Math.round(j.age) + 's</span>' +
      (j.killable
        ? ' <button class="sbtn" data-bgkill="' + j.id + '" title="Cancel this job">✕</button>'
        : ' <span title="Not cancellable">·</span>') +
      '</div>').join('');
    el.querySelectorAll('[data-bgkill]').forEach(b => b.addEventListener('click', async () => {
      const r = await (await fetch('/api/background', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id: +b.dataset.bgkill}),
      })).json();
      row('sys' + (r.ok ? '' : ' error'), null,
          r.ok ? '⚙ background job ' + b.dataset.bgkill + ' cancelled' : (r.msg || 'kill failed'));
      loadBg();
    }));
  } catch (e) { if (el) el.textContent = 'failed: ' + e; }
}
setInterval(loadBg, 5000);
// Live model activity (running/completed counts) only matters while the
// Details drawer is open — no point polling into a hidden panel.
setInterval(() => {
  if (foldShown('modelsfold')) loadModels(true);
}, 2000);
document.getElementById('bgchip').addEventListener('click', () => openDetails(loadBg, 'bgfold'));
// Compacting rewrites the history the running turn is reading from, so it
// waits for the turn to finish rather than racing it.
document.getElementById('compact').addEventListener('click', async () => {
  const btn = document.getElementById('compact');
  if (busyFlag) {
    row('sys', null, 'compact waits for the running turn — stop it first, or try again when it ends');
    return;
  }
  btn.disabled = true;
  btn.textContent = '⇘ compacting…';
  try {
    await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: '/compact'}),
    });
  } catch (e) {
    row('sys error', null, 'compact failed to send: ' + e);
  } finally {
    btn.disabled = false;
    btn.textContent = '⇘ compact';
  }
});
wireRefresh('d-bg', loadBg);
wireRefresh('d-git', loadGitLog);
(function () {
  const sel = document.getElementById('gitsub');
  if (sel) sel.addEventListener('change', () => loadGitLog(sel.value));
})();
wireRefresh('d-plan', loadPlan);
wireRefresh('d-trig', loadTriggers);
wireRefresh('d-models', loadModels);
wireRefresh('d-stats', loadStats);
wireRefresh('d-mc', loadModelCalls);
wireRefresh('d-ctx', loadContext);
wireRefresh('d-mem', loadMemory);
// The freshness scan walks the whole project, so it stays a deliberate click
// rather than something every panel refresh pays for.
(() => {
  const b = document.getElementById('memdeep');
  if (b) b.addEventListener('click', () => loadMemory(true));
  const o = document.getElementById('memopen');
  if (o) o.addEventListener('click', () => openMemoryView());
})();
// Load a right-drawer panel when its fold is opened — including the restore
// at startup, which fires toggle for every fold that comes back open.
[['modelsfold', loadModels], ['statsfold', loadStats], ['mcfold', loadModelCalls],
 ['ctxfold', loadContext], ['memfold', loadMemory],
 ['bgfold', loadBg], ['gitfold', loadGitLog]].forEach(([id, loader]) => {
  const f = document.getElementById(id);
  if (f) f.addEventListener('toggle', () => { if (f.open) loader(); });
});

// Chat width: centered (readable) / wide / full page. Persisted locally.
// Multi-column views may later reuse the freed side space via the drawers.
const LAYOUTS = ['center', 'wide', 'full'];
function setLayout(l) {
  document.body.dataset.layout = l;
  document.getElementById('layout').textContent = l;
  try { localStorage.setItem('oc-layout', l); } catch (e) {}
}
document.getElementById('layout').addEventListener('click', () => {
  const cur = document.body.dataset.layout;
  setLayout(LAYOUTS[(LAYOUTS.indexOf(cur) + 1) % LAYOUTS.length]);
});
try { setLayout(localStorage.getItem('oc-layout') || 'center'); } catch (e) {}

// Desktop notifications, off until asked for. The click is the user gesture
// browsers require for requestPermission, so the prompt only ever appears
// because someone pressed the button.
document.getElementById('notifytoggle').addEventListener('click', async () => {
  if (!('Notification' in window)) {
    row('sys error', null, 'this browser has no notification support');
    return;
  }
  if (notifyEnabled()) {                       // on → mute
    try { localStorage.setItem('oc-notify', '0'); } catch (e) {}
    renderNotifyBtn();
    return;
  }
  if (Notification.permission === 'denied') {
    row('sys', null, 'notifications are blocked for this site — allow them in ' +
        'the browser, then press 🔕 again');
    return;
  }
  let perm = Notification.permission;
  if (perm !== 'granted') { try { perm = await Notification.requestPermission(); } catch (e) {} }
  if (perm !== 'granted') { renderNotifyBtn(); return; }
  try { localStorage.setItem('oc-notify', '1'); } catch (e) {}
  renderNotifyBtn();
  row('sys', null, '🔔 notifications on — you will be told when the agent needs ' +
      'an answer or finishes a turn');
});
renderNotifyBtn();
renderFavicon();

// Theme cycling, persisted locally. Dark is the default.
const THEMES = ['dark', 'light', 'solarized-dark', 'solarized-light'];
const THEME_ICON = {dark: '◐', light: '☀', 'solarized-dark': '🌘', 'solarized-light': '🌕'};
function setTheme(t) {
  if (!THEMES.includes(t)) t = 'dark';
  document.body.dataset.theme = t;   // no CSS rule for "dark" — falls through to :root defaults
  document.getElementById('themetoggle').textContent = THEME_ICON[t];
  document.getElementById('themetoggle').title = 'Theme: ' + t + ' (click to cycle)';
  try { localStorage.setItem('oc-theme', t); } catch (e) {}
}
document.getElementById('themetoggle').addEventListener('click', () => {
  const cur = localStorage.getItem('oc-theme') || 'dark';
  setTheme(THEMES[(THEMES.indexOf(cur) + 1) % THEMES.length]);
});
try {
  const saved = localStorage.getItem('oc-theme');
  const systemLight = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
  setTheme(saved || (systemLight ? 'light' : 'dark'));
} catch (e) { setTheme('dark'); }

// ── Session privacy mode ───────────────────────────────────────────────────
// Four modes decide what a session may leave behind; the single gate is
// agent/security/vault.py (see docs/PRIVACY_MODES.md):
//   standard  — everything on disk, any endpoint
//   incognito — nothing on disk
//   private   — nothing on disk, and only local LLM endpoints
//   vault     — everything on disk, encrypted at rest
// "Is this being recorded?" must be answerable without opening a panel, so the
// chip states the mode and body[data-mode] tints the header and composer: an
// off-the-record session should not look like a normal one.
// One control, not two: the chip is both the indicator and the button, and its
// menu leads with "New incognito session" — a separate 🕶 shortcut next to it
// only duplicated that item.
const PRIV_MODES = {
  standard:  {icon: '▪',  label: 'standard',
              hint: 'everything is written to disk (session, Q/A log, notes, memory)'},
  incognito: {icon: '🕶', label: 'incognito',
              hint: 'off the record — nothing is written to disk'},
  private:   {icon: '🛡', label: 'private',
              hint: 'off the record, and every LLM endpoint must be local'},
  vault:     {icon: '🔐', label: 'vault',
              hint: 'written to disk, encrypted at rest'},
};
let sessionMode = 'standard';
let vaultLocked = false;

function setSessionMode(mode, locked) {
  sessionMode = PRIV_MODES[mode] ? mode : 'standard';
  vaultLocked = !!locked;
  const m = PRIV_MODES[sessionMode];
  document.body.dataset.mode = sessionMode;
  const chip = document.getElementById('privchip');
  chip.textContent = m.icon + ' ' + m.label + (vaultLocked ? ' (locked)' : '') + ' ▾';
  chip.title = 'session mode: ' + m.label + ' — ' + m.hint +
               (vaultLocked ? '\nvault is LOCKED: nothing persists until it is ' +
                              'unlocked from the terminal' : '') +
               '\nclick for off-the-record options';
}

function closePrivMenu() {
  const old = document.getElementById('privmenu');
  if (old) old.remove();
  document.getElementById('privchip').setAttribute('aria-expanded', 'false');
}

// Slash commands the browser already supports, sent the same way typing them
// would — one code path for the toggles instead of a second API.
function sendSlash(cmd) {
  fetch('/api/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: cmd}),
  }).catch(e => row('sys error', null, 'command failed: ' + e));
}

function togglePrivMenu() {
  const chip = document.getElementById('privchip');
  if (document.getElementById('privmenu')) { closePrivMenu(); return; }

  const acts = [
    ['new-incognito', '🕶', 'New incognito session'],
    ['new-private', '🛡', 'New private session'],
  ];
  if (sessionMode !== 'standard') acts.push(['new-standard', '▪', 'New standard session']);
  // Switching the live session is the weaker promise: what earlier turns
  // already wrote stays written. Offered, but below the fresh-session options.
  if (sessionMode === 'incognito')
    acts.push(['toggle-incognito', '⇄', 'Back to standard (this session)']);
  else if (sessionMode === 'private')
    acts.push(['toggle-private', '⇄', 'Back to standard (this session)']);
  else if (sessionMode === 'standard')
    acts.push(['toggle-incognito', '⇄', 'This session → incognito']);
  if (sessionMode === 'vault' && !vaultLocked)
    acts.push(['vault-lock', '🔒', 'Lock the vault']);

  const menu = document.createElement('div');
  menu.className = 'sess-menu priv-menu';
  menu.id = 'privmenu';
  menu.setAttribute('role', 'menu');
  menu.innerHTML = acts.map(([act, icon, label]) =>
    '<button role="menuitem" data-act="' + act + '"><span class="mi">' + icon +
    '</span>' + esc(label) + '</button>').join('');
  document.getElementById('header').appendChild(menu);
  const r = chip.getBoundingClientRect();
  const hr = document.getElementById('header').getBoundingClientRect();
  menu.style.left = Math.max(4, r.left - hr.left) + 'px';
  menu.style.top = (r.bottom - hr.top + 4) + 'px';
  chip.setAttribute('aria-expanded', 'true');

  menu.querySelectorAll('button').forEach(b => b.addEventListener('click', (ev) => {
    ev.stopPropagation();
    const act = b.dataset.act;
    closePrivMenu();
    if (act === 'new-incognito') sessionAction({action: 'new', mode: 'incognito'});
    else if (act === 'new-private') sessionAction({action: 'new', mode: 'private'});
    else if (act === 'new-standard') sessionAction({action: 'new', mode: 'standard'});
    else if (act === 'toggle-incognito') sendSlash('/incognito');
    else if (act === 'toggle-private') sendSlash('/private');
    else if (act === 'vault-lock') sendSlash('/vault lock');
  }));
  const first = menu.querySelector('button');
  if (first) first.focus();
}

document.getElementById('privchip').addEventListener('click', (ev) => {
  ev.stopPropagation();
  togglePrivMenu();
});
document.addEventListener('click', (ev) => {
  if (document.getElementById('privmenu') && !ev.target.closest('#privmenu, #privchip'))
    closePrivMenu();
});
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && document.getElementById('privmenu')) {
    closePrivMenu();
    ev.stopPropagation();
  }
}, true);
setSessionMode('standard', false);

// Work mode (model-mode) for the session: private = own hardware only, cloud /
// paid-cloud = third-party endpoints. Empty and flashing until picked in this
// session (a new or switched session asks again); until then the configured
// default mode is in force. Same /api/model {action:'mode'} as /mode.
let modePickState = null;
const MODE_PICK_ICON = {'private': '🔒', 'cloud': '☁', 'paid-cloud': '💳'};
function renderModePick() {
  const sel = document.getElementById('modepick');
  if (!sel) return;
  const st = modePickState;
  if (!st) { sel.style.display = 'none'; return; }
  sel.style.display = '';
  const known = (st.choices || []).some(c => c.mode === st.mode);
  let h = '';
  if (!st.chosen) h += '<option value="" selected disabled>⚠ pick work mode…</option>';
  for (const c of st.choices || []) {
    const on = st.chosen && c.mode === st.mode;
    h += '<option value="' + esc(c.mode) + '"' + (on ? ' selected' : '') + '>' +
      esc((MODE_PICK_ICON[c.mode] || '') + ' ' + c.mode + (c.first ? ' → ' + c.first : ' (no model)')) +
      '</option>';
  }
  if (st.chosen && !known)
    h += '<option value="" selected disabled>' + esc(st.mode) + ' (/mode)</option>';
  sel.innerHTML = h;
  sel.classList.toggle('unset', !st.chosen);
  sel.title = st.chosen
    ? 'Work mode: ' + st.mode + ' — change any time (/mode for all modes)'
    : 'Work mode not picked for this session — until you pick, the configured default (' +
      st.mode + ') is in force';
}
document.getElementById('modepick').addEventListener('change', async (ev) => {
  const v = ev.target.value;
  if (v) await modelAction({action: 'mode', mode: v});
  renderModePick();   // a refused switch must not leave the new value showing
});

// Simple model choice (core/simple_select.py): where · model · effort, the
// codex/Claude Code-style three knobs. Writes /mode, /effort and /think
// underneath; "advanced…" opens the full models panel.
let simpleState = null;
const SIMPLE_HINT = {
  where: {auto: 'startup profile', local: 'this machine + LAN only', cloud: 'cloud endpoints only'},
  model: {auto: 'pick per turn from the prompt', fast: 'weakest live model',
          balanced: 'middle of the ladder', strong: 'strongest live model'},
  effort: {off: 'no thinking', low: 'brief thinking', medium: 'default thinking',
           high: 'more thinking', xhigh: 'maximum thinking'},
};
function renderSimpleChip() {
  const b = document.getElementById('simplechip');
  if (!b) return;
  if (!simpleState) { b.style.display = 'none'; return; }
  b.style.display = '';
  b.textContent = (simpleState.label || '') + ' ▾';
  const raw = simpleState.raw || {};
  b.title = 'where · model · effort — click to change\n' +
    'mode=' + raw.mode + '  auto_tier=' + raw.auto_tier + '  think=' + raw.think +
    '  active=' + raw.active_model + (raw.pinned ? ' (pinned)' : '');
}
function closeSimpleMenu() {
  const m = document.getElementById('simplemenu');
  if (m) m.remove();
  document.getElementById('simplechip').setAttribute('aria-expanded', 'false');
}
async function simpleSet(key, val) {
  await modelAction({action: 'simple', [key]: val});
}
function toggleSimpleMenu() {
  const chip = document.getElementById('simplechip');
  if (document.getElementById('simplemenu')) { closeSimpleMenu(); return; }
  if (!simpleState) return;
  const menu = document.createElement('div');
  menu.className = 'sess-menu simple-menu';
  menu.id = 'simplemenu';
  menu.setAttribute('role', 'menu');
  let h = '';
  for (const key of ['where', 'model', 'effort']) {
    h += '<div class="sm-row"><span class="sm-key">' + key + '</span>';
    for (const v of (simpleState.choices || {})[key] || []) {
      h += '<button role="menuitemradio" data-k="' + key + '" data-v="' + esc(v) + '"' +
        ' aria-checked="' + (simpleState[key] === v) + '"' +
        ' class="sm-opt' + (simpleState[key] === v ? ' on' : '') + '"' +
        ' title="' + esc((SIMPLE_HINT[key] || {})[v] || '') + '">' + esc(v) + '</button>';
    }
    if (simpleState[key] === 'custom' || simpleState[key] === 'default')
      h += '<span class="sm-custom">(' + esc(simpleState[key]) + ')</span>';
    h += '</div>';
  }
  h += '<button role="menuitem" class="sm-adv" data-adv="1">advanced… (roles, pins, modes)</button>';
  menu.innerHTML = h;
  document.getElementById('header').appendChild(menu);
  const r = chip.getBoundingClientRect();
  const hr = document.getElementById('header').getBoundingClientRect();
  menu.style.left = Math.max(4, Math.min(r.left - hr.left, window.innerWidth - 340)) + 'px';
  menu.style.top = (r.bottom - hr.top + 4) + 'px';
  chip.setAttribute('aria-expanded', 'true');
  menu.querySelectorAll('button').forEach(b => b.addEventListener('click', async (ev) => {
    ev.stopPropagation();
    if (b.dataset.adv) { closeSimpleMenu(); openDetails(loadModels, 'modelsfold'); return; }
    closeSimpleMenu();
    await simpleSet(b.dataset.k, b.dataset.v);
  }));
  const first = menu.querySelector('button.on') || menu.querySelector('button');
  if (first) first.focus();
}
document.getElementById('simplechip').addEventListener('click', (ev) => {
  ev.stopPropagation();
  toggleSimpleMenu();
});
document.addEventListener('click', (ev) => {
  if (document.getElementById('simplemenu') && !ev.target.closest('#simplemenu, #simplechip'))
    closeSimpleMenu();
});
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && document.getElementById('simplemenu')) {
    closeSimpleMenu();
    ev.stopPropagation();
  }
}, true);

// Sessions list (left drawer) — loads lazily when the fold is opened.
// Per-item actions: resume/switch, rename (inline), auto-name (LLM), hide.
let showHidden = false;
document.getElementById('sessnew').addEventListener('click', () =>
  sessionAction({action: 'new'}));
document.getElementById('sesscopyid').addEventListener('click', (e) => {
  if (!currentSessionId) { row('sys', null, 'no session id yet'); return; }
  copyText(currentSessionId, e.currentTarget);
});
async function sessionAction(payload) {
  try {
    const r = await (await fetch('/api/session', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    })).json();
    row('sys' + (r.ok ? '' : ' error'), null, r.msg || (r.ok ? 'ok' : 'failed'));
    // A turn against a dead endpoint can stay "in progress" forever, and then
    // every session action refuses. Offer the way out instead of leaving the
    // ＋ new button looking broken.
    if (!r.ok && r.busy && !payload.force) showForceSession(payload);
  } catch (e) {
    row('sys error', null, 'session action failed: ' + e);
  }
  loadSessions();
}

function clearForceSession() {
  const old = document.getElementById('forcebox');
  if (old) old.remove();
}

function showForceSession(payload) {
  clearForceSession();
  const box = document.createElement('div');
  box.id = 'forcebox';
  box.className = 'retrybox';
  box.innerHTML =
    '<span class="retry-msg">⚠ a turn is still running — kill it to ' +
    (payload.action === 'new' ? 'start a new session' : 'switch') + '?</span>' +
    '<button class="sbtn" id="force-go" title="Hard-stop the running turn, then retry">⛔ Kill turn &amp; continue</button>' +
    '<button class="sbtn" id="force-dismiss" title="Leave the turn running">✕</button>';
  const inputrow = document.getElementById('inputrow');
  inputrow.parentElement.insertBefore(box, inputrow);
  document.getElementById('force-go').addEventListener('click', () => {
    clearForceSession();
    sessionAction(Object.assign({}, payload, {force: true}));
  });
  document.getElementById('force-dismiss').addEventListener('click', clearForceSession);
}

// Read-only history preview: click a session item to see its transcript in
// the main pane without switching. Live events are hidden (counted in the
// banner) until "back to live"; ⏵ resume actually switches the agent to it.
let previewing = null;
let missedLive = 0;

function clearPreview() {
  previewing = null;
  missedLive = 0;
  input.placeholder = 'Message… (Enter to send, Shift+Enter for newline, / for commands)';
}

function exitPreview() {
  clearPreview();
  resyncView();
  loadSessions();
}

async function previewSession(id) {
  try {
    const d = await (await fetch('/api/history?id=' + encodeURIComponent(id))).json();
    if (d.error) { row('sys error', null, d.error); return; }
    previewing = id;
    missedLive = 0;
    log.innerHTML = '';
    logTrimmed = 0;   // the view starts over
    turn = null; lastTurn = null; streamEl = null; thinkEl = null; pendingTools = {}; resolvedTools = {};
    const bar = document.createElement('div');
    bar.id = 'previewbar';
    bar.innerHTML = '⏸ history: <b>' + esc(d.name || id) + '</b> (read-only) ' +
      (d.workdir ? '<span class="pb-live">📁 ' + esc(d.workdir) + '</span>' : '') +
      '<span class="pb-live"></span>' +
      '<button class="sbtn" id="pb-switch" title="Make this the active session">⏵ resume</button>' +
      '<button class="sbtn" id="pb-cond" title="Condensed Q/A view">≣ condensed</button>' +
      '<button class="sbtn" id="pb-back">← back to live</button>';
    log.appendChild(bar);
    document.getElementById('pb-switch').addEventListener('click', () =>
      sessionAction({action: 'switch', id}));
    document.getElementById('pb-cond').addEventListener('click', () => condensedView(id));
    document.getElementById('pb-back').addEventListener('click', exitPreview);
    replayTranscript(d.messages);
    log.scrollTop = 0;
    input.placeholder = 'Message this session — switches now, or queues until the running turn ends';
    loadSessions();   // re-render list so the previewed item is marked
  } catch (e) {
    row('sys error', null, 'history load failed: ' + e);
  }
}

// Condensed Q/A view: one row per turn (LLM one-line summaries from the QA
// log), click to expand the full turn inline. Uses the preview mechanism so
// live events are held back until "back to live".
function firstLine(s) {
  s = (s || '').trim();
  const i = s.indexOf('\n');
  return (i < 0 ? s : s.slice(0, i)).slice(0, 160);
}

function renderDiff(text) {
  return esc(text).split('\n').map(line => {
    let cls = 'diff-ctx';
    if (line.startsWith('+') && !line.startsWith('+++')) cls = 'diff-add';
    else if (line.startsWith('-') && !line.startsWith('---')) cls = 'diff-del';
    else if (line.startsWith('@@')) cls = 'diff-hunk';
    return '<div class="' + cls + '">' + (line || ' ') + '</div>';
  }).join('');
}

async function toggleDiff(container, file) {
  const key = 'diff-' + btoa(unescape(encodeURIComponent(file))).replace(/[^a-zA-Z0-9]/g, '');
  let box = container.querySelector('.' + key);
  if (box) { box.style.display = box.style.display === 'none' ? '' : 'none'; return; }
  const copyBtn = document.createElement('button');
  copyBtn.className = 'diffcopy sbtn'; copyBtn.type = 'button'; copyBtn.title = 'Copy diff';
  copyBtn.textContent = '⧉';
  container.appendChild(copyBtn);
  box = document.createElement('div');
  box.className = 'diff-box ' + key;
  box.textContent = 'loading diff…';
  container.appendChild(box);
  try {
    const d = await (await fetch('/api/diff?file=' + encodeURIComponent(file))).json();
    box.innerHTML = d.error ? esc(d.error)
      : (d.diff && d.diff.trim() ? renderDiff(d.diff) : '<i>no diff (file unchanged or untracked)</i>');
  } catch (e) { box.textContent = 'diff failed: ' + e; }
}

async function condensedView(id) {
  try {
    const d = await (await fetch('/api/qa?id=' + encodeURIComponent(id || ''))).json();
    if (d.error) { row('sys error', null, d.error); return; }
    previewing = d.id;
    missedLive = 0;
    log.innerHTML = '';
    logTrimmed = 0;   // the view starts over
    turn = null; lastTurn = null; streamEl = null; thinkEl = null; pendingTools = {}; resolvedTools = {};
    const bar = document.createElement('div');
    bar.id = 'previewbar';
    bar.innerHTML = '≣ condensed: <b>' + esc(d.name || d.id) + '</b> (' +
      d.turns.length + ' turns — click a row to expand)' +
      '<span class="pb-live"></span>' +
      '<button class="sbtn" id="pb-full" title="Full transcript">⏸ full</button>' +
      '<button class="sbtn" id="pb-back">← back to live</button>';
    log.appendChild(bar);
    document.getElementById('pb-full').addEventListener('click', () => previewSession(d.id));
    document.getElementById('pb-back').addEventListener('click', exitPreview);
    if (!d.turns.length)
      row('sys', null, 'no Q/A entries for this session yet — they are captured as turns complete');
    let missing = 0;
    for (const t of d.turns) {
      if (t.q && !t.qs) missing++;
      const el = document.createElement('div');
      el.className = 'cond-turn';
      const meta = [];
      if (t.tools) meta.push(t.tools + ' tools');
      if (t.files && t.files.length) meta.push(t.files.length + ' files');
      if (t.duration >= 1) meta.push(Math.round(t.duration) + 's');
      el.innerHTML =
        '<div class="cond-q">' + esc(firstLine(t.qs || t.q)) + '</div>' +
        '<div class="cond-a">' + esc(firstLine(t.as || t.a) || '…') +
        (meta.length ? ' <span class="cond-meta">· ' + meta.join(' · ') + '</span>' : '') +
        '</div><div class="cond-full" style="display:none"></div>';
      el.addEventListener('click', (ev) => {
        if (ev.target.closest('.cond-full')) return;   // selecting text inside
        const f = el.querySelector('.cond-full');
        if (f.style.display === 'none') {
          if (!f.innerHTML) {
            f.innerHTML = '<div class="cond-fq">' + esc(t.q) + '</div>' +
                          '<div class="md">' + renderMd(t.a || '') + '</div>';
            if (t.files && t.files.length) {
              const fw = document.createElement('div');
              fw.className = 'cond-files';
              fw.innerHTML = 'files: ' + t.files.map(p =>
                '<button class="sbtn diffbtn" data-file="' + esc(p) + '">' + esc(p) + '</button>'
              ).join(' ');
              f.appendChild(fw);
              fw.querySelectorAll('.diffbtn').forEach(b => b.addEventListener('click', (e2) => {
                e2.stopPropagation();
                toggleDiff(fw, b.dataset.file);
              }));
            }
          }
          f.style.display = '';
        } else f.style.display = 'none';
      });
      log.appendChild(el);
    }
    if (missing)
      row('sys', null, missing + ' turn(s) lack summaries — /resummarize fills them in');
    log.scrollTop = 0;
    input.placeholder = 'Message this session — switches now, or queues until the running turn ends';
    loadSessions();
  } catch (e) { row('sys error', null, 'condensed view failed: ' + e); }
}
document.getElementById('condchip').addEventListener('click', () => {
  if (previewing) exitPreview();
  else condensedView('');
});

function startRename(item, id) {
  const nameEl = item.querySelector('.sname');
  const pin = nameEl.querySelector('.spin');
  if (pin) pin.remove();   // the 📌 marker is not part of the name
  const old = nameEl.textContent;
  nameEl.innerHTML = '<input type="text" value="' + esc(old) + '">';
  const inp = nameEl.querySelector('input');
  inp.focus(); inp.select();
  inp.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      const v = inp.value.trim();
      if (v && v !== old) sessionAction({action: 'rename', id, name: v});
      else loadSessions();
    } else if (e.key === 'Escape') loadSessions();
  });
  inp.addEventListener('blur', () => loadSessions());
}

// Sort order for the session list, remembered per browser: which order is
// useful depends on what someone is looking for, and re-picking it on every
// page load would make it not worth having.
function sessSort() {
  const sel = document.getElementById('sesssort');
  return (sel && sel.value) || 'updated';
}

// The per-row action menu. One button opens it; a click anywhere else, Escape
// or a second click closes it. The actions are the same five as before, each
// with the word for what it does — an icon alone made ✎ and ✨ guesswork.
let sessMenuEl = null;

function closeSessionMenu() {
  if (sessMenuEl) { sessMenuEl.remove(); sessMenuEl = null; }
}

function sessionMenu(btn) {
  const item = btn.closest('.sess-item');
  const id = item.dataset.id;
  const wasOpen = sessMenuEl && sessMenuEl.dataset.for === id;
  closeSessionMenu();
  if (wasOpen) return;

  const acts = [];
  if (!btn.dataset.cur) acts.push(['switch', '⏵', 'Resume this session']);
  acts.push(['copyid', '⧉', 'Copy session ID']);
  acts.push(['rename', '✎', 'Rename…']);
  acts.push(['autoname', '✨', 'Auto-name with the model']);
  acts.push(btn.dataset.pinned ? ['unpin', '📍', 'Unpin']
                               : ['pin', '📌', 'Pin to the top']);
  acts.push(btn.dataset.hidden ? ['hide', '👁', 'Show in the list again']
                               : ['hide', '🚫', 'Hide from the list']);
  // Status: user bookkeeping kept on the session, never sent to the model.
  const st = btn.dataset.status || '';
  const rs = btn.dataset.reason || '';
  acts.push(['-']);
  if (st !== 'todo') acts.push(['st:todo', '📝', 'Mark to do']);
  if (st !== 'completed') acts.push(['st:completed', '✅', 'Mark completed']);
  for (const [r, label] of [['model', 'model issue'], ['harness', 'harness issue'], ['other', 'other']])
    if (!(st === 'broken' && rs === r)) acts.push(['st:broken:' + r, '💥', 'Mark broken — ' + label]);
  if (st) acts.push(['st:', '↺', st === 'completed' ? 'Reactivate' : 'Clear status']);

  const menu = document.createElement('div');
  menu.className = 'sess-menu';
  menu.dataset.for = id;
  menu.setAttribute('role', 'menu');
  menu.innerHTML = acts.map(([act, icon, label]) => act === '-'
    ? '<div class="msep" role="separator"></div>'
    : '<button role="menuitem" data-act="' + act + '"><span class="mi">' + icon +
      '</span>' + esc(label) + '</button>').join('');
  item.appendChild(menu);
  sessMenuEl = menu;

  menu.querySelectorAll('button').forEach(b => b.addEventListener('click', (ev) => {
    ev.stopPropagation();
    const act = b.dataset.act;
    closeSessionMenu();
    if (act === 'switch') sessionAction({action: 'switch', id});
    else if (act === 'copyid') copyText(id, btn);
    else if (act === 'rename') startRename(item, id);
    else if (act === 'autoname') {
      btn.textContent = '⏳';
      btn.disabled = true;
      item.classList.add('working');   // pulsing border until the list reloads
      sessionAction({action: 'autoname', id});
    } else if (act === 'hide') {
      sessionAction({action: 'hide', id, hidden: !btn.dataset.hidden});
    } else if (act === 'pin' || act === 'unpin') {
      sessionAction({action: 'pin', id, pinned: act === 'pin'});
    } else if (act.startsWith('st:')) {
      const [, status, reason] = act.split(':');
      sessionAction({action: 'status', id, status, reason: reason || ''});
    }
  }));
  const first = menu.querySelector('button');
  if (first) first.focus();
}

document.addEventListener('click', (ev) => {
  if (sessMenuEl && !ev.target.closest('.sess-menu, .smenu')) closeSessionMenu();
});
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && sessMenuEl) { closeSessionMenu(); ev.stopPropagation(); }
}, true);

async function loadSessions() {
  const el = document.getElementById('sesslist');
  el.textContent = '…';
  try {
    // The filter is a server-side search (name, description, tags, summary,
    // classification — what /resume searches), not a substring match over the
    // thirty names that happened to be loaded.
    const q = (document.getElementById('sessfilter').value || '').trim();
    const d = await (await fetch('/api/sessions?q=' + encodeURIComponent(q) +
                                 '&sort=' + encodeURIComponent(sessSort()))).json();
    const all = d.sessions || [];
    // Keep the header chip / window title in sync with the current session's
    // name after a rename or LLM auto-name (which only reload this list).
    const curSess = all.find(s => s.id === d.current);
    if (curSess) setSessionChip(curSess.id, curSess.name);
    const shown = all.filter(s => showHidden || !s.hidden);
    const hiddenN = all.length - all.filter(s => !s.hidden).length;
    // The number of sessions there are (or that the search found) — not the
    // row cap, which is what counting the loaded rows was reporting.
    const scEl = document.getElementById('sesscount');
    if (scEl) {
      const total = d.total == null ? all.length : d.total;
      scEl.textContent = total || '';
      scEl.title = q ? total + ' session' + (total === 1 ? '' : 's') + ' match “' + q + '”'
                     : total + ' session' + (total === 1 ? '' : 's') + ' saved';
    }
    if (!shown.length) { el.textContent = q ? 'no sessions match “' + q + '”' : 'none saved'; return; }
    el.innerHTML = shown.map(s => {
      const cur = s.id === d.current;
      const when = String(s.updated_at || '').replace('T', ' ').slice(0, 16);
      // Open right now: in this agent (cur) or another one on this project,
      // with how many browser tabs are attached to each.
      const live = s.live || [];
      const liveTip = live.map(l => (l.self ? 'this agent' : 'agent on :' + l.port) +
        ' — ' + l.clients + ' browser' + (l.clients === 1 ? '' : 's')).join('\n');
      const liveBadge = live.length
        ? '<span class="slive" title="open now:\n' + esc(liveTip) + '">● ' +
          live.reduce((n, l) => n + (l.clients || 0), 0) + '</span>'
        : '';
      const lastBadge = s.last
        ? '<span class="slast" title="active when this agent last stopped">↩ last</span>' : '';
      return '<div class="sess-item' + (cur ? ' current' : '') + (s.last ? ' last' : '') +
        (live.length ? ' live' : '') +
        (s.id === previewing ? ' previewed' : '') + '" data-id="' +
        esc(s.id) + '" title="' + esc(s.id) +
        (s.status ? ' — ' + esc(s.status + (s.status_reason ? ' (' + s.status_reason + ')' : '')) : '') +
        ' — click to view history">' +
        '<div class="sname">' + (s.pinned ? '<span class="spin" title="pinned">📌</span>' : '') +
        liveBadge + lastBadge + esc(s.name || s.id) + '</div>' +
        '<div class="smeta">' + esc(when) + ' · ' + (s.messages || 0) + ' msgs' +
        (s.hidden ? ' · hidden' : '') + '</div>' +
        // Why this session matched — a name alone rarely says.
        (q && s.summary ? '<div class="ssum">' + esc(s.summary) + '</div>' : '') +
        // One button, not five: these actions are rare, and a row of small
        // targets next to "resume this session" is a misclick waiting to
        // happen. The menu opens on demand and names what each one does.
        '<div class="sess-acts">' +
        '<button class="sbtn smenu" data-act="menu" data-hidden="' +
        (s.hidden ? '1' : '') + '" data-pinned="' + (s.pinned ? '1' : '') +
        '" data-status="' + esc(s.status || '') + '" data-reason="' + esc(s.status_reason || '') +
        '" data-cur="' + (cur ? '1' : '') +
        '" title="Actions for this session" aria-haspopup="menu">⋯</button>' +
        '</div></div>';
    }).join('') +
    (all.length < (d.total || 0)
      ? '<div class="sess-more count">showing ' + all.length + ' of ' + d.total +
        (q ? ' matches — narrow the search to see the rest' : ' — search to reach older ones') +
        '</div>'
      : '') +
    (hiddenN ? '<div class="sess-more">' + (showHidden ? 'hide' : 'show') +
               ' ' + hiddenN + ' hidden</div>' : '');
    el.querySelectorAll('.sbtn').forEach(b => b.addEventListener('click', (ev) => {
      ev.stopPropagation();
      sessionMenu(b);
    }));
    el.querySelectorAll('.sess-item').forEach(it => it.addEventListener('click', (ev) => {
      if (ev.target.closest('.sbtn, input, .sess-menu')) return;
      const id = it.dataset.id;
      if (id === previewing) { exitPreview(); return; }
      if (id === d.current && !previewing) return;   // already looking at it
      previewSession(id);
    }));
    const more = el.querySelector('.sess-more');
    if (more) more.addEventListener('click', () => { showHidden = !showHidden; loadSessions(); });
  } catch (e) { el.textContent = 'failed: ' + e; }
}
document.getElementById('sessfold').addEventListener('toggle', (e) => {
  if (e.target.open) loadSessions();
});
document.getElementById('sesssort').addEventListener('change', (e) => {
  try { localStorage.setItem('oc-sess-sort', e.target.value); } catch (err) {}
  loadSessions();
});
document.getElementById('sesssort').addEventListener('click', (e) => e.stopPropagation());
try {
  const saved = localStorage.getItem('oc-sess-sort');
  if (saved) document.getElementById('sesssort').value = saved;
} catch (e) {}
// Each search reads every session file on the server (~75ms for a few hundred
// of them), so typing fires one request when the typing stops, not one per key.
let sessFilterTimer = null;
document.getElementById('sessfilter').addEventListener('input', () => {
  clearTimeout(sessFilterTimer);
  sessFilterTimer = setTimeout(loadSessions, 150);
});
document.getElementById('sessfilter').addEventListener('click', (e) => e.stopPropagation());

// Replay a transcript from the server: user turns, the tool work each answer
// rested on, then the answer. Without the tool folds a reload turned a
// reasoned turn into an assertion — the evidence outlived by the conclusion.
let replaying = false;

function replayTranscript(messages) {
  replaying = true;
  try { replayTranscriptInner(messages); } finally { replaying = false; }
}

function replayTranscriptInner(messages) {
  const folds = {};        // tool_call_id -> the fold awaiting its result
  let work = null;         // open work fold for the current assistant step
  for (const m of messages || []) {
    if (m.role === 'user') {
      endTurn();
      work = null;
      row('msg user', null, m.content, m.ts);
    } else if (m.role === 'injected') {
      // Between rounds, where it happened — metaMount routes by busyFlag,
      // which is false while replaying, so it lands at top level either way.
      endTurn();
      work = null;
      injectedNote(m.kind, m.content);
    } else if (m.role === 'compaction') {
      // Where the older rounds went. Without this the replayed session just
      // has fewer rounds than the live one had, with nothing saying why.
      endTurn();
      work = null;
      replayCompaction(m.content);
    } else if (m.role === 'assistant') {
      // Thinking came before the round's work, same as live.
      if (m.reasoning) {
        if (!work) { work = beginTurn(); work.replay = true; }
        replayReasoning(m.reasoning);
      }
      for (const ref of (m.tokstats_refs || [])) {
        if (!work) { work = beginTurn(); work.replay = true; }
        const w = (m.tokwatch || {})[ref];
        work.body.appendChild(tokstatsFold(null, ref, w));
        noteWatch(w, work);
      }
      for (const c of (m.tool_calls || [])) {
        if (!work) { work = beginTurn(); work.replay = true; }
        folds[c.id] = replayToolCall(c.name, c.args, c.args_full, c.summary);
      }
      if (m.content) {
        // The server hangs the round's changeset on the assistant message that
        // ended it; endTurn() mounts whatever the turn carries, so a replayed
        // round shows the same file list as a live one.
        if (turn && m.changeset) turn.changeset = m.changeset;
        endTurn();
        work = null;
        assistantMd(m.content, m.ts);
      }
    } else if (m.role === 'tool') {
      const d = folds[m.id];
      if (d) {
        replayToolResult(d, m.ok !== false, m.content);
        delete folds[m.id];
      }
    }
  }
  endTurn();
}

function applyState(s) {
  document.getElementById('model').textContent = s.model;
  if ('simple' in s) { simpleState = s.simple; renderSimpleChip(); }
  if ('modepick' in s) { modePickState = s.modepick; renderModePick(); }
  visionOn = !!s.vision;
  if (s.models && s.models.llm) {
    // Hover the model chip for the full role table (llm/emb/sum + availability).
    const tip = Object.entries(s.models).map(([role, c]) => {
      const mark = c.available === null || c.available === undefined
        ? '?' : (c.available ? '✓' : '✗');
      return role + ': ' + mark + ' ' + (c.model || '-') +
             (c.ctx_window ? '  ctx=' + c.ctx_window : '');
    }).join('\n');
    document.getElementById('model').title =
      tip + '\nvision: ' + (visionOn ? 'yes (images sent inline)' : 'no (images sent as paths)');
  }
  const wd = s.workdir || '';
  const wdel = document.getElementById('workdir');
  wdel.textContent = '📁 ' + (wd.split('/').filter(Boolean).pop() || wd || '?');
  wdel.title = 'project dir (session-scoped): ' + wd + ' — click to manage access';
  setSessionMode(s.mode || 'standard', s.vault_locked);
  if (s.session) {
    setSessionChip(s.session, s.session_name);
    document.getElementById('sessinfo').textContent =
      'current: ' + s.session +
      (s.session_name ? '\nname:    ' + s.session_name : '') +
      '\nmodel:   ' + s.model + '\ndir:     ' + wd;
  }
  handle({type: 'tokens', used: s.tokens, ctx: s.ctx_window});
  if (s.io) setIoChip(s.io.in, s.io.out);
  replayTranscript(s.messages);
  busyFlag = s.busy;
  // Fresh view of a turn already in flight: nothing is known about what it is
  // doing, and the watchdog must not count the reconnect gap as a stall.
  lastEventAt = Date.now();
  lastTokenAt = 0;
  setActivity(s.busy ? 'thinking' : 'idle');
  setBusy(s.busy);
  renderModelRestore(s.model_restore);
  dropPermissions();     // a rebuilt view lost their boxes
  (s.permissions || []).forEach(handle);
  stateLoaded = true;
}

// The page URL carries the active session (?s=<id>) so a refresh after a
// backend restart lands back in it instead of the fresh session the restarted
// agent starts with. replaceState: switching sessions is not navigation.
function urlSession() {
  return new URLSearchParams(location.search).get('s') || '';
}
function setUrlSession(id) {
  if (!id || urlSession() === id) return;
  const u = new URL(location.href);
  u.searchParams.set('s', id);
  u.searchParams.delete('token');  // the auth cookie is set by now
  history.replaceState(history.state, '', u);
}
// Switch the backend to the URL's session when it sits on an untouched one —
// the fresh session a restarted agent starts with. A backend session with any
// user message is somebody's work (another tab switched to it, or the URL came
// from browser history/autocomplete), so the URL follows the backend instead.
// Returns true when a switch happened (the caller refetches state).
async function restoreUrlSession(s) {
  const want = urlSession();
  if (!want || !s || s.busy || s.session === want) return false;
  if ((s.messages || []).some(m => m.role === 'user')) return false;
  try {
    const r = await (await fetch('/api/session', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action: 'switch', id: want}),
    })).json();
    if (r.ok) {
      row('sys', null, '↩ reopened session ' + want + ' from the page URL');
      return true;
    }
    row('sys error', null, 'could not restore session ' + want + ': ' + (r.msg || 'failed'));
  } catch (e) {
    row('sys error', null, 'could not restore session ' + want + ': ' + e);
  }
  return false;
}

// Rebuild the whole view from /api/state — used after reconnect and after a
// session switch (both invalidate the rendered log).
async function resyncView(restore) {
  try {
    let s = await (await fetch('/api/state')).json();
    if (restore && await restoreUrlSession(s))
      s = await (await fetch('/api/state')).json();
    if (s.fold_journal) foldJournal = s.fold_journal;
    if (s.token_stats) { tokStats = s.token_stats; renderTokStatsBtn(); }
    log.innerHTML = '';
    logTrimmed = 0;   // the view starts over
    turn = null; lastTurn = null; streamEl = null; thinkEl = null; pendingTools = {}; resolvedTools = {};
    applyState(s);
    return true;
  } catch (e) {
    row('sys error', null, 'state fetch failed: ' + e);
    return false;
  }
}

// SSE with reconnect: when the server goes away (restart, network blip) show
// a red status, retry with backoff, and on reconnect re-sync the whole view
// from /api/state (events missed while down cannot be replayed).
let everConnected = false;
let stateLoaded = false;
let reconnDelay = 1000;
function connect() {
  const es = new EventSource('/api/events');
  es.onopen = async () => {
    const wasDown = everConnected;
    everConnected = true;
    reconnDelay = 1000;
    if (!wasDown && stateLoaded) return;
    const ok = await resyncView(wasDown);
    if (ok && wasDown) row('sys', null, '↻ reconnected — history restored from server');
  };
  es.onmessage = (m) => handle(JSON.parse(m.data));
  es.onerror = () => {
    es.close();
    statusEl.textContent = 'disconnected — retrying…';
    dot.className = 'down';
    reconnDelay = Math.min(reconnDelay * 1.6, 15000);
    setTimeout(connect, reconnDelay);
  };
}

async function init() {
  try {
    let s = await (await fetch('/api/state')).json();
    if (await restoreUrlSession(s))
      s = await (await fetch('/api/state')).json();
    if (s.fold_journal) foldJournal = s.fold_journal;
    if (s.token_stats) { tokStats = s.token_stats; renderTokStatsBtn(); }
    applyState(s);
  } catch (e) {
    statusEl.textContent = 'server unreachable — retrying…';
    dot.className = 'down';
  }
  connect();
}

// Agent question (ask_user/blocked/…): the turn has ended and the agent
// waits for an answer. Pin the question above the input; the next message
// answers it (the server routes it as a fresh turn, never mid-turn inject).
function showAsk(kind, text) {
  clearAsk();
  const box = document.createElement('div');
  box.id = 'askbox';
  box.innerHTML = '<span class="ask-kind">⚑ ' + esc(kind) + '</span> ' +
                  '<span class="ask-text">' + esc(text) + '</span>';
  const inputrow = document.getElementById('inputrow');
  inputrow.parentElement.insertBefore(box, inputrow);
  input.placeholder = 'Answer the agent\'s question… (Enter to send)';
  setBusy(false, 'waiting for your answer');
  input.focus();
}

function clearAsk() {
  const old = document.getElementById('askbox');
  if (old) old.remove();
  if (input.placeholder.startsWith('Answer')) {
    input.placeholder = 'Message… (Enter to send, Shift+Enter for newline, / for commands)';
  }
}

// A turn failed (e.g. the LLM was unreachable / rate-limited). The failed
// user message was rolled back server-side, so re-sending the same text is a
// clean retry. Pin a one-click Retry bar above the input.
function clearRetry() {
  const old = document.getElementById('retrybox');
  if (old) old.remove();
}
function showRetry(text, reason) {
  clearRetry();
  const box = document.createElement('div');
  box.id = 'retrybox';
  box.innerHTML =
    '<span class="retry-msg">⚠ turn failed' +
    (reason ? ': ' + esc(reason) : '') + '</span>' +
    '<button class="sbtn" id="retry-go" title="Re-run the same message">↻ Retry</button>' +
    '<button class="sbtn" id="retry-dismiss" title="Dismiss">✕</button>';
  const inputrow = document.getElementById('inputrow');
  inputrow.parentElement.insertBefore(box, inputrow);
  document.getElementById('retry-go').addEventListener('click', () => {
    clearRetry();
    resend(text);
  });
  document.getElementById('retry-dismiss').addEventListener('click', clearRetry);
}
async function resend(text) {
  row('sys', null, '↻ retrying: ' + text.slice(0, 80));
  try {
    await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
  } catch (e) { row('sys error', null, 'retry failed to send: ' + e); }
}

// SLASHCHECK_START — pure, so the tests can run it under node.
// A message starting with '/' is always a command, never model input. Returns
// null when it may be sent, else the warning to show (the draft stays put).
// An empty catalogue (failed to load) blocks nothing — the server rejects too.
function slashReject(text, known) {
  if (!text.startsWith('/') || !known || !known.length) return null;
  const cmd = text.split(/\s+/, 1)[0].toLowerCase();
  if (known.indexOf(cmd) >= 0) return null;
  return 'not sent: ' + cmd + ' is not a command \u2014 input starting with / ' +
         'must be a command (/help lists them); reword to send it as a message';
}
// SLASHCHECK_END

let slashKnown = null;
async function loadSlashKnown() {
  if (slashKnown) return slashKnown;
  try {
    const d = await (await fetch('/api/slash')).json();
    slashKnown = d.known || [];
    if (!slashCmds) slashCmds = d.commands || [];
  } catch (e) { return []; }   // retry next time; server still validates
  return slashKnown;
}

async function send() {
  const text = input.value.trim();
  if (!text) return;
  clearAttention();   // they are here and typing
  if (text.startsWith('/') && !previewing) {
    const warn = slashReject(text, await loadSlashKnown());
    if (warn) { row('sys error', null, warn); input.focus(); return; }
  }
  clearAsk();
  clearRetry();
  histPush(text);
  if (text === '/clear') {   // purely visual — handled client-side
    input.value = ''; input.style.height = 'auto';
    saveDraft();
    log.innerHTML = '';
    logTrimmed = 0;   // the view starts over
    turn = null; lastTurn = null; streamEl = null; thinkEl = null; pendingTools = {}; resolvedTools = {};
    return;
  }
  const target = previewing;   // non-null: send to the previewed session
  input.value = '';
  input.style.height = 'auto';
  saveDraft();
  try {
    const body = target ? {text, session_id: target} : {text};
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const res = await r.json();
    if (res.slash === 'live') row('sys', null, '▸ ' + text + ' (applied mid-turn)');
    else if (res.slash === 'queued')
      row('sys', null, '⧗ ' + text + ' — runs after the current turn');
    else if (res.slash === 'unknown') {   // stale catalogue: give the draft back
      input.value = text; autoGrow(); saveDraft();
    }
    else if (res.injected) row('sys', null, '↑ injected mid-turn: ' + text);
    else if (res.status === 'queued')
      row('sys', null, '⧗ queued — switches to this session after the running turn ends');
    // status 'switching': the switched event resyncs the view shortly.
  } catch (e) {
    input.value = text;   // don't lose the draft
    autoGrow();
    saveDraft();
    row('sys error', null, 'send failed (server unreachable?): ' + e);
  }
}

document.getElementById('send').onclick = send;

// Attachments: uploaded to .agent/uploads, then a reference is inserted into
// the draft. An image gets an `[image: path]` marker, which the server expands
// into a real multimodal block when the model has vision; anything else (and an
// image on a text-only model) stays a path the agent's file tools can open.
// ATTACHREF_START — pure, so the tests can run it under node.
// An image gets the `[image: path]` marker the server expands into a real
// multimodal block; anything else gets a plain path. The note says which of the
// two happened: "this model cannot see the screenshot I just pasted" is the
// most confusing part of attaching one to a local text-only model.
function attachRef(r, name) {
  const image = r.kind === 'image';
  const marker = (image ? '[image: ' : '[attached: ') + r.path + ']';
  const how = !image ? '' : (r.vision
    ? ' \u2014 sent to the model as an image'
    : ' \u2014 this model has no vision: sent as a path only'
      + ' (set vision = "on" for the model entry, or switch to a vision model)');
  return {marker: marker,
          note: (image ? '\ud83d\uddbc ' : '\ud83d\udcce ')
                + 'uploaded ' + name + ' \u2192 ' + r.path + how};
}
// ATTACHREF_END

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(',')[1] || '');
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  });
}
async function uploadOne(file) {
  const data = await fileToBase64(file);
  const r = await (await fetch('/api/upload', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({filename: file.name, data}),
  })).json();
  if (!r.ok) { row('sys error', null, 'upload failed: ' + (r.msg || 'unknown error')); return; }
  const ref = attachRef(r, file.name);
  const sep = input.value && !input.value.endsWith('\n') ? '\n' : '';
  input.value += sep + ref.marker;
  input.dispatchEvent(new Event('input'));
  row('sys', null, ref.note);
}
async function uploadFiles(files) {
  for (const f of files) {
    try { await uploadOne(f); } catch (err) { row('sys error', null, 'upload failed: ' + err); }
  }
  input.focus();
}
document.getElementById('attach').onclick = () => document.getElementById('attachfile').click();
document.getElementById('attachfile').addEventListener('change', async (e) => {
  const files = Array.from(e.target.files || []);
  e.target.value = '';   // allow re-selecting the same file later
  await uploadFiles(files);
});

// A pasted screenshot arrives as a nameless blob; give it something readable
// on disk, since the path is what the agent will be told to open.
function pastedName(file) {
  if (file.name) return file.name;
  const ext = (file.type.split('/')[1] || 'bin').split('+')[0];
  const t = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  return 'paste-' + t + '.' + ext;
}

// Ctrl+V a screenshot straight into the box — the single most common way an
// attachment starts. Text pastes are left alone.
input.addEventListener('paste', (e) => {
  const files = Array.from((e.clipboardData || {}).files || []);
  if (!files.length) return;
  e.preventDefault();
  uploadFiles(files.map(f => f.name ? f : new File([f], pastedName(f), {type: f.type})));
});

// Drop anywhere on the chat column. Guarded on dataTransfer.files so the
// backlog's own row-reorder drags (left drawer) are never mistaken for one.
const centerEl = document.getElementById('center');
function draggingFiles(e) {
  const t = e.dataTransfer;
  return !!t && Array.from(t.types || []).indexOf('Files') >= 0;
}
centerEl.addEventListener('dragover', (e) => {
  if (!draggingFiles(e)) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = 'copy';
  centerEl.classList.add('dropping');
});
centerEl.addEventListener('dragleave', (e) => {
  if (e.target === centerEl) centerEl.classList.remove('dropping');
});
centerEl.addEventListener('drop', (e) => {
  if (!draggingFiles(e)) return;
  e.preventDefault();
  centerEl.classList.remove('dropping');
  uploadFiles(Array.from(e.dataTransfer.files || []));
});

document.getElementById('continue').onclick = () => {
  if (busyFlag) return;
  fetch('/api/chat', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: 'continue'}),
  }).catch(e => row('sys error', null, 'continue failed to send: ' + e));
};
// ── On-demand heal ─────────────────────────────────────────────────────────
// The user sees the trouble before the agent does (looping tool errors, an
// escalation that failed the same way). This asks for a diagnosis in the
// current session, so the answer lands in the transcript being watched. The
// preview first: a heal costs a turn, and the evidence summary is what tells
// the user whether it is worth one.
document.getElementById('heal').onclick = () => {
  fetch('/api/heal').then(r => r.json()).then(info => {
    const summary = info.summary || 'no signals recorded';
    const focus = prompt(
      'Self-diagnosis — the agent will stop and look for the root cause.\n\n' +
      'Evidence: ' + summary + '\n\n' +
      'What did you observe? (optional, Enter to send as-is; Cancel aborts)', '');
    if (focus === null) return;
    fetch('/api/heal', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({focus}),
    }).then(r => r.json()).then(res => {
      if (!res.ok) row('sys error', null, 'heal failed: ' + (res.msg || ''));
    }).catch(e => row('sys error', null, 'heal failed to send: ' + e));
  }).catch(e => row('sys error', null, 'heal signals unavailable: ' + e));
};

function stopTurn(mode) {
  fetch('/api/stop', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({mode}),
  });
}
document.getElementById('stop').onclick = () => stopTurn('soft');
document.getElementById('kill').onclick = () => stopTurn('hard');
// ── Schedules and watches ──────────────────────────────────────────────────
// Triggers outlive the session that created them, which makes them the state
// one forgets having configured. /schedule and /watch printed a list once and
// left nothing behind; this keeps it visible, with a toggle per row.
function fmtWhen(t) {
  if (!t) return '—';
  const d = new Date(t * 1000);
  const soon = t * 1000 - Date.now();
  if (soon > 0 && soon < 86400000) return 'in ' + fmtDur(soon / 1000);
  return isoDate(d) + ' ' + isoHm(d);
}

function fmtDur(secs) {
  if (secs < 60) return Math.round(secs) + 's';
  if (secs < 3600) return Math.round(secs / 60) + 'm';
  if (secs < 86400) return Math.round(secs / 3600) + 'h';
  return Math.round(secs / 86400) + 'd';
}

function trigRow(t, kindLabel) {
  const bits = [kindLabel];
  if (t.kind !== 'watch') bits.push('next ' + fmtWhen(t.next_run));
  if (t.one_shot) bits.push('once');
  if (t.last_status) bits.push(t.last_status.startsWith('error') ? '⚠ ' + t.last_status : '✓');
  return '<div class="trig' + (t.enabled ? '' : ' off') + '">' +
    '<div class="trig-head"><span class="trig-name">' + esc(t.name) + '</span>' +
    '<button class="sbtn" data-trig="' + esc(t.id) + '" data-on="' + (t.enabled ? '1' : '') +
    '" title="' + (t.enabled ? 'Disable' : 'Enable') + '">' +
    (t.enabled ? '⏸' : '▶') + '</button></div>' +
    '<div class="trig-meta">' + esc(bits.join(' · ')) + '</div>' +
    '<div class="trig-prompt">' + esc(t.prompt) + '</div></div>';
}

async function loadTriggers() {
  const el = document.getElementById('trigbody');
  let d;
  try { d = await (await fetch('/api/triggers')).json(); }
  catch (e) { if (el) el.textContent = 'failed: ' + e; return; }
  const jobs = d.jobs || [], watches = d.watches || [];
  const tc = document.getElementById('trigcount');
  if (tc) tc.textContent = d.error ? '!' : (jobs.length + watches.length) || '';
  if (!el || !foldShown('trigfold')) return;
  if (d.error) { el.textContent = d.error; return; }
  if (!jobs.length && !watches.length) {
    el.innerHTML = '<div class="plan-none">none — <code>/schedule</code> and ' +
                   '<code>/watch</code> create them</div>';
    return;
  }
  el.innerHTML =
    jobs.map(j => trigRow(j, j.spec || j.kind)).join('') +
    watches.map(w => trigRow(w, 'on ' + w.watch_type + ' ' + w.watch_target)).join('');
  el.querySelectorAll('[data-trig]').forEach(b => b.addEventListener('click', async () => {
    b.disabled = true;
    // Same command /schedule on|off runs, so there is one code path for it.
    await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: '/schedule ' + (b.dataset.on ? 'off ' : 'on ') + b.dataset.trig}),
    }).catch(() => {});
    setTimeout(loadTriggers, 400);
  }));
}

document.getElementById('trigfold').addEventListener('toggle', (e) => {
  if (e.target.open) loadTriggers();
});

// ── Plan and goal ──────────────────────────────────────────────────────────
// An active plan is the agent's current multi-step state — what it thinks it
// is doing and how far along. It lived behind /plan as printed text, so the
// browser could never simply show it. The chip carries progress; the drawer
// fold carries the steps.
const STEP_MARK = {pending: '·', in_progress: '▶', completed: '✓',
                   failed: '✗', skipped: '—', blocked: '⚠'};

// The fold re-renders wholesale, so the one step that moved looks exactly
// like the four that did not. Remember the last statuses and mark the
// difference — on the changed row only; flashing the panel on every poll
// would be noise, and noise is what makes people stop looking.
let planSeen = null;

function planChanged(steps) {
  const now = {};
  steps.forEach(st => { now[st.id] = st.status; });
  const changed = planSeen === null ? []
    : steps.filter(st => planSeen[st.id] && planSeen[st.id] !== st.status)
           .map(st => st.id);
  planSeen = now;
  return changed;
}

async function loadPlan() {
  let d;
  try { d = await (await fetch('/api/plan')).json(); }
  catch (e) { return; }
  const chip = document.getElementById('planchip');
  const pc = document.getElementById('plancount');
  const plan = d.plan;
  if (plan) {
    chip.style.display = '';
    chip.textContent = '◑ ' + plan.done + '/' + plan.total;
    chip.title = 'plan ' + plan.id + ' (' + plan.status + ')\n' + plan.goal +
                 '\nclick for the steps';
    if (pc) pc.textContent = plan.done + '/' + plan.total;
  } else {
    chip.style.display = 'none';
    if (pc) pc.textContent = '';
  }
  const el = document.getElementById('planbody');
  if (!el || !foldShown('planfold')) return;
  let html = '';
  if (d.goal) {
    html += '<div class="plan-goal"><span class="pg-label">goal</span> ' +
            esc(d.goal) + '</div>';
  }
  if (!plan) {
    planSeen = null;      // next plan starts fresh, not "everything changed"
    html += '<div class="plan-none">no active plan — <code>/plan new &lt;goal&gt;</code></div>';
    el.innerHTML = html;
    return;
  }
  const changed = planChanged(plan.steps);
  html += '<div class="plan-head">' + esc(plan.goal) + '</div>' +
    '<div class="plan-meta">' + esc(plan.id) + ' · ' + esc(plan.status) + ' · ' +
    plan.done + '/' + plan.total + ' steps</div>' +
    plan.steps.map(st => {
      const bits = [];
      if (st.ready) bits.push('ready');
      if (st.deps.length) bits.push('needs ' + st.deps.join(', '));
      if (st.assigned_to) bits.push('@' + st.assigned_to);
      return '<div class="plan-step s-' + esc(st.status) +
        (st.id === plan.current ? ' current' : '') +
        '" data-step="' + esc(st.id) + '">' +
        '<span class="ps-mark">' + (STEP_MARK[st.status] || '?') + '</span>' +
        '<span class="ps-text">' + esc(st.description) +
        (bits.length ? '<span class="ps-meta"> · ' + esc(bits.join(' · ')) + '</span>' : '') +
        '</span></div>';
    }).join('');
  el.innerHTML = html;
  for (const id of changed) {
    const row = el.querySelector('.plan-step[data-step="' + id + '"]');
    if (!row) continue;
    row.classList.add('step-moved');
    setTimeout(() => row.classList.remove('step-moved'), 1600);
  }
}

document.getElementById('planchip').addEventListener('click', () => {
  toggleDrawer('left', 'lefttoggle', true);
  const fold = document.getElementById('planfold');
  if (fold && !fold.open) fold.open = true;   // fires toggle → loadPlan
  else loadPlan();
});

// ── Command menu ───────────────────────────────────────────────────────────
// Everything the browser can run, grouped by what it is for. The slash
// palette below completes a name you already know; this is for the other
// case, which is most of them.
function cmdSheet() { return document.getElementById('cmdsheet'); }

function cmdMenuOpen(on) {
  cmdSheet().classList.toggle('hidden', !on);
  if (on) {
    const f = document.getElementById('cmdfilter');
    f.value = '';
    cmdRender();
    f.focus();
  }
}

// A no-argument command runs on click. One that takes an argument would be a
// broken promise if it ran bare, so it lands in the message box with the
// cursor after it — one keystroke from what the user meant.
function cmdRun(name, arg) {
  const text = arg ? name + ' ' + arg : name;
  cmdMenuOpen(false);
  input.value = text;
  autoGrow();
  saveDraft();
  send();
}

function cmdFill(name) {
  cmdMenuOpen(false);
  input.value = name + ' ';
  autoGrow();
  saveDraft();
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}

async function cmdRender() {
  const list = document.getElementById('cmdlist');
  await loadSlashCmds();
  const q = (document.getElementById('cmdfilter').value || '').trim().toLowerCase();
  const hits = (slashCmds || []).filter(c =>
    !q || c.name.indexOf(q) >= 0 || (c.desc || '').toLowerCase().indexOf(q) >= 0 ||
    (c.group || '').indexOf(q) >= 0);
  list.textContent = '';
  if (!hits.length) {
    const none = document.createElement('div');
    none.className = 'dim';
    none.textContent = 'nothing matches "' + q + '"';
    list.appendChild(none);
    return;
  }
  const groups = new Map();
  hits.forEach(c => {
    const g = c.group || 'other';
    if (!groups.has(g)) groups.set(g, {order: c.group_order != null ? c.group_order : 99, cmds: []});
    groups.get(g).cmds.push(c);
  });
  [...groups.entries()].sort((a, b) => a[1].order - b[1].order).forEach(([name, g]) => {
    const head = document.createElement('div');
    head.className = 'cmd-group';
    head.textContent = name;
    list.appendChild(head);
    g.cmds.forEach(c => {
      const row = document.createElement('div');
      row.className = 'cmd-row';
      const btn = document.createElement('button');
      btn.className = 'cmd-name';
      btn.textContent = c.name + (c.arg ? ' …' : '');
      btn.title = c.desc || '';
      btn.addEventListener('click', () => c.arg ? cmdFill(c.name) : cmdRun(c.name));
      row.appendChild(btn);
      const desc = document.createElement('span');
      desc.className = 'cmd-desc';
      desc.textContent = (c.desc || '').split('  ')[0];
      row.appendChild(desc);
      (c.presets || []).forEach(p => {
        const b = document.createElement('button');
        b.className = 'cmd-preset';
        b.textContent = p.label;
        b.title = (c.name + ' ' + p.arg).trim();
        b.addEventListener('click', () => cmdRun(c.name, p.arg));
        row.appendChild(b);
      });
      list.appendChild(row);
    });
  });
}

document.getElementById('cmdmenu').addEventListener('click', () => cmdMenuOpen(true));
document.getElementById('cmdclose').addEventListener('click', () => cmdMenuOpen(false));
document.getElementById('cmdfilter').addEventListener('input', cmdRender);
// Click outside the panel closes, same as the drawer backdrop.
cmdSheet().addEventListener('mousedown', (e) => {
  if (e.target === cmdSheet()) cmdMenuOpen(false);
});
document.getElementById('cmdfilter').addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { e.stopPropagation(); cmdMenuOpen(false); }
  if (e.key === 'Enter') {
    const first = document.querySelector('#cmdlist .cmd-name');
    if (first) first.click();
  }
});

// ── Slash palette ──────────────────────────────────────────────────────────
// The placeholder has always promised "/ for commands" while nothing
// completed them. The catalogue comes from /api/slash — the same table the
// terminal UI uses, minus what only a terminal can do — and is fetched once.
let slashCmds = null;
let slashHits = [];
let slashSel = 0;
const SLASH_MAX = 8;

async function loadSlashCmds() {
  if (slashCmds) return slashCmds;
  try {
    const d = await (await fetch('/api/slash')).json();
    slashCmds = d.commands || [];
  } catch (e) { slashCmds = []; }
  return slashCmds;
}

// Only while the whole message is one unfinished word starting with '/':
// once there is an argument the command is chosen and the list is noise.
function slashQuery() {
  const v = input.value;
  if (!v.startsWith('/') || /[\s\n]/.test(v)) return null;
  return v;
}

// Prefix matches first — typing "/mo" wants /mode and /model at the top, not
// whatever merely contains "mo".
function slashRank(q) {
  const ql = q.toLowerCase();
  const pre = [], sub = [];
  for (const c of slashCmds || []) {
    const names = [c.name].concat(c.aliases || []);
    if (names.some(n => n.startsWith(ql))) pre.push(c);
    else if (names.some(n => n.indexOf(ql) >= 0) || c.desc.toLowerCase().indexOf(ql.slice(1)) >= 0)
      sub.push(c);
  }
  return pre.concat(sub).slice(0, SLASH_MAX);
}

function slashBox() { return document.getElementById('slashbox'); }
function slashOpen() { return !!slashBox(); }

function slashClose() {
  const box = slashBox();
  if (box) box.remove();
  slashHits = [];
  slashSel = 0;
}

function slashRender() {
  let box = slashBox();
  if (!box) {
    box = document.createElement('div');
    box.id = 'slashbox';
    const inputrow = document.getElementById('inputrow');
    inputrow.parentElement.insertBefore(box, inputrow);
  }
  box.innerHTML = slashHits.map((c, i) =>
    '<div class="slash-item' + (i === slashSel ? ' sel' : '') + '" data-i="' + i + '">' +
    '<span class="slash-name">' + esc(c.name) + (c.arg ? ' <span class="slash-arg">…</span>' : '') +
    '</span><span class="slash-desc">' + esc(c.desc) + '</span></div>').join('');
  // mousedown, not click: click fires after the textarea has lost focus, and
  // the blur handler would have closed the list out from under the pointer.
  box.querySelectorAll('.slash-item').forEach(el => {
    el.addEventListener('mousedown', (e) => {
      e.preventDefault();
      slashApply(slashHits[Number(el.dataset.i)]);
    });
  });
}

function slashApply(cmd) {
  if (!cmd) return;
  input.value = cmd.name + (cmd.arg ? ' ' : '');
  slashClose();
  autoGrow();
  saveDraft();
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}

async function slashUpdate() {
  const q = slashQuery();
  if (q === null) { slashClose(); return; }
  await loadSlashCmds();
  if (slashQuery() === null) return;      // typed on while we were fetching
  slashHits = slashRank(q);
  if (!slashHits.length) { slashClose(); return; }
  slashSel = Math.min(slashSel, slashHits.length - 1);
  slashRender();
}

function slashMove(d) {
  if (!slashHits.length) return;
  slashSel = (slashSel + d + slashHits.length) % slashHits.length;
  slashRender();
}

// Returns true when the palette consumed the key.
function slashKey(e) {
  if (!slashOpen()) return false;
  if (e.key === 'ArrowDown') { slashMove(1); return true; }
  if (e.key === 'ArrowUp') { slashMove(-1); return true; }
  if (e.key === 'Tab') { slashApply(slashHits[slashSel]); return true; }
  if (e.key === 'Escape') { slashClose(); return true; }
  if (e.key === 'Enter' && !e.shiftKey) {
    // Enter sends the command you already typed in full; otherwise it
    // completes the highlighted one, so nothing is sent by surprise.
    const sel = slashHits[slashSel];
    if (sel && sel.name !== input.value.trim()) { slashApply(sel); return true; }
    slashClose();
    return false;
  }
  return false;
}

// ── File completion ────────────────────────────────────────────────────────
// Attachments upload a new file; pointing the agent at one that already
// exists meant typing its path exactly right. "@" completes against the
// project (git ls-files server-side), and inserts the plain path — that is
// what the agent's tools take.
let atHits = [];
let atSel = 0;
let atSeq = 0;

// The "@word" immediately before the caret, or null. Anchored to a word
// boundary so an email address in the middle of a sentence is left alone.
function atQuery() {
  const upto = input.value.slice(0, input.selectionStart);
  const m = /(^|[\s(])@([^\s@]*)$/.exec(upto);
  return m ? m[2] : null;
}

function atBox() { return document.getElementById('atbox'); }
function atOpen() { return !!atBox(); }

function atClose() {
  const box = atBox();
  if (box) box.remove();
  atHits = [];
  atSel = 0;
}

function atRender() {
  let box = atBox();
  if (!box) {
    box = document.createElement('div');
    box.id = 'atbox';
    box.className = 'compbox';
    const inputrow = document.getElementById('inputrow');
    inputrow.parentElement.insertBefore(box, inputrow);
  }
  box.innerHTML = atHits.map((f, i) => {
    const cut = f.lastIndexOf('/');
    return '<div class="slash-item' + (i === atSel ? ' sel' : '') + '" data-i="' + i + '">' +
      '<span class="slash-name">' + esc(cut < 0 ? f : f.slice(cut + 1)) + '</span>' +
      '<span class="slash-desc">' + esc(cut < 0 ? '' : f.slice(0, cut)) + '</span></div>';
  }).join('');
  box.querySelectorAll('.slash-item').forEach(el => {
    el.addEventListener('mousedown', (e) => {
      e.preventDefault();
      atApply(atHits[Number(el.dataset.i)]);
    });
  });
}

function atApply(path) {
  if (!path) return;
  const upto = input.value.slice(0, input.selectionStart);
  const m = /(^|[\s(])@([^\s@]*)$/.exec(upto);
  if (!m) { atClose(); return; }
  const start = upto.length - m[2].length - 1;      // the "@" itself
  const rest = input.value.slice(input.selectionStart);
  input.value = input.value.slice(0, start) + path + ' ' + rest;
  const caret = start + path.length + 1;
  atClose();
  autoGrow();
  saveDraft();
  input.focus();
  input.setSelectionRange(caret, caret);
}

async function atUpdate() {
  const q = atQuery();
  if (q === null) { atClose(); return; }
  const seq = ++atSeq;
  let d;
  try { d = await (await fetch('/api/files?q=' + encodeURIComponent(q))).json(); }
  catch (e) { atClose(); return; }
  // A slower earlier request must not overwrite a newer one's results.
  if (seq !== atSeq || atQuery() === null) return;
  atHits = d.files || [];
  if (!atHits.length) { atClose(); return; }
  atSel = Math.min(atSel, atHits.length - 1);
  atRender();
}

function atMove(d) {
  if (!atHits.length) return;
  atSel = (atSel + d + atHits.length) % atHits.length;
  atRender();
}

// Returns true when the completion consumed the key.
function atKey(e) {
  if (!atOpen()) return false;
  if (e.key === 'ArrowDown') { atMove(1); return true; }
  if (e.key === 'ArrowUp') { atMove(-1); return true; }
  if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) {
    atApply(atHits[atSel]);
    return true;
  }
  if (e.key === 'Escape') { atClose(); return true; }
  return false;
}

// ── Message history and draft ──────────────────────────────────────────────
// This is a prompt: ↑ recalls what you sent, like every shell. Kept in
// localStorage so it survives the reload, and shared across sessions — you
// re-send the same "run the tests" line whichever session you are in.
const HIST_KEY = 'oc-history';
const HIST_MAX = 100;
const DRAFT_KEY = 'oc-draft';
let sentHistory = [];   // not `history`: a global let shadows window.history
let histIdx = -1;         // -1 = editing, not browsing
let histDraft = '';       // what was typed before browsing started

try { sentHistory = JSON.parse(localStorage.getItem(HIST_KEY) || '[]'); } catch (e) {}
if (!Array.isArray(sentHistory)) sentHistory = [];

function histPush(text) {
  if (!text || text === sentHistory[sentHistory.length - 1]) return;   // no dupe runs
  sentHistory.push(text);
  if (sentHistory.length > HIST_MAX) sentHistory = sentHistory.slice(-HIST_MAX);
  try { localStorage.setItem(HIST_KEY, JSON.stringify(sentHistory)); } catch (e) {}
  histIdx = -1;
}

function histApply(text) {
  input.value = text;
  autoGrow();
  // Caret to the end: the common next action is to edit the tail of the
  // recalled line, not to retype it.
  input.setSelectionRange(text.length, text.length);
}

function histMove(dir) {          // -1 = older, +1 = newer
  if (!sentHistory.length) return;
  if (histIdx < 0) {
    if (dir > 0) return;          // already at the newest — nothing to go to
    histDraft = input.value;
    histIdx = sentHistory.length;
  }
  const next = histIdx + dir;
  if (next >= sentHistory.length) {   // past the newest → back to the draft
    histIdx = -1;
    histApply(histDraft);
    return;
  }
  histIdx = Math.max(0, next);
  histApply(sentHistory[histIdx]);
}

// ↑/↓ browse only from the first/last line, so they still move the caret
// inside a multi-line message.
function onFirstLine() { return input.value.lastIndexOf('\n', input.selectionStart - 1) < 0; }
function onLastLine() { return input.value.indexOf('\n', input.selectionStart) < 0; }

function saveDraft() {
  try {
    if (input.value) localStorage.setItem(DRAFT_KEY, input.value);
    else localStorage.removeItem(DRAFT_KEY);
  } catch (e) {}
}

function autoGrow() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 180) + 'px';
}

input.addEventListener('keydown', (e) => {
  // The palette owns the arrows, Tab and Esc while it is open; history and
  // the drawer-closing Esc must not also fire.
  if (slashKey(e)) { e.preventDefault(); e.stopPropagation(); return; }
  if (atKey(e)) { e.preventDefault(); e.stopPropagation(); return; }
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); return; }
  if (e.key === 'ArrowUp' && histIdx !== 0 && onFirstLine() &&
      (histIdx >= 0 || !input.value || input.selectionStart === 0)) {
    e.preventDefault(); histMove(-1);
  } else if (e.key === 'ArrowDown' && histIdx >= 0 && onLastLine()) {
    e.preventDefault(); histMove(1);
  }
});
input.addEventListener('input', () => {
  histIdx = -1;      // typing means you own this text now, not the history
  autoGrow();
  saveDraft();
  slashUpdate();
  atUpdate();
});
input.addEventListener('blur', () => { slashClose(); atClose(); });

// An unsent draft outlives a reload: closing the tab on a half-written
// message and losing it is the kind of small betrayal people remember.
try {
  const draft = localStorage.getItem(DRAFT_KEY);
  if (draft) { input.value = draft; autoGrow(); }
} catch (e) {}
// ── Turn navigation ────────────────────────────────────────────────────────
// A long session offered scrolling and nothing else. Questions are the
// landmarks people actually look for, so [ and ] step between them.
function turnAnchors() {
  return [...log.querySelectorAll('.row')].filter(r => r.querySelector('.msg.user'));
}

function turnNavSync() {
  const nav = document.getElementById('turnnav');
  if (nav) nav.classList.toggle('hidden', turnAnchors().length < 2);
}

function gotoTurn(dir) {
  const anchors = turnAnchors();
  if (!anchors.length) return;
  const top = log.scrollTop;
  // "Current" is the last question at or above the top of the view, with a
  // little slack so a question sitting just off-screen counts as the one you
  // are reading.
  let idx = -1;
  anchors.forEach((a, i) => { if (a.offsetTop - log.offsetTop <= top + 8) idx = i; });
  const next = Math.min(anchors.length - 1, Math.max(0, idx + dir));
  const target = anchors[next];
  if (!target) return;
  log.scrollTop = target.offsetTop - log.offsetTop;
  target.classList.add('turn-flash');
  setTimeout(() => target.classList.remove('turn-flash'), 600);
}

document.getElementById('turnprev').addEventListener('click', () => gotoTurn(-1));
document.getElementById('turnnext').addEventListener('click', () => gotoTurn(1));

// ── Find in conversation ───────────────────────────────────────────────────
// The browser's own find can't see text inside a collapsed <details>, and a
// long turn hides most of its detail in exactly those folds. This one opens
// the fold around the hit it lands on.
const FIND_MAX = 500;
let findHits = [];
let findCur = -1;

function findClear() {
  // Unwrap in place and stitch the split text nodes back together, so the
  // next search sees the same DOM it would have seen without this one.
  log.querySelectorAll('mark.findhit').forEach(m => {
    const parent = m.parentNode;
    parent.replaceChild(document.createTextNode(m.textContent), m);
    parent.normalize();
  });
  findHits = [];
  findCur = -1;
}

function findMark(needle) {
  findClear();
  if (!needle) return;
  const want = needle.toLowerCase();
  const walker = document.createTreeWalker(log, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => (n.nodeValue && n.nodeValue.toLowerCase().includes(want) &&
                        !n.parentElement.closest('#findbar')
                        ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT),
  });
  const targets = [];
  for (let n = walker.nextNode(); n; n = walker.nextNode()) targets.push(n);
  for (const node of targets) {
    if (findHits.length >= FIND_MAX) break;
    const text = node.nodeValue;
    const frag = document.createDocumentFragment();
    let at = 0;
    for (;;) {
      const hit = text.toLowerCase().indexOf(want, at);
      if (hit < 0 || findHits.length >= FIND_MAX) break;
      if (hit > at) frag.appendChild(document.createTextNode(text.slice(at, hit)));
      const m = document.createElement('mark');
      m.className = 'findhit';
      m.textContent = text.substr(hit, want.length);
      frag.appendChild(m);
      findHits.push(m);
      at = hit + want.length;
    }
    if (at < text.length) frag.appendChild(document.createTextNode(text.slice(at)));
    node.parentNode.replaceChild(frag, node);
  }
}

function findGo(i) {
  if (!findHits.length) return;
  if (findCur >= 0 && findHits[findCur]) findHits[findCur].classList.remove('cur');
  findCur = (i + findHits.length) % findHits.length;
  const m = findHits[findCur];
  m.classList.add('cur');
  // Open every fold around the hit — the point of having our own find.
  for (let d = m.closest('details'); d; d = d.parentElement && d.parentElement.closest('details'))
    d.open = true;
  m.scrollIntoView({block: 'center'});
  findStatus();
}

function findStatus() {
  const el = document.getElementById('findcount');
  if (!el) return;
  el.textContent = !findHits.length ? '0/0'
    : (findCur + 1) + '/' + findHits.length + (findHits.length >= FIND_MAX ? '+' : '');
}

// The view keeps the last 600 rows, so the DOM is not the session. Ask the
// server what else matches and say so — silently finding less than exists is
// worse than finding nothing.
let findSeq = 0;

async function findServer(needle) {
  const foot = document.getElementById('findmore');
  if (!foot) return;
  if (!needle) { foot.textContent = ''; foot.classList.remove('has'); return; }
  const seq = ++findSeq;
  let d;
  try { d = await (await fetch('/api/search?q=' + encodeURIComponent(needle))).json(); }
  catch (e) { return; }
  if (seq !== findSeq) return;          // a newer keystroke already won
  const hits = (d.hits || []).length;
  const shown = findHits.length;
  if (!hits || hits <= shown) { foot.textContent = ''; foot.classList.remove('has'); return; }
  foot.textContent = hits + (d.truncated ? '+' : '') + ' message' +
    (hits === 1 ? '' : 's') + ' match in the full session — ' +
    (shown ? 'more than this view kept' : 'nothing on screen');
  foot.classList.add('has');
  foot.title = (d.hits || []).slice(0, 8).map(h => h.role + ': ' + h.snippet).join('\n\n');
}

function findClose() {
  const bar = document.getElementById('findbar');
  if (bar) bar.remove();
  findClear();
  input.focus();
}

function findOpen() {
  let bar = document.getElementById('findbar');
  if (!bar) {
    bar = document.createElement('div');
    bar.id = 'findbar';
    bar.innerHTML =
      '<input id="findinput" placeholder="Find in conversation…" autocomplete="off">' +
      '<span id="findcount" class="dim">0/0</span>' +
      '<span id="findmore" class="dim"></span>' +
      '<button class="sbtn" id="findprev" title="Previous (Shift+Enter)">↑</button>' +
      '<button class="sbtn" id="findnext" title="Next (Enter)">↓</button>' +
      '<button class="sbtn" id="findclose" title="Close (Esc)">✕</button>';
    log.parentElement.insertBefore(bar, log);
    const fi = bar.querySelector('#findinput');
    fi.addEventListener('input', () => {
      findMark(fi.value);
      findCur = -1;
      if (findHits.length) findGo(0); else findStatus();
      findServer(fi.value.trim());
    });
    fi.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); findGo(findCur + (e.shiftKey ? -1 : 1)); }
      else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); findClose(); }
    });
    bar.querySelector('#findnext').addEventListener('click', () => findGo(findCur + 1));
    bar.querySelector('#findprev').addEventListener('click', () => findGo(findCur - 1));
    bar.querySelector('#findclose').addEventListener('click', findClose);
  }
  const fi = bar.querySelector('#findinput');
  // Opening over a selection searches for it: the usual reason to press ⌘F.
  const sel = String(window.getSelection ? window.getSelection() : '').trim();
  if (sel && sel.length < 80 && !sel.includes('\n')) fi.value = sel;
  fi.focus();
  fi.select();
  if (fi.value) fi.dispatchEvent(new Event('input'));
}

// ── Keyboard help ──────────────────────────────────────────────────────────
// Every shortcut here was undiscoverable: one tooltip mentioned Ctrl+B and
// nothing mentioned the rest. "?" (outside the message box) lists them.
const SHORTCUTS = [
  ['Enter', 'send  ·  Shift+Enter for a newline'],
  ['\u2191 / \u2193', 'previous / next message you sent (from the first / last line)'],
  ['Ctrl+K', 'command menu \u2014 every command, grouped'],
  ['/', 'command palette \u2014 Tab completes, \u2191\u2193 picks'],
  ['Ctrl+F', 'find in the conversation, folds included'],
  ['Ctrl+B', 'sessions drawer'],
  ['Alt+\u2191 / \u2193', 'switch to the previous / next session'],
  ['1 \u2013 9', 'answer a waiting permission or loop-guard prompt'],
  ['[ / ]', 'jump to the previous / next question'],
  ['Esc', 'close the palette, the find bar, or the drawers'],
  ['?', 'this list'],
];

function helpClose() {
  const el = document.getElementById('helpbox');
  if (el) el.remove();
}

function helpOpen() {
  if (document.getElementById('helpbox')) { helpClose(); return; }
  const el = document.createElement('div');
  el.id = 'helpbox';
  el.innerHTML = '<div class="help-card"><div class="help-title">Keyboard</div>' +
    SHORTCUTS.map(([k, what]) =>
      '<div class="help-row"><kbd>' + esc(k) + '</kbd><span>' + esc(what) + '</span></div>'
    ).join('') +
    '<div class="help-foot">Esc or click anywhere to close</div></div>';
  el.addEventListener('click', helpClose);
  document.body.appendChild(el);
}

// Esc closes whichever side drawer is open — mirrors the backdrop-tap close
// on mobile, useful on desktop too without reaching for the mouse.
document.addEventListener('keydown', (e) => {
  // Ctrl/Cmd+F searches the conversation instead of the rendered page: the
  // browser's find cannot see into a collapsed fold, and that is where most
  // of a turn lives. Shift+Ctrl+F is left alone as the way out to it.
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'f') {
    e.preventDefault();
    findOpen();
    return;
  }
  // Ctrl/Cmd+K opens the command menu — the same catalogue the '/' palette
  // completes, for when the name is what you are missing.
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    cmdMenuOpen(cmdSheet().classList.contains('hidden'));
    return;
  }
  if (e.key === 'Escape') {
    if (!cmdSheet().classList.contains('hidden')) { cmdMenuOpen(false); return; }
    if (document.getElementById('helpbox')) { helpClose(); return; }
    if (document.getElementById('findbar')) { findClose(); return; }
    if (document.getElementById('left').classList.contains('open'))
      toggleDrawer('left', 'lefttoggle', false);
    if (document.getElementById('right').classList.contains('open'))
      toggleDrawer('right', 'righttoggle', false);
    return;
  }
  // Session quick-switch: Alt+Up/Down cycles sessions without opening the
  // drawer; Ctrl/Cmd+B toggles it open (mirrors common sidebar-toggle muscle
  // memory). Skipped while typing in an editable field other than the toggle
  // itself, so it never eats a keystroke meant for the message box.
  const typing = document.activeElement &&
    (document.activeElement.tagName === 'TEXTAREA' || document.activeElement.tagName === 'INPUT');
  if (e.altKey && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
    e.preventDefault();
    cycleSession(e.key === 'ArrowUp' ? -1 : 1);
    return;
  }
  if ((e.key === '[' || e.key === ']') && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault();
    gotoTurn(e.key === '[' ? -1 : 1);
    return;
  }
  if (e.key === '?' && !typing && !e.ctrlKey && !e.metaKey) {
    e.preventDefault();
    helpOpen();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b' && !typing) {
    e.preventDefault();
    toggleDrawer('left', 'lefttoggle');
  }
});

// Switch to the previous/next non-hidden session in /api/sessions order.
async function cycleSession(dir) {
  try {
    const d = await (await fetch('/api/sessions')).json();
    const shown = (d.sessions || []).filter(s => !s.hidden);
    if (shown.length < 2) return;
    const idx = shown.findIndex(s => s.id === d.current);
    const next = shown[(idx < 0 ? 0 : idx + dir + shown.length) % shown.length];
    sessionAction({action: 'switch', id: next.id});
  } catch (e) { row('sys error', null, 'session cycle failed: ' + e); }
}
// Restore the drawers the user left open. Skipped on narrow screens, where
// drawers are overlays: coming back to a page covered by a panel is worse
// than re-tapping the toggle. Goes through toggleDrawer so the resize handle
// and backdrop stay in sync, and loads the right drawer's sections (their
// loaders early-return while it is closed, so nothing fetched them yet).
function restoreDrawers() {
  if (MOBILE_MQ.matches) return;
  let open;
  try { open = localStorage.getItem('oc-drawer-open-left'); } catch (e) {}
  if (open === '1') toggleDrawer('left', 'lefttoggle', true, false);
  try { open = localStorage.getItem('oc-drawer-open-right'); } catch (e) {}
  if (open === '1') {
    toggleDrawer('right', 'righttoggle', true, false);
    loadDrawer('right');
  }
}

// ── Layout: header overflow menu, edit mode, movable drawer sections ───────
// The header never wraps. Items that do not fit move into the ⋯ overlay menu
// (lowest data-hprio first, rightmost first among equals) and return when
// there is room again. Layout edit mode, entered from that menu, lets the
// user tuck header items into the menu for good (click an item) and drag
// drawer sections by their ⠿ grip, also between drawers. Outside edit mode
// clicks act normally and nothing drags. Both choices persist per browser.
const FOLD_LOADERS = {
  sessfold: loadSessions, accessfold: loadGrants, remotefold: loadRemote, usbfold: loadUsb,
  planfold: loadPlan, trigfold: loadTriggers, todofold: loadTodos,
  modelsfold: loadModels, statsfold: loadStats, mcfold: loadModelCalls,
  ctxfold: loadContext, memfold: loadMemory, bgfold: loadBg,
  gitfold: () => loadGitLog(),
};
// Refresh a drawer's sections on open. A folded section still refreshes when
// its summary carries a count chip — the count is visible while folded.
function loadDrawer(side) {
  document.querySelectorAll('#' + side + ' details.dfold').forEach(f => {
    const fn = FOLD_LOADERS[f.id];
    if (fn && (f.open || f.querySelector('summary .chip'))) fn();
  });
}

const HDR = document.getElementById('header');
const HDR_PANEL = document.getElementById('hdrpanel');
const HDR_BOX = document.getElementById('hdritems');
const HDR_BTN = document.getElementById('hdrmenu');
const HDR_PINNED = new Set(['lefttoggle', 'righttoggle', 'hdrmenu', 'editdone']);
// Original order: an item goes back to its own slot, whatever moved it.
const HDR_ITEMS = [...HDR.children].filter(el => el.id && !HDR_PINNED.has(el.id));
HDR_ITEMS.forEach(el => el.classList.add('hitem'));
let hdrTucked = new Set();
try { hdrTucked = new Set(JSON.parse(localStorage.getItem('oc-hdr-tucked') || '[]')); } catch (e) {}

function layoutEditing() { return document.body.classList.contains('layout-edit'); }

function hdrPlace(el, parent, tail) {
  if (el.parentNode === parent) return;
  const i = HDR_ITEMS.indexOf(el);
  const next = HDR_ITEMS.slice(i + 1).find(n => n.parentNode === parent);
  parent.insertBefore(el, next || tail);
}
// Measured at the last pinned button rather than scrollWidth: chip popovers
// are absolutely positioned inside the header and would count as overflow.
function hdrOverflows() {
  const hr = HDR.getBoundingClientRect();
  const pad = parseFloat(getComputedStyle(HDR).paddingRight) || 0;
  return document.getElementById('righttoggle').getBoundingClientRect().right >
         hr.right - pad + 0.5;
}
const isShown = el => getComputedStyle(el).display !== 'none';

let hdrBusy = false;
function layoutHeader() {
  hdrBusy = true;
  const tail = document.getElementById('editdone');
  // Only items that are on the wrong side move, so a focused or hovered chip
  // on the bar is not re-inserted on every status update.
  HDR_ITEMS.forEach(el => {
    if (hdrTucked.has(el.id)) hdrPlace(el, HDR_BOX, null);
    else hdrPlace(el, HDR, tail);
    el.classList.toggle('hdr-tucked', hdrTucked.has(el.id));
  });
  if (hdrOverflows()) {
    const cands = HDR_ITEMS.filter(el => el.parentNode === HDR && isShown(el))
      .sort((a, b) => (+(a.dataset.hprio || 1) - +(b.dataset.hprio || 1)) ||
                      HDR_ITEMS.indexOf(b) - HDR_ITEMS.indexOf(a));
    for (const el of cands) {
      if (!hdrOverflows()) break;
      hdrPlace(el, HDR_BOX, null);
    }
  }
  const any = [...HDR_BOX.children].some(isShown);
  document.getElementById('hdrempty').style.display = any ? 'none' : '';
  HDR_BTN.classList.toggle('has', any);
  if (!HDR_PANEL.classList.contains('hidden')) placeHdrPanel();
  hdrObs.takeRecords();
  hdrBusy = false;
}
let hdrPending = false;
function scheduleHeader() {
  if (hdrPending) return;
  hdrPending = true;
  requestAnimationFrame(() => { hdrPending = false; layoutHeader(); });
}
// Chips show/hide and change text all the time (status, token count, bg jobs).
const hdrObs = new MutationObserver(() => { if (!hdrBusy) scheduleHeader(); });

function placeHdrPanel() {
  HDR_PANEL.style.top = HDR.getBoundingClientRect().bottom + 'px';
}
function hdrMenuOpen(open) {
  HDR_PANEL.classList.toggle('hidden', !open);
  HDR_BTN.setAttribute('aria-expanded', open ? 'true' : 'false');
  HDR_BTN.classList.toggle('active', open);
  if (open) placeHdrPanel();
}
function setLayoutEdit(on) {
  document.body.classList.toggle('layout-edit', on);
  document.getElementById('editlayout').textContent = on ? '✓ done editing' : '✎ edit layout';
  layoutHeader();   // the pinned "done" button changes the bar's width
}
// Edit mode: a click on a header item tucks it away / puts it back instead
// of doing what it normally does. Capture phase, so the item never sees it.
function hdrEditClick(e) {
  if (!layoutEditing()) return;
  const el = HDR_ITEMS.find(it => it.contains(e.target));
  if (!el) return;
  e.preventDefault(); e.stopPropagation();
  if (hdrTucked.has(el.id)) hdrTucked.delete(el.id); else hdrTucked.add(el.id);
  try { localStorage.setItem('oc-hdr-tucked', JSON.stringify([...hdrTucked])); } catch (err) {}
  layoutHeader();
}

function initHeaderLayout() {
  HDR.addEventListener('click', hdrEditClick, true);
  HDR_PANEL.addEventListener('click', hdrEditClick, true);
  HDR_BTN.addEventListener('click', () => hdrMenuOpen(HDR_PANEL.classList.contains('hidden')));
  document.getElementById('editlayout').addEventListener('click', () => setLayoutEdit(!layoutEditing()));
  document.getElementById('editdone').addEventListener('click', () => setLayoutEdit(false));
  // A chip used from the menu closes it after its own handler ran; its
  // popover was positioned while the chip was still visible.
  HDR_PANEL.addEventListener('click', (e) => {
    if (!layoutEditing() && HDR_BOX.contains(e.target)) setTimeout(() => hdrMenuOpen(false));
  });
  document.addEventListener('click', (e) => {
    if (HDR_PANEL.classList.contains('hidden') || HDR_PANEL.contains(e.target) ||
        HDR_BTN.contains(e.target)) return;
    hdrMenuOpen(false);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || e.target.closest('input, textarea, select')) return;
    if (!HDR_PANEL.classList.contains('hidden')) hdrMenuOpen(false);
    else if (layoutEditing()) setLayoutEdit(false);
    else return;
    e.stopPropagation();
  }, true);
  window.addEventListener('resize', scheduleHeader);
  hdrObs.observe(HDR, {childList: true, subtree: true, characterData: true,
                       attributes: true, attributeFilter: ['style', 'class', 'hidden']});
  hdrObs.observe(HDR_BOX, {childList: true, subtree: true, characterData: true,
                           attributes: true, attributeFilter: ['style', 'class', 'hidden']});
  layoutHeader();
  if (document.fonts) document.fonts.ready.then(scheduleHeader);
}

// Drawer sections live in one .foldzone per drawer; order saved as
// {left: [ids], right: [ids]}. A section not in the saved order (new in a
// later version) keeps its built-in place.
function saveFoldOrder() {
  const o = {};
  document.querySelectorAll('.foldzone').forEach(z => {
    o[z.dataset.zone] = [...z.querySelectorAll(':scope > details.dfold')].map(f => f.id);
  });
  try { localStorage.setItem('oc-fold-order', JSON.stringify(o)); } catch (e) {}
}
function restoreFoldOrder() {
  let o = null;
  try { o = JSON.parse(localStorage.getItem('oc-fold-order') || 'null'); } catch (e) {}
  if (!o) return;
  document.querySelectorAll('.foldzone').forEach(z => {
    (o[z.dataset.zone] || []).forEach(id => {
      const f = document.getElementById(id);
      if (f && f.matches('details.dfold')) z.appendChild(f);
    });
  });
}
// Pointer events rather than HTML5 drag-and-drop: the latter does nothing on
// touch screens. The section moves live under the pointer; every section's
// body is hidden for the duration so tall open ones do not make it jump.
function startFoldDrag(e, fold, grip) {
  if (!layoutEditing() || e.button > 0) return;
  e.preventDefault();
  grip.setPointerCapture(e.pointerId);
  document.body.classList.add('fold-dragging');
  fold.classList.add('dragging');
  const move = (ev) => {
    const under = document.elementFromPoint(ev.clientX, ev.clientY);
    const zone = under && under.closest('.foldzone');
    if (!zone) return;
    const before = [...zone.querySelectorAll(':scope > details.dfold')]
      .filter(f => f !== fold)
      .find(f => { const r = f.getBoundingClientRect(); return ev.clientY < r.top + r.height / 2; });
    if (fold.parentNode !== zone || fold.nextElementSibling !== (before || null))
      zone.insertBefore(fold, before || null);
  };
  const end = () => {
    grip.removeEventListener('pointermove', move);
    grip.removeEventListener('pointerup', end);
    grip.removeEventListener('pointercancel', end);
    document.body.classList.remove('fold-dragging');
    fold.classList.remove('dragging');
    saveFoldOrder();
    // Its loader may have skipped it while it sat in a closed drawer.
    const fn = FOLD_LOADERS[fold.id];
    if (fn && foldShown(fold.id)) fn();
  };
  grip.addEventListener('pointermove', move);
  grip.addEventListener('pointerup', end);
  grip.addEventListener('pointercancel', end);
}
function initFoldDrag() {
  document.querySelectorAll('.foldzone > details.dfold > summary').forEach(s => {
    const g = document.createElement('span');
    g.className = 'fgrip';
    g.textContent = '⠿';
    g.title = 'Drag to move this section — also into the other drawer';
    g.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); });
    g.addEventListener('pointerdown', (e) => startFoldDrag(e, s.parentElement, g));
    s.prepend(g);
  });
}

// Last: every fold's lazy-load toggle handler is wired by now, so a fold
// restored to open fires toggle → loads its content.
restoreFoldOrder();
initFoldDrag();
restoreFolds();
initHeaderLayout();
restoreDrawers();
loadPlan();   // the chip must be right before anything happens   // after restoreFolds: the loaders check fold state
init();

// ── Dictation ──────────────────────────────────────────────────────────────
// A browser cannot speak the notify relay protocol (it would need the e2e
// key), so it records PCM, wraps it in a WAV container and POSTs it to
// /api/voice, which hands it to the same SpeechIntake the relay feeds. A whole
// utterance goes as one frame: the server only transcribes when it sees
// `last`, so chunking would add complexity and save no latency.
(function dictation() {
  const mic = document.getElementById('mic');
  if (!mic) return;
  const langSel = document.getElementById('miclang');
  const SILENCE_RMS = 0.012;   // below this a frame counts as silence
  const SILENCE_MS = 900;      // trailing silence that ends the utterance
  const MAX_MS = 30000;        // hard cap, so a stuck mic cannot run away
  const MIN_MS = 300;          // shorter than this was a mis-tap

  let ctx = null, stream = null, node = null, src = null;
  let pcm = [], recording = false, spoke = false;
  let silenceSince = 0, startedAt = 0, seq = 0;

  function setState(text, live) {
    mic.textContent = live ? '\u23fa' : '\ud83c\udfa4';
    mic.title = text;
    mic.style.color = live ? '#ff6a6a' : '';
  }
  setState('Dictate — press to record; a pause ends it', false);

  function wavHeader(nSamples, rate) {
    const buf = new ArrayBuffer(44);
    const v = new DataView(buf);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    w(0, 'RIFF'); v.setUint32(4, 36 + nSamples * 2, true); w(8, 'WAVE');
    w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
    v.setUint16(22, 1, true); v.setUint32(24, rate, true);
    v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true);
    v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, nSamples * 2, true);
    return new Uint8Array(buf);
  }

  function toWav(chunks, rate) {
    let n = 0;
    for (const c of chunks) n += c.length;
    const out = new Uint8Array(44 + n * 2);
    out.set(wavHeader(n, rate), 0);
    const v = new DataView(out.buffer);
    let o = 44;
    for (const c of chunks) {
      for (let i = 0; i < c.length; i++, o += 2) {
        const s = Math.max(-1, Math.min(1, c[i]));
        v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      }
    }
    return out;
  }

  function b64(bytes) {
    let s = '';
    const CH = 0x8000;   // stay under the argument-count limit of apply()
    for (let i = 0; i < bytes.length; i += CH) {
      s += String.fromCharCode.apply(null, bytes.subarray(i, i + CH));
    }
    return btoa(s);
  }

  async function stop() {
    if (!recording) return;
    recording = false;
    const rate = ctx ? ctx.sampleRate : 16000;
    try { node && node.disconnect(); src && src.disconnect(); } catch (e) {}
    try { stream && stream.getTracks().forEach((t) => t.stop()); } catch (e) {}
    try { ctx && ctx.close(); } catch (e) {}
    ctx = stream = node = src = null;
    const chunks = pcm;
    pcm = [];
    setState('Dictate — press to record; a pause ends it', false);
    let n = 0;
    for (const c of chunks) n += c.length;
    if (!spoke || (n / rate) * 1000 < MIN_MS) return;   // a tap, or noise only
    const wav = toWav(chunks, rate);
    const uid = 'web-' + Date.now() + '-' + (++seq);
    try {
      const r = await (await fetch('/api/voice', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id: uid, seq: 0, last: true, fmt: 'wav',
                              lang: langSel ? langSel.value : '',
                              data: b64(wav)}),
      })).json();
      if (!r.ok) row('sys error', null, 'dictation: ' + (r.msg || 'rejected'));
    } catch (e) {
      row('sys error', null, 'dictation failed: ' + e);
    }
  }

  async function start() {
    if (recording) { stop(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      row('sys error', null, 'dictation needs a secure context — open this UI over '
          + 'https:// (or on localhost). Plain http:// on a LAN IP has no microphone.');
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true},
      });
    } catch (e) {
      row('sys error', null, 'microphone blocked: ' + e);
      return;
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    ctx = new AC();
    src = ctx.createMediaStreamSource(stream);
    node = ctx.createScriptProcessor(4096, 1, 1);
    // Processors only fire while connected, but routing the mic to the
    // speakers would howl — go through a muted gain stage instead.
    const mute = ctx.createGain();
    mute.gain.value = 0;
    pcm = []; spoke = false; silenceSince = 0; startedAt = performance.now();
    recording = true;
    setState('Recording — press to stop', true);
    node.onaudioprocess = (ev) => {
      if (!recording) return;
      const d = ev.inputBuffer.getChannelData(0);
      const frame = new Float32Array(d.length);
      frame.set(d);
      pcm.push(frame);
      let sum = 0;
      for (let i = 0; i < frame.length; i += 4) sum += frame[i] * frame[i];
      const rms = Math.sqrt(sum / (frame.length / 4 || 1));
      const now = performance.now();
      if (rms > SILENCE_RMS) { spoke = true; silenceSince = 0; }
      else if (spoke) {
        if (!silenceSince) silenceSince = now;
        else if (now - silenceSince > SILENCE_MS) stop();
      }
      if (now - startedAt > MAX_MS) stop();
    };
    src.connect(node);
    node.connect(mute);
    mute.connect(ctx.destination);
  }

  mic.addEventListener('click', start);
})();

// ── Model setup: pins + hand-ordered ladder + effort, named profiles ────────
// Everything edits a local draft; "Apply to session" sends the whole draft.
// Drag is pointer-events based (one code path for mouse and touch); the ×,
// ↑/↓ buttons and the per-role select do the same without dragging.
let msData = null;     // last /api/model_setup
let msDraft = null;    // {pins:{role:entry}, ladder:[names]|null (null = auto), effort}

function msFromSetup(st) {
  st = st || {};
  return {pins: Object.assign({}, st.pins || {}),
          ladder: (st.ladder && st.ladder.length) ? st.ladder.slice() : null,
          effort: st.effort || ''};
}
function msKey(d) {
  return JSON.stringify([Object.entries(d.pins).sort(), d.ladder || [], d.effort || '']);
}

async function openSetupView() {
  showView('setup');
  await msLoad(true);
}

async function msLoad(resetDraft) {
  try {
    msData = await (await fetch('/api/model_setup')).json();
  } catch (e) { msNote('load failed: ' + e, true); return; }
  if (msData.error) { msNote(msData.error, true); return; }
  if (resetDraft || !msDraft) msDraft = msFromSetup(msData.current);
  const sel = document.getElementById('msprof');
  const keep = sel.value;
  sel.innerHTML = '<option value="">—</option>' + Object.entries(msData.profiles || {}).map(
    ([n, p]) => '<option value="' + esc(n) + '">' + (p.problems.length ? '⚠ ' : '') + esc(n) +
      '</option>').join('');
  if (keep && (msData.profiles || {})[keep]) sel.value = keep;
  msRender();
}

function msNote(text, err) {
  const el = document.getElementById('msnote');
  el.textContent = text || '';
  el.classList.toggle('error', !!err);
}

function msChatEntries() {
  return (msData.entries || []).filter(e => !e.embeddings);
}
function msEntry(name) {
  return (msData.entries || []).find(e => e.name === name);
}
function msLadderNames() {
  return msDraft.ladder || (msData.ladder || []).map(r => r.name);
}

function msChip(name, attrs, extra) {
  const e = msEntry(name);
  const live = (msData.ladder || []).find(r => r.name === name);
  const cls = 'ms-chip' + (!e ? ' gone' : (e.status === 'off' ? ' off' : '')) +
    (live && !live.live ? ' down' : '');
  const tip = e ? e.model + '\n' + e.base_url + (live ? '\npower ' + live.power : '') +
    (live && !live.live ? '\nendpoint down' : '') : 'not configured here';
  return '<div class="' + cls + '" data-dnd="1" data-name="' + esc(name) + '" ' + attrs +
    ' title="' + esc(tip) + '"><span class="ms-grip">⠿</span><span class="ms-n">' + esc(name) +
    '</span>' + (live && !live.live ? '<span class="ms-down">down</span>' : '') +
    (e ? '<span class="ms-t">' + esc(e.tier) + '</span>' : '') + (extra || '') + '</div>';
}

function msRender() {
  const d = msDraft;
  const inLadder = new Set(msDraft.ladder || []);
  document.getElementById('mspalette').innerHTML = msChatEntries().map(e =>
    msChip(e.name, 'data-from="palette"', inLadder.has(e.name) ? '<span class="ms-t">✓</span>' : '')
  ).join('') || '<div class="dim">no chat models configured</div>';

  const names = msLadderNames();
  const auto = !d.ladder;
  document.getElementById('msladder').innerHTML =
    (auto ? '<div class="ms-hint">automatic — ranked by model power. Drag to hand-order.</div>' : '') +
    names.map((n, i) => msChip(n, 'data-from="ladder" data-idx="' + i + '"',
      '<span class="ms-acts"><button data-up="' + i + '" title="weaker">↑</button>' +
      '<button data-down="' + i + '" title="stronger">↓</button>' +
      '<button data-rm="' + i + '" title="take off the ladder">×</button></span>')).join('') +
    (names.length ? '' : '<div class="ms-hint">drop models here, weakest first</div>');
  document.getElementById('msladder').classList.toggle('auto', auto);
  document.getElementById('msauto').disabled = auto;

  const opts = msChatEntries().map(e => e.name);
  document.getElementById('mspins').innerHTML = (msData.roles || [])
    .filter(r => r.role !== 'embeddings').map(r => {
      const pin = d.pins[r.role];
      return '<div class="ms-slot' + (pin ? ' pinned' : '') + (r.env_locked ? ' locked' : '') +
        '" data-zone="pin" data-role="' + esc(r.role) + '">' +
        '<span class="ms-role">' + (r.env_locked ? '🔒 ' : (pin ? '📌 ' : '')) + esc(r.role) + '</span>' +
        (pin ? msChip(pin, 'data-from="pin" data-role="' + esc(r.role) + '"',
                      '<span class="ms-acts"><button data-unpin="' + esc(r.role) + '" title="unpin">×</button></span>')
             : '<span class="ms-auto dim">auto → ' + esc(r.entry) + '</span>') +
        (r.env_locked ? '' : '<select data-pinsel="' + esc(r.role) + '" title="pick without dragging">' +
          '<option value="">…</option><option value="-">auto</option>' +
          opts.map(o => '<option>' + esc(o) + '</option>').join('') + '</select>') +
        '</div>';
    }).join('');

  document.getElementById('mseffort').innerHTML = ['', ...(msData.efforts || [])].map(ef =>
    '<button class="' + (d.effort === ef ? 'on' : '') + '" data-effort="' + ef + '" title="' +
    (ef ? ef : 'leave auto-tier as configured') + '">' + (ef || 'off') + '</button>').join('');

  const dirty = msKey(d) !== msKey(msFromSetup(msData.current));
  document.getElementById('msdirty').textContent = dirty ? '● unapplied changes' : 'matches the session';
  document.getElementById('msapply').disabled = !dirty;
  document.getElementById('msrevert').disabled = !dirty;
}

function msLadderEdit(fn) {
  const names = msLadderNames().slice();
  fn(names);
  msDraft.ladder = names;
  msRender();
}

// Where would a drop at (x, y) land? → {zone:'ladder', idx} | {zone:'pin', role} | {zone:'palette'} | null
function msDropAt(x, y) {
  const el = document.elementFromPoint(x, y);
  if (!el) return null;
  const slot = el.closest('#setuppane [data-zone="pin"]');
  if (slot) return slot.classList.contains('locked') ? null : {zone: 'pin', role: slot.dataset.role, el: slot};
  const lad = el.closest('#msladder');
  if (lad) {
    const items = [...lad.querySelectorAll('.ms-chip:not(.ms-dragging)')];
    let idx = items.length;
    for (let i = 0; i < items.length; i++) {
      const r = items[i].getBoundingClientRect();
      if (y < r.top + r.height / 2) { idx = i; break; }
    }
    return {zone: 'ladder', idx, el: lad, before: items[idx] || null};
  }
  if (el.closest('#mspalette')) return {zone: 'palette', el: el.closest('#mspalette')};
  return null;
}

function msDrop(src, tgt) {
  if (!tgt) return;
  if (tgt.zone === 'ladder') {
    msLadderEdit(names => {
      let idx = tgt.idx;
      const at = names.indexOf(src.name);
      if (at >= 0) { names.splice(at, 1); if (at < idx) idx--; }
      names.splice(idx, 0, src.name);
    });
  } else if (tgt.zone === 'pin') {
    if (src.from === 'pin' && src.role !== tgt.role) delete msDraft.pins[src.role];
    msDraft.pins[tgt.role] = src.name;
    msRender();
  } else if (tgt.zone === 'palette') {
    if (src.from === 'ladder') msLadderEdit(names => names.splice(names.indexOf(src.name), 1));
    else if (src.from === 'pin') { delete msDraft.pins[src.role]; msRender(); }
  }
}

(() => {
  const pane = document.getElementById('setuppane');
  if (!pane) return;
  let drag = null;
  const clearMarks = () => pane.querySelectorAll('.ms-over, .ms-insert').forEach(n =>
    n.classList.contains('ms-insert') ? n.remove() : n.classList.remove('ms-over'));
  pane.addEventListener('pointerdown', (ev) => {
    const chip = ev.target.closest('[data-dnd]');
    if (!chip || ev.button > 0 || ev.target.closest('button, select')) return;
    ev.preventDefault();
    drag = {chip, x0: ev.clientX, y0: ev.clientY, moved: false, ghost: null,
            src: {name: chip.dataset.name, from: chip.dataset.from, role: chip.dataset.role}};
    chip.setPointerCapture(ev.pointerId);
  });
  pane.addEventListener('pointermove', (ev) => {
    if (!drag) return;
    if (!drag.moved) {
      if (Math.hypot(ev.clientX - drag.x0, ev.clientY - drag.y0) < 5) return;
      drag.moved = true;
      const r = drag.chip.getBoundingClientRect();
      drag.ghost = drag.chip.cloneNode(true);
      drag.ghost.classList.add('ms-ghost');
      drag.ghost.style.width = r.width + 'px';
      drag.dx = ev.clientX - r.left; drag.dy = ev.clientY - r.top;
      document.body.appendChild(drag.ghost);
      drag.chip.classList.add('ms-dragging');
    }
    drag.ghost.style.left = (ev.clientX - drag.dx) + 'px';
    drag.ghost.style.top = (ev.clientY - drag.dy) + 'px';
    clearMarks();
    const t = msDropAt(ev.clientX, ev.clientY);
    if (!t) return;
    t.el.classList.add('ms-over');
    if (t.zone === 'ladder') {
      const bar = document.createElement('div');
      bar.className = 'ms-insert';
      t.el.insertBefore(bar, t.before);
    }
  });
  const end = (ev, cancel) => {
    if (!drag) return;
    const d = drag; drag = null;
    clearMarks();
    if (d.ghost) d.ghost.remove();
    d.chip.classList.remove('ms-dragging');
    if (!d.moved || cancel) return;
    const t = msDropAt(ev.clientX, ev.clientY);
    // Dragged out of the ladder or a pin slot into nowhere: take it off.
    msDrop(d.src, t || (d.src.from !== 'palette' ? {zone: 'palette'} : null));
  };
  pane.addEventListener('pointerup', (ev) => end(ev, false));
  pane.addEventListener('pointercancel', (ev) => end(ev, true));

  pane.addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (!b) return;
    const ds = b.dataset;
    if (ds.up !== undefined) msLadderEdit(n => { const i = +ds.up; if (i > 0) n.splice(i - 1, 0, n.splice(i, 1)[0]); });
    else if (ds.down !== undefined) msLadderEdit(n => { const i = +ds.down; if (i < n.length - 1) n.splice(i + 1, 0, n.splice(i, 1)[0]); });
    else if (ds.rm !== undefined) msLadderEdit(n => n.splice(+ds.rm, 1));
    else if (ds.unpin !== undefined) { delete msDraft.pins[ds.unpin]; msRender(); }
    else if (ds.effort !== undefined) { msDraft.effort = ds.effort; msRender(); }
  });
  pane.addEventListener('change', (ev) => {
    const s = ev.target.closest('[data-pinsel]');
    if (!s || !s.value) return;
    if (s.value === '-') delete msDraft.pins[s.dataset.pinsel];
    else msDraft.pins[s.dataset.pinsel] = s.value;
    msRender();
  });

  const post = async (payload) => {
    try {
      const r = await (await fetch('/api/model', {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)})).json();
      msNote(r.msg || (r.ok ? 'ok' : 'failed'), !r.ok);
      return r.ok;
    } catch (e) { msNote('failed: ' + e, true); return false; }
  };
  const draftSetup = () => ({pins: msDraft.pins, ladder: msDraft.ladder || [], effort: msDraft.effort});
  document.getElementById('setupback').addEventListener('click', () => showView('chat'));
  document.getElementById('msauto').addEventListener('click', () => { msDraft.ladder = null; msRender(); });
  document.getElementById('msunpin').addEventListener('click', () => { msDraft.pins = {}; msRender(); });
  document.getElementById('msrevert').addEventListener('click', () => {
    msDraft = msFromSetup(msData.current); msNote(''); msRender();
  });
  document.getElementById('msapply').addEventListener('click', async () => {
    if (await post({action: 'setup_apply', setup: draftSetup()})) {
      await msLoad(true);
      if (foldShown('modelsfold')) loadModels(true);
    }
  });
  document.getElementById('msload').addEventListener('click', () => {
    const name = document.getElementById('msprof').value;
    const p = name && (msData.profiles || {})[name];
    if (!p) { msNote('pick a profile first', true); return; }
    const known = new Set(msChatEntries().map(e => e.name));
    msDraft = msFromSetup({pins: Object.fromEntries(Object.entries(p.pins || {}).filter(([, n]) => known.has(n))),
                           ladder: (p.ladder || []).filter(n => known.has(n)), effort: p.effort});
    msNote(p.problems.length ? '⚠ not fully compatible with this config:\n' + p.problems.join('\n')
                             : 'profile "' + name + '" loaded — Apply to use it', p.problems.length > 0);
    msRender();
  });
  document.getElementById('mssave').addEventListener('click', async () => {
    const name = (prompt('Profile name', document.getElementById('msprof').value || '') || '').trim();
    if (!name) return;
    if ((msData.profiles || {})[name] && !confirm('Overwrite profile "' + name + '"?')) return;
    if (await post({action: 'profile_save', name, setup: draftSetup()})) {
      await msLoad(false);
      document.getElementById('msprof').value = name;
    }
  });
  document.getElementById('msdel').addEventListener('click', async () => {
    const name = document.getElementById('msprof').value;
    if (!name || !confirm('Delete profile "' + name + '"?')) return;
    if (await post({action: 'profile_delete', name})) await msLoad(false);
  });
})();

// Resume offer: this session ran with a hand-made model setup the process no
// longer has (restart, or a switch from a differently pinned session).
function msSetupText(st) {
  const parts = [];
  const pins = Object.entries(st.pins || {});
  if (pins.length) parts.push('pins ' + pins.map(([r, n]) => r + '→' + n).join(', '));
  if ((st.ladder || []).length) parts.push('ladder ' + st.ladder.join(' → '));
  if (st.effort) parts.push('effort ' + st.effort);
  return parts.join('; ') || 'nothing';
}
function renderModelRestore(offer) {
  const old = document.getElementById('mrestore');
  if (old) old.remove();
  if (!offer) return;
  const wrap = document.createElement('div');
  wrap.className = 'row';
  wrap.id = 'mrestore';
  const box = document.createElement('div');
  box.className = 'mrestore';
  wrap.appendChild(box);
  const probs = offer.problems || [];
  box.innerHTML = '<div>🧩 This session ran with a model setup this agent does not have now: <b>' +
    esc(msSetupText(offer.setup)) + '</b></div>' +
    (probs.length ? '<div class="error">⚠ config differs — will skip: ' + esc(probs.join('; ')) + '</div>' : '') +
    '<div class="mrbtns"><button class="sbtn ms-primary" data-acc="1">' +
    (probs.length ? 'restore what fits' : 'restore') + '</button>' +
    '<button class="sbtn" data-acc="0">keep current</button>' +
    '<button class="sbtn" data-edit="1">open editor…</button></div>';
  box.addEventListener('click', async (ev) => {
    const b = ev.target.closest('button');
    if (!b) return;
    if (b.dataset.edit) { openSetupView(); return; }
    const r = await (await fetch('/api/model', {method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action: 'restore', accept: b.dataset.acc === '1'})})).json();
    wrap.remove();
    row('sys' + (r.ok ? '' : ' error'), null, r.msg || 'failed');
    if (foldShown('modelsfold')) loadModels(true);
  });
  document.getElementById('log').appendChild(wrap);
}
