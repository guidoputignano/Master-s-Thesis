"""Build the adjudication page for items where Guido (GP) disagrees with Claude or Codex.

Includes every item on which GP's answer differs from at least one AI reviewer; unsure versus yes/no counts
as a difference. Items where both AI reviewers differ from GP come first. The page shows the same JPEG panels
as blind_review_v2.html and never includes the method, field, series or condition.
Local only: the page contains ETH image crops and must never be committed or uploaded.

Usage: python build_adjudication_v2.py [--gp ...] [--claude ...] [--codex ...] [--out ...]
"""
import os, re, json, hashlib, argparse

REVIEW = '/workspace/endothelium-paper/imaging/review'
ALWAYS = ['P038']
VALID = ('yes', 'no', 'unsure')


def load(path):
    t = open(path).read().strip()
    return json.loads(t[t.find('{'):t.rfind('}') + 1])


def split(v):
    if isinstance(v, dict):
        return v.get('a'), v.get('note') or ''
    return v, ''


def select_items(gp, claude, codex):
    """Return ordered items metadata without images: (id, number of AI reviewers differing from GP)."""
    ids = sorted(gp['answers'])
    for ex in (claude, codex):
        if set(ex['answers']) != set(ids):
            raise ValueError(f"{ex.get('reviewer')} does not cover the same items as GP")
    selected = []
    for i in ids:
        a = [split(ex['answers'][i])[0] for ex in (gp, claude, codex)]
        if any(x not in VALID for x in a):
            raise ValueError(f'missing or invalid answer for {i}: {a}')
        n = int(a[0] != a[1]) + int(a[0] != a[2])
        if n or i in ALWAYS:
            selected.append((i, n))
    selected.sort(key=lambda x: (0 if x[1] == 2 else 1, x[0]))
    return selected


def fingerprint(ids):
    return hashlib.sha256(','.join(ids).encode()).hexdigest()[:16]


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>Reviewing the disagreements</title>
<style>
:root{--bg:#111;--fg:#eee;--mut:#a3a3a3;--acc:#3b82f6;--yes:#22c55e;--no:#ef4444;--uns:#f59e0b}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:900px;margin:0 auto;padding:10px 12px 30px}
h1{font-size:19px;margin:4px 0 6px}h2{font-size:16px;margin:8px 0}p{margin:6px 0}
.mut{color:var(--mut)}
button,input,textarea{font:inherit;color:var(--fg);background:#2a2a2a;border:1px solid #444;border-radius:8px;padding:8px 12px;min-height:42px}
button{cursor:pointer}button:disabled{opacity:.4;cursor:default}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
.answers{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}
.yes{border-color:var(--yes)}.no{border-color:var(--no)}.unsure{border-color:var(--uns)}
button.yes{background:transparent}button.on.yes{background:#166534}button.on.no{background:#991b1b}button.on.unsure{background:#92400e}
button.ans{font-weight:600;min-height:48px}
.primary{background:#1d4ed8;border-color:#3b82f6}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.imgs figure{margin:0;min-width:0}.imgs img{width:100%;height:auto;display:block;background:#000;border-radius:6px;cursor:zoom-in}
figcaption{font-size:12px;color:var(--mut);text-align:center}
.prog{height:8px;background:#2a2a2a;border-radius:4px;overflow:hidden;margin:6px 0}
.prog div{height:100%;background:var(--acc)}
.card{background:#1a1a1a;border:1px solid #333;border-radius:10px;padding:8px 10px;margin:10px 0}
.verdict{padding:5px 0;overflow-wrap:anywhere;border-bottom:1px solid #2c2c2c;font-size:14px}
.verdict:last-child{border-bottom:0}
.tag{font-weight:700}
.tag.yes,.tag.no,.tag.unsure{border:0}
.tag.yes{color:#4ade80}.tag.no{color:#f87171}.tag.unsure{color:#fbbf24}
#note{width:100%;font-size:16px}
textarea{width:100%;font:12px/1.3 ui-monospace,Menlo,monospace}
.warn{color:#fbbf24}.hidden{display:none!important}
#zoom{position:fixed;inset:0;background:#000;z-index:20;display:flex;flex-direction:column;padding:8px}
#zbar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px}
#zbar .on{outline:2px solid #fff}
#stage{position:relative;flex:1;overflow:hidden;touch-action:none;user-select:none;-webkit-user-select:none;background:#000}
#zimg{position:absolute;left:0;top:0;transform-origin:0 0;max-width:none;pointer-events:none;-webkit-user-drag:none}
#toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);background:#333;padding:8px 14px;border-radius:8px;display:none;z-index:30}
</style>
</head>
<body>
<main>
<div id="start">
  <h1>Reviewing the disagreements</h1>
  <div class="card">
    <p>These are the <b id="total"></b> items on which your first answer differs from Claude's, Codex's, or both. The first <b id="nboth"></b> are those where both AI reviewers differ from you.</p>
    <p>For each item, look at the yellow outline and choose your final answer to: <b>Is the outlined region exactly one whole cell (not part of a cell, not two or more cells, not including bare gaps)?</b> You can keep your original answer or change it.</p>
    <p>Tap an image for a larger view, and pinch to zoom. Your progress is saved in this browser. At the end, press Export and paste the text into the chat.</p>
  </div>
  <div class="row"><button id="begin" class="primary">Start / continue</button><span id="resume" class="mut"></span></div>
</div>

<div id="review" class="hidden">
  <div class="row" style="justify-content:space-between"><b id="pos"></b><span id="cnt" class="mut"></span></div>
  <div class="prog"><div id="bar"></div></div>
  <div id="group" class="mut" style="font-size:13px;margin-bottom:6px"></div>
  <div class="imgs">
    <figure><img id="imOut" alt="outlined"><figcaption>outlined (yellow), bar 10&nbsp;&micro;m</figcaption></figure>
    <figure><img id="imPlain" alt="plain"><figcaption>same crop, no outline</figcaption></figure>
  </div>
  <div class="mut" style="font-size:12px;text-align:center;margin-top:3px">Tap an image to enlarge</div>
  <div class="card" id="verdicts"></div>
  <h2>Final answer: is the outlined region exactly one whole cell?</h2>
  <div class="answers">
    <button id="aYes" class="ans yes" data-a="yes">Yes</button>
    <button id="aNo" class="ans no" data-a="no">No</button>
    <button id="aUns" class="ans unsure" data-a="unsure">Unsure</button>
  </div>
  <input id="note" placeholder="optional note">
  <p id="msg" class="warn"></p>
  <div class="row"><button id="prev">&larr; previous</button><button id="next" class="primary" style="flex:1">next &rarr;</button></div>
</div>

<div id="finish" class="hidden">
  <h2>Finish and export</h2>
  <div id="summary" class="card"></div>
  <div class="row"><button id="exp" class="primary">Export answers</button><button id="copy">Copy</button><button id="back">back to last item</button></div>
  <textarea id="export" rows="8" readonly placeholder="export text appears here"></textarea>
</div>
</main>

<div id="zoom" class="hidden">
  <div id="zbar">
    <button id="zOut">Outlined</button><button id="zPlain">No outline</button>
    <button id="zMinus" aria-label="zoom out">&minus;</button><button id="zPlus" aria-label="zoom in">+</button>
    <button id="zClose" class="primary" style="margin-left:auto">Close</button>
  </div>
  <div id="stage"><img id="zimg" alt="enlarged view"></div>
</div>
<div id="toast"></div>

<script>
const DATA = /*DATA*/;
const ITEMS = DATA.items;
const KEY = 'adjudication_v2_' + DATA.fingerprint;
const $ = id => document.getElementById(id);
let st = {answers: {}, index: 0};
try { const s = JSON.parse(localStorage.getItem(KEY) || '{}'); if (s && s.answers) st = {answers: s.answers, index: s.index || 0}; } catch(e) {}
let toastT;
function toast(m){ const t = $('toast'); t.textContent = m; t.style.display = 'block'; clearTimeout(toastT); toastT = setTimeout(() => t.style.display = 'none', 2500); }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(st)); } catch(e) { toast('Could not save progress in this browser'); } }
function done(it){ const r = st.answers[it.id]; return !!(r && ['yes','no','unsure'].includes(r.a)); }
function count(){ return ITEMS.filter(done).length; }
function show(id){ for (const s of ['start','review','finish']) $(s).classList.toggle('hidden', s !== id); window.scrollTo(0,0); }
let idx = 0;

function go(j){
  j = Math.max(0, Math.min(ITEMS.length - 1, j));
  // Never move forward past an unanswered item.
  if (j > idx) {
    for (let k = idx; k < j; k++) if (!done(ITEMS[k])) { $('msg').textContent = 'Please choose a final answer (yes, no or unsure) before moving on.'; return false; }
  }
  idx = j; st.index = idx; save(); render(); return true;
}
function render(){
  const it = ITEMS[idx];
  $('imOut').src = it.outlined; $('imPlain').src = it.plain;
  const box = $('verdicts'); box.textContent = '';
  for (const [label, v] of [['Your original answer', it.gp], ['Claude', it.claude], ['Codex', it.codex]]) {
    const d = document.createElement('div'); d.className = 'verdict';
    const l = document.createElement('span'); l.textContent = label + ': ';
    const a = document.createElement('span'); a.className = 'tag ' + v.a; a.textContent = v.a;
    d.append(l, a);
    if (v.note) { const n = document.createElement('span'); n.textContent = ' — ' + v.note.replace(/\s+/g, ' '); d.append(n); }
    box.append(d);
  }
  const r = st.answers[it.id] || {};
  for (const b of document.querySelectorAll('button.ans')) b.classList.toggle('on', b.dataset.a === r.a);
  $('note').value = r.note || '';
  $('pos').textContent = 'Item ' + (idx + 1) + ' / ' + ITEMS.length + ' · ' + it.id;
  $('cnt').textContent = count() + ' / ' + ITEMS.length + ' answered';
  $('bar').style.width = (100 * count() / ITEMS.length) + '%';
  $('group').textContent = it.n === 2 ? 'Both AI reviewers differ from your original answer' :
                           it.n === 1 ? 'One AI reviewer differs from your original answer' : 'Added for a second look';
  $('prev').disabled = idx === 0;
  $('next').textContent = idx === ITEMS.length - 1 ? 'Finish →' : 'next →';
  $('msg').textContent = '';
}
function answer(a){ const it = ITEMS[idx]; st.answers[it.id] = st.answers[it.id] || {}; st.answers[it.id].a = a; save();
  for (const b of document.querySelectorAll('button.ans')) b.classList.toggle('on', b.dataset.a === a);
  $('cnt').textContent = count() + ' / ' + ITEMS.length + ' answered';
  $('bar').style.width = (100 * count() / ITEMS.length) + '%';
  $('msg').textContent = '';
}
for (const b of document.querySelectorAll('button.ans')) b.onclick = () => answer(b.dataset.a);
$('note').oninput = () => { const it = ITEMS[idx]; st.answers[it.id] = st.answers[it.id] || {}; st.answers[it.id].note = $('note').value; save(); };
$('prev').onclick = () => { if (idx > 0) { go(idx - 1); window.scrollTo(0,0); } };
$('next').onclick = () => {
  if (!done(ITEMS[idx])) { $('msg').textContent = 'Please choose a final answer (yes, no or unsure) before moving on.'; return; }
  const f = ITEMS.findIndex(it => !done(it));
  if (idx < ITEMS.length - 1) go(idx + 1);
  else if (f >= 0) go(f);
  else showFinish();
  window.scrollTo(0,0);
};

function showFinish(){
  const missing = ITEMS.filter(it => !done(it));
  if (missing.length) { idx = ITEMS.indexOf(missing[0]); show('review'); render(); return; }
  const changed = ITEMS.filter(it => st.answers[it.id].a !== it.gp.a).length;
  $('summary').textContent = 'All ' + ITEMS.length + ' items answered. You changed ' + changed + ' of your original answers. Press Export and paste the text into the chat.';
  show('finish'); $('export').value = exportText();
}
function exportText(){
  const answers = {};
  for (const it of ITEMS) { const r = st.answers[it.id] || {}; const n = (r.note || '').trim();
    answers[it.id] = r.a ? (n ? {a: r.a, note: n} : r.a) : null; }
  const unanswered = ITEMS.filter(it => !done(it)).map(it => it.id);
  return JSON.stringify({format: 'adjudication_v2', reviewer: 'GP', exported: new Date().toISOString(),
    fingerprint: DATA.fingerprint, answers, unanswered, complete: unanswered.length === 0});
}
$('exp').onclick = () => {
  const t = exportText();
  if (JSON.parse(t).complete) $('export').value = t;
};
async function copyText(){ const t = $('export'); t.select();
  try { await navigator.clipboard.writeText(t.value); toast('Copied'); }
  catch(e) { let ok = false; try { ok = document.execCommand('copy'); } catch(_) {} toast(ok ? 'Copied' : 'Select the text and copy it'); }
}
$('copy').onclick = copyText;
$('back').onclick = () => { idx = ITEMS.length - 1; show('review'); render(); };
$('begin').onclick = () => {
  const f = ITEMS.findIndex(it => !done(it));
  if (f < 0) { showFinish(); return; }
  // Resume at the saved position unless it would pass an unanswered item.
  idx = Math.min(Math.max(0, st.index || 0), ITEMS.length - 1);
  if (idx > f) idx = f;
  show('review'); render();
};
$('total').textContent = ITEMS.length;
$('nboth').textContent = ITEMS.filter(it => it.n === 2).length;
$('resume').textContent = count() ? count() + ' / ' + ITEMS.length + ' items answered' : '';

// Zoom view: tap to enlarge, pinch or +/- to zoom, drag to pan.
let view = {s: 1, x: 0, y: 0}, size = 300, panel = 'outlined';
const stage = $('stage'), zimg = $('zimg');
function apply(){
  const w = stage.clientWidth, h = stage.clientHeight, d = size * view.s;
  if (d <= w) view.x = (w - d) / 2; else view.x = Math.min(0, Math.max(w - d, view.x));
  if (d <= h) view.y = (h - d) / 2; else view.y = Math.min(0, Math.max(h - d, view.y));
  zimg.style.width = size + 'px'; zimg.style.height = size + 'px';
  zimg.style.transform = 'translate(' + view.x + 'px,' + view.y + 'px) scale(' + view.s + ')';
}
function fit(){ size = Math.min(stage.clientWidth, stage.clientHeight) || 300; view = {s: 1, x: 0, y: 0}; apply(); }
function setPanel(p){ panel = p; zimg.src = ITEMS[idx][p]; $('zOut').classList.toggle('on', p === 'outlined'); $('zPlain').classList.toggle('on', p === 'plain'); }
function openZoom(p){ $('zoom').classList.remove('hidden'); setPanel(p); fit(); document.body.style.overflow = 'hidden'; }
function closeZoom(){ $('zoom').classList.add('hidden'); document.body.style.overflow = ''; }
function zoomAt(s, cx, cy){
  s = Math.max(1, Math.min(6, s));
  const k = s / view.s;
  view.x = cx - (cx - view.x) * k; view.y = cy - (cy - view.y) * k; view.s = s; apply();
}
const pointers = new Map();
let start = null, moved = false, pinched = false;
function local(e){ const r = stage.getBoundingClientRect(); return {x: e.clientX - r.left, y: e.clientY - r.top}; }
function snapshot(){
  const p = [...pointers.values()];
  if (p.length === 1) start = {p: p[0], v: {...view}};
  else if (p.length >= 2) start = {dist: Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y), c: {x: (p[0].x + p[1].x) / 2, y: (p[0].y + p[1].y) / 2}, v: {...view}};
}
stage.addEventListener('pointerdown', e => {
  stage.setPointerCapture(e.pointerId);
  if (!pointers.size) { moved = false; pinched = false; }
  pointers.set(e.pointerId, local(e));
  if (pointers.size > 1) pinched = true;
  snapshot();
});
stage.addEventListener('pointermove', e => {
  if (!pointers.has(e.pointerId) || !start) return;
  pointers.set(e.pointerId, local(e));
  const p = [...pointers.values()];
  if (p.length === 1 && start.p) {
    const dx = p[0].x - start.p.x, dy = p[0].y - start.p.y;
    if (Math.hypot(dx, dy) > 6) moved = true;
    view.x = start.v.x + dx; view.y = start.v.y + dy; apply();
  } else if (p.length >= 2 && start.dist) {
    moved = true;
    const c = {x: (p[0].x + p[1].x) / 2, y: (p[0].y + p[1].y) / 2};
    view = {...start.v};
    zoomAt(start.v.s * Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y) / start.dist, start.c.x, start.c.y);
    view.x += c.x - start.c.x; view.y += c.y - start.c.y; apply();
  }
});
let lastTap = 0;
function endPointer(e){
  if (!pointers.has(e.pointerId)) return;
  const p = local(e);
  pointers.delete(e.pointerId);
  if (e.type === 'pointerup' && !moved && !pinched && !pointers.size) {
    const now = Date.now();
    if (now - lastTap < 350) { if (view.s > 1) fit(); else zoomAt(2.5, p.x, p.y); lastTap = 0; }
    else lastTap = now;
  }
  snapshot();
}
stage.addEventListener('pointerup', endPointer);
stage.addEventListener('pointercancel', endPointer);
stage.addEventListener('wheel', e => { e.preventDefault(); const p = local(e); zoomAt(view.s * (e.deltaY < 0 ? 1.2 : 1 / 1.2), p.x, p.y); }, {passive: false});
$('imOut').onclick = () => openZoom('outlined');
$('imPlain').onclick = () => openZoom('plain');
$('zOut').onclick = () => setPanel('outlined');
$('zPlain').onclick = () => setPanel('plain');
$('zPlus').onclick = () => zoomAt(view.s * 1.5, stage.clientWidth / 2, stage.clientHeight / 2);
$('zMinus').onclick = () => zoomAt(view.s / 1.5, stage.clientWidth / 2, stage.clientHeight / 2);
$('zClose').onclick = closeZoom;
window.addEventListener('resize', () => { if (!$('zoom').classList.contains('hidden')) fit(); });
document.addEventListener('keydown', e => {
  if (!$('zoom').classList.contains('hidden')) { if (e.key === 'Escape') closeZoom(); return; }
  if ($('review').classList.contains('hidden')) return;
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const k = e.key.toLowerCase();
  if (k === 'y') answer('yes'); else if (k === 'n') answer('no'); else if (k === 'u') answer('unsure');
  else if (k === 'ArrowRight') $('next').click(); else if (k === 'ArrowLeft') $('prev').click();
});
window.__adj = {items: ITEMS, state: () => st, view: () => view, exportText};
</script>
</body>
</html>
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gp', default=os.path.join(REVIEW, 'guido_blind_v2_20270102.json'))
    ap.add_argument('--claude', default=os.path.join(REVIEW, 'ai_blind_v2_claude.json'))
    ap.add_argument('--codex', default=os.path.join(REVIEW, 'ai_blind_v2_codex.json'))
    ap.add_argument('--page', default=os.path.join(REVIEW, 'blind_review_v2.html'))
    ap.add_argument('--out', default=os.path.join(REVIEW, 'adjudication_v2.html'))
    args = ap.parse_args()
    gp, claude, codex = load(args.gp), load(args.claude), load(args.codex)
    html = open(args.page).read()
    m = re.search(r'const DATA = (\{.*?\});\n', html, re.S)
    images = {it['id']: it for it in json.loads(m.group(1))['items']}
    items = []
    for i, n in select_items(gp, claude, codex):
        it = dict(id=i, n=n, outlined=images[i]['outlined'], plain=images[i]['plain'])
        for name, ex in (('gp', gp), ('claude', claude), ('codex', codex)):
            a, note = split(ex['answers'][i])
            it[name] = dict(a=a, note=note)
        items.append(it)
    data = json.dumps(dict(items=items, fingerprint=fingerprint([it['id'] for it in items])),
                      separators=(',', ':')).replace('<', '\\u003c')
    with open(args.out, 'w') as f:
        f.write(TEMPLATE.replace('/*DATA*/', data))
    print(len(items), 'items;', sum(it['n'] == 2 for it in items), 'with both AI reviewers differing from GP')
    print(args.out, os.path.getsize(args.out), 'bytes')


if __name__ == '__main__':
    main()
