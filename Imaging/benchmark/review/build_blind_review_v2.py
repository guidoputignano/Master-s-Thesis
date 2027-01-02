"""Build the blind review page (blind_review_v2.html): precision verdicts on single objects, then a recall task.

Follows Guido's verdict_session.py design (one object per screen, method hidden, randomised order,
yes / no / unsure) and adds what that design could not measure:
  * precision items from six methods, stratified by method x series (A1, U flow3, U flow5) x agreement
    (supported = at least half of the other methods have a one-to-one partner at IoU >= 0.5), with the
    population size of each stratum stored for weighting;
  * a recall task: central 512 x 512 crops shown without any outline, on which the reviewer taps the centre
    of every cell; recall fields are the 8 benchmark fields that were not in the earlier outline review;
  * a completion state: every item needs an answer, every recall field must be marked done, and the export
    lists whatever is missing.
The hidden key (method, field, label, stratum) is written next to the page as blind_review_v2_key.json,
not inside the page. Page and key contain ETH image crops: keep them local, never commit or upload them.

Usage: python build_blind_review_v2.py [--per-stratum 3] [--seed 20270102]
"""
import os, sys, io, json, base64, argparse, zlib
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries
from skimage.measure import regionprops

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, '/data/eth_images/work')
from agree_lib import iou_pairs
from segment_bench import MASKS, PROJ, watershed_nuclei, inputs, true_px
from consensus import group

OUTDIR = '/workspace/endothelium-paper/imaging/review'
SUB = [l.strip() for l in open('/data/eth_images/work/subset.txt') if l.strip()]
REVIEWED_BEFORE = {  # fields shown with outlines in the earlier phone review
    '0Pa_A1_19dec21_20xA_L2RA_FlatA_seq001', '0Pa_A1_20dec21_20xA_L2RA_FlatA_seq011',
    '1.4Pa_A1_19dec21_20xA_L2RA_FlatA_seq004', '1.4Pa_A1_20dec21_20xA_L2RA_FlatA_seq015',
    '0Pa_A1_19dec21_40x_L2RA_FlatA_seq001', '1.4Pa_A1_19dec21_40x_L2RA_FlatA_seq001',
    '0Pa_U_05mar19_20x_L2RA_Flat_seq002', '1.4Pa_U_05mar19_20x_L2R_Flat_seq003',
    '0Pa_U_03apr19_20x_L2RA_Flat_seq003', '8Pa-1.4Pa_U_03apr19_20x_R2L_Flat_seq011'}
METHODS = ['pipeline_v2_cellpose_cyto3', 'pipeline_v2.1_grown', 'cellpose_sam_junction_nuclei',
           'cellpose_sam_junction_only', 'watershed_cellpose_nuclei', 'ai_consensus']
CROP = (slice(256, 768), slice(256, 768))


def load_methods(key):
    m = dict(np.load(os.path.join(MASKS, key + '.npz')))
    c = dict(np.load(os.path.join(MASKS, key + '_cmp.npz')))
    out = {'pipeline_v2_cellpose_cyto3': m['v2_cells'], 'pipeline_v2.1_grown': m['v21_cells'],
           'watershed_cellpose_nuclei': m['ws_cells'],
           'cellpose_sam_junction_nuclei': c['cpsam_cells'], 'cellpose_sam_junction_only': c['cpsam_junc_only_cells']}
    cp = os.path.join(MASKS, key + '_consensus.npz')
    out['ai_consensus'] = np.load(cp)['consensus'] if os.path.exists(cp) else np.zeros_like(m['v2_cells'])
    return {k: v.astype(np.int32) for k, v in out.items()}


def matched_ids(a, b, thr=0.5):
    ia, ib, iou = iou_pairs(a, b)
    if not len(ia) or not len(ib):
        return set()
    r, c = linear_sum_assignment(-iou)
    return {int(ia[i]) for i, j in zip(r, c) if iou[i, j] >= thr}


def stretch(a, lo=1, hi=99.8):
    a = a.astype(np.float32)
    l, h = np.percentile(a, [lo, hi])
    return np.clip((a - l) / (h - l if h > l else 1), 0, 1)


def composite(p):
    j, n = stretch(p['junc']), stretch(p['nuc'])
    return (np.stack([j, np.clip(j + 0.5 * n, 0, 1), np.clip(j + 0.8 * n, 0, 1)], -1) * 255).astype(np.uint8)


def jpg(arr, q):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, 'JPEG', quality=q, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode(), b.tell()


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode(), b.tell()


def render_item(rgb, lab, rp, um, size=384, quality=80):
    """Square window around the object: plain view and the same view with the object outlined."""
    H, W = lab.shape
    y0b, x0b, y1b, x1b = rp.bbox
    cy, cx = (y0b + y1b) / 2, (x0b + x1b) / 2
    half = max((y1b - y0b) / 2, (x1b - x0b) / 2) + 12.0 / um
    half = max(half, 22.0 / um)
    side = int(min(round(2 * half), H, W))
    y0 = int(np.clip(round(cy - side / 2), 0, H - side))
    x0 = int(np.clip(round(cx - side / 2), 0, W - side))
    crop = rgb[y0:y0 + side, x0:x0 + side]
    m = lab[y0:y0 + side, x0:x0 + side] == rp.label
    plain = Image.fromarray(crop).resize((size, size), Image.LANCZOS)
    out = crop.copy()
    b = find_boundaries(m, mode='outer')
    b = b | np.roll(b, 1, 0) | np.roll(b, 1, 1)
    out[b] = [255, 214, 0]
    outlined = Image.fromarray(out).resize((size, size), Image.LANCZOS)
    # scale bar 10 um
    for im in (plain, outlined):
        d = ImageDraw.Draw(im)
        L = 10.0 / um * size / side
        d.rectangle([12, size - 18, 12 + L, size - 14], fill=(255, 255, 255))
    a, sa = jpg(np.asarray(outlined), quality)
    b_, sb = jpg(np.asarray(plain), quality)
    return a, b_, sa + sb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-stratum', type=int, default=3)
    ap.add_argument('--seed', type=int, default=20270102)
    ap.add_argument('--out', default=os.path.join(OUTDIR, 'blind_review_v2.html'))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    cand = []
    fields = {}
    for key in SUB:
        s, cond, mag = group(key)
        meths = load_methods(key)
        fields[key] = dict(series=s, condition=cond, magnification=mag)
        for mname in METHODS:
            lab = meths[mname]
            others = [o for o in METHODS if o != mname]
            support = {o: matched_ids(lab, meths[o]) for o in others}
            H, W = lab.shape
            for rp in regionprops(lab):
                y0, x0, y1, x1 = rp.bbox
                if y0 == 0 or x0 == 0 or y1 == H or x1 == W:
                    continue  # interior objects only, as in the earlier rounds
                k = sum(int(rp.label) in support[o] for o in others)
                stratum = 'supported' if k >= len(others) / 2 else 'unsupported'
                cand.append(dict(key=key, series=s, condition=cond, magnification=mag, method=mname,
                                 label=int(rp.label), stratum=stratum, n_support=k, area_px=int(rp.area)))
    cand = pd.DataFrame(cand)
    picks = []
    for (mname, s, stratum), g in cand.groupby(['method', 'series', 'stratum']):
        n = min(args.per_stratum, len(g))
        idx = rng.choice(len(g), n, replace=False)
        gg = g.iloc[idx].copy()
        gg['stratum_n'] = len(g)
        picks.append(gg)
    picks = pd.concat(picks).reset_index(drop=True)
    # population per method x series (for weighting across strata)
    pop = cand.groupby(['method', 'series', 'stratum']).size().rename('stratum_n').reset_index()

    items, key_items, total = [], [], 0
    order = rng.permutation(len(picks))
    cache = {}
    for n, i in enumerate(order):
        r = picks.iloc[i]
        if r.key not in cache:
            cache[r.key] = composite(np.load(os.path.join(PROJ, r.key + '.npz')))
        rgb = cache[r.key]
        lab = load_methods(r.key)[r.method]
        rp = [x for x in regionprops(lab) if x.label == r.label][0]
        a, b, sz = render_item(rgb, lab, rp, true_px(r.key))
        total += sz
        iid = f'P{n + 1:03d}'
        items.append(dict(id=iid, outlined=a, plain=b))
        key_items.append(dict(id=iid, key=r.key, series=r.series, condition=r.condition, magnification=r.magnification,
                              method=r.method, label=int(r.label), stratum=r.stratum, stratum_n=int(r.stratum_n),
                              n_support=int(r.n_support), area_px=int(r.area_px)))

    recall, key_recall = [], []
    rkeys = [k for k in SUB if k not in REVIEWED_BEFORE]
    rkeys = [rkeys[i] for i in rng.permutation(len(rkeys))]
    for n, key in enumerate(rkeys):
        p = np.load(os.path.join(PROJ, key + '.npz'))
        rgb = composite(p)[CROP]
        nuc = (stretch(p['nuc'])[CROP] * 255).astype(np.uint8)
        a, sa = jpg(rgb, 84)
        b, sb = jpg(np.stack([nuc] * 3, -1), 84)
        total += sa + sb
        rid = f'R{n + 1:02d}'
        recall.append(dict(id=rid, img=a, nuc=b))
        s, cond, mag = group(key)
        key_recall.append(dict(id=rid, key=key, series=s, condition=cond, magnification=mag,
                               seen_with_outlines_before=False))

    key = dict(format='blind_review_v2_key', seed=args.seed, per_stratum=args.per_stratum,
               precision_items=key_items, recall_fields=key_recall,
               strata_population=pop.to_dict(orient='records'), methods=METHODS)
    keypath = os.path.splitext(args.out)[0] + '_key.json'
    with open(keypath, 'w') as f:
        json.dump(key, f, indent=1)
    data = json.dumps(dict(items=items, recall=recall), separators=(',', ':'))
    html = TEMPLATE.replace('/*DATA*/', data)
    with open(args.out, 'w') as f:
        f.write(html)
    print(len(items), 'precision items,', len(recall), 'recall fields; images', round(total / 1e6, 2), 'MB')
    print(picks.groupby(['method', 'series', 'stratum']).size().to_string())
    print(pop.to_string(index=False))
    print(args.out, round(os.path.getsize(args.out) / 1e6, 2), 'MB; key', keypath)


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>Blind segmentation review</title>
<style>
:root{--bg:#111;--fg:#eee;--mut:#a3a3a3;--acc:#3b82f6;--yes:#22c55e;--no:#ef4444;--uns:#f59e0b}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:900px;margin:0 auto;padding:10px 12px 30px}
h1{font-size:19px;margin:4px 0 6px}
h2{font-size:17px;margin:8px 0}
p{margin:6px 0}
.mut{color:var(--mut)}
button,input,select,textarea{font:inherit;color:var(--fg);background:#2a2a2a;border:1px solid #444;border-radius:8px;padding:8px 12px;min-height:40px}
button{cursor:pointer}
button:disabled{opacity:.4;cursor:default}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
.yes{border-color:var(--yes)} .no{border-color:var(--no)} .uns{border-color:var(--uns)}
button.on.yes,button.yes.on{background:#166534}
button.no.on{background:#991b1b}
button.uns.on{background:#92400e}
button.primary{background:#1d4ed8;border-color:#3b82f6}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.imgs figure{margin:0}
.imgs img{width:100%;height:auto;display:block;background:#000;border-radius:6px}
figcaption{font-size:12px;color:var(--mut);text-align:center}
@media (max-width:520px){.imgs.single{grid-template-columns:1fr}}
.prog{height:8px;background:#2a2a2a;border-radius:4px;overflow:hidden;margin:6px 0}
.prog div{height:100%;background:var(--acc)}
#stage{position:relative;width:100%;max-width:640px;aspect-ratio:1/1;overflow:hidden;background:#000;touch-action:none;user-select:none;-webkit-user-select:none;margin:6px auto}
#view{position:absolute;left:0;top:0;transform-origin:0 0}
#view img,#view canvas{position:absolute;left:0;top:0;width:512px;height:512px}
.tabs{display:flex;gap:4px;overflow-x:auto;padding:4px 0}
.tabs button{min-width:50px;padding:6px 8px}
.tabs button.done{border-color:var(--yes)}
.tabs button.cur{outline:2px solid #fff}
textarea{width:100%;font:12px/1.3 ui-monospace,Menlo,monospace}
.card{background:#1a1a1a;border:1px solid #333;border-radius:10px;padding:10px 12px;margin:10px 0}
.warn{color:#fbbf24}
kbd{border:1px solid #444;border-radius:3px;padding:0 5px;font-size:12px}
#toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);background:#333;padding:8px 14px;border-radius:8px;display:none;z-index:9}
.hidden{display:none!important}
</style>
</head>
<body>
<main>
<div id="start">
  <h1>Blind segmentation review</h1>
  <div class="card">
    <p>This review has two parts. In part 1 you see one outlined object at a time, next to the same crop without the outline, and answer whether the outlined region is exactly one whole cell: yes, no, or unsure. You are not told which method drew the outline, and the order is random.</p>
    <p>In part 2 you see image crops with no outlines and tap the centre of every cell you can see; tap a dot again to remove it. Each crop must be marked done before you move on.</p>
    <p>Answers are saved in this browser. At the end press Export and paste the text into the chat. Please do not skip items: if you cannot decide, answer unsure.</p>
  </div>
  <div class="row"><label for="rev">Reviewer name or initials:</label><input id="rev" maxlength="40" placeholder="e.g. GP"></div>
  <div class="row"><button id="begin" class="primary">Start / continue</button><span id="resume" class="mut"></span></div>
</div>

<div id="part1" class="hidden">
  <div class="row"><b id="pos"></b><span id="cnt" class="mut"></span><span style="margin-left:auto" class="mut" id="who"></span></div>
  <div class="prog"><div id="bar"></div></div>
  <h2>Is the outlined region exactly one whole cell (not part of a cell, not two or more cells)?</h2>
  <div class="imgs" id="imgs">
    <figure><img id="imOut" alt="outlined"><figcaption>outlined object (yellow), bar 10 &micro;m</figcaption></figure>
    <figure><img id="imPlain" alt="plain"><figcaption>same crop, no outline</figcaption></figure>
  </div>
  <div class="row">
    <button id="aYes" class="yes">Yes <kbd>Y</kbd></button>
    <button id="aNo" class="no">No <kbd>N</kbd></button>
    <button id="aUns" class="uns">Unsure <kbd>U</kbd></button>
  </div>
  <div class="row"><input id="note1" placeholder="optional note" style="flex:1"></div>
  <div class="row"><button id="prev1">&larr; previous</button><button id="next1">next &rarr;</button>
    <button id="nextUn">go to next unanswered</button><button id="sideBy">toggle side-by-side</button></div>
  <p id="msg1" class="warn"></p>
</div>

<div id="part2" class="hidden">
  <div class="row"><b>Part 2: tap every cell</b><span id="cnt2" class="mut"></span></div>
  <p class="mut">Tap the centre of every cell in the crop, including cells cut by the edge if most of the cell is inside. Tap a dot again to remove it. Pinch or use +/&minus; to zoom, drag to pan. Use the nuclei view if it helps.</p>
  <div class="tabs" id="rtabs"></div>
  <div id="stage"><div id="view"><img id="rimg" alt=""><img id="rnuc" alt="" class="hidden"><canvas id="rov" width="512" height="512"></canvas></div></div>
  <div class="row">
    <button id="zout">&minus;</button><button id="zin">+</button><button id="zfit">Fit</button>
    <button id="rnuctog">Nuclei only</button><button id="rundo">Undo</button>
    <span id="rdots" class="mut"></span>
  </div>
  <div class="row"><input id="note2" placeholder="optional note on this crop" style="flex:1"></div>
  <div class="row"><button id="rdone" class="primary">Done with this crop (all visible cells tapped)</button><button id="rnext">next crop &rarr;</button></div>
  <p id="msg2" class="warn"></p>
</div>

<div id="finish" class="hidden">
  <h2>Finish and export</h2>
  <div id="summary" class="card"></div>
  <div class="row"><button id="exp" class="primary">Export answers</button><button id="copy">Copy</button><button id="back2">back to part 2</button><button id="back1">back to part 1</button></div>
  <textarea id="export" rows="8" readonly placeholder="export text appears here"></textarea>
</div>
<div id="toast"></div>
</main>
<script>
const DATA = /*DATA*/;
const ITEMS = DATA.items, RECALL = DATA.recall;
const KEY = 'blind_review_v2';
let st = load();
function load(){ let s = {}; try { s = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch(e) {} 
  s.answers = s.answers || {}; s.recall = s.recall || {}; s.reviewer = s.reviewer || ''; s.phase = s.phase || 'start';
  for (const r of RECALL) if (!s.recall[r.id]) s.recall[r.id] = {dots: [], done: false, note: ''};
  return s; }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(st)); } catch(e) {} }
const $ = id => document.getElementById(id);
function show(id){ for (const s of ['start','part1','part2','finish']) $(s).classList.toggle('hidden', s !== id); window.scrollTo(0,0); }
let toastT; function toast(m){ const t = $('toast'); t.textContent = m; t.style.display = 'block'; clearTimeout(toastT); toastT = setTimeout(() => t.style.display = 'none', 2200); }

// ---------- start
$('rev').value = st.reviewer;
function answeredCount(){ return ITEMS.filter(it => st.answers[it.id] && st.answers[it.id].a).length; }
function doneRecall(){ return RECALL.filter(r => st.recall[r.id].done).length; }
$('resume').textContent = (answeredCount() || doneRecall()) ? `${answeredCount()} / ${ITEMS.length} items answered, ${doneRecall()} / ${RECALL.length} crops done` : '';
$('begin').onclick = () => {
  const v = $('rev').value.trim();
  if (!v) { toast('Please enter your name or initials'); $('rev').focus(); return; }
  st.reviewer = v; save();
  if (answeredCount() < ITEMS.length) startPart1(); else if (doneRecall() < RECALL.length) startPart2(); else showFinish();
};

// ---------- part 1
let i1 = 0;
function startPart1(){ show('part1'); const f = ITEMS.findIndex(it => !(st.answers[it.id] && st.answers[it.id].a)); go1(f < 0 ? 0 : f); }
function go1(j){ i1 = Math.max(0, Math.min(ITEMS.length - 1, j)); const it = ITEMS[i1];
  $('imOut').src = it.outlined; $('imPlain').src = it.plain;
  const r = st.answers[it.id] || {};
  $('aYes').classList.toggle('on', r.a === 'yes'); $('aNo').classList.toggle('on', r.a === 'no'); $('aUns').classList.toggle('on', r.a === 'unsure');
  $('note1').value = r.note || '';
  $('pos').textContent = `Part 1 · item ${i1 + 1} / ${ITEMS.length}`; $('cnt').textContent = `· ${answeredCount()} answered`;
  $('who').textContent = st.reviewer;
  $('bar').style.width = (100 * answeredCount() / ITEMS.length) + '%'; $('msg1').textContent = '';
}
function answer(a){ const it = ITEMS[i1]; st.answers[it.id] = st.answers[it.id] || {}; st.answers[it.id].a = a; save();
  if (i1 < ITEMS.length - 1) go1(i1 + 1);
  else if (answeredCount() === ITEMS.length) startPart2();
  else { go1(i1); $('msg1').textContent = `${ITEMS.length - answeredCount()} items are still unanswered. Use "go to next unanswered".`; }
}
$('aYes').onclick = () => answer('yes'); $('aNo').onclick = () => answer('no'); $('aUns').onclick = () => answer('unsure');
$('prev1').onclick = () => go1(i1 - 1);
$('next1').onclick = () => {
  const it = ITEMS[i1];
  if (!(st.answers[it.id] && st.answers[it.id].a)) { $('msg1').textContent = 'Please answer this item (yes, no or unsure) before moving on.'; return; }
  if (i1 < ITEMS.length - 1) go1(i1 + 1);
  else if (answeredCount() === ITEMS.length) startPart2();
  else $('msg1').textContent = `${ITEMS.length - answeredCount()} items are still unanswered. Use "go to next unanswered".`;
};
$('nextUn').onclick = () => { const f = ITEMS.findIndex(it => !(st.answers[it.id] && st.answers[it.id].a)); if (f < 0) { if (doneRecall() < RECALL.length) startPart2(); else showFinish(); } else go1(f); };
$('note1').oninput = () => { const it = ITEMS[i1]; st.answers[it.id] = st.answers[it.id] || {}; st.answers[it.id].note = $('note1').value; save(); };
$('sideBy').onclick = () => $('imgs').classList.toggle('single');
if (window.innerWidth <= 520) $('imgs').classList.add('single');
document.addEventListener('keydown', e => {
  if ($('part1').classList.contains('hidden')) return;
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const k = e.key.toLowerCase();
  if (k === 'y') answer('yes'); else if (k === 'n') answer('no'); else if (k === 'u') answer('unsure');
  else if (e.key === 'ArrowLeft') $('prev1').click(); else if (e.key === 'ArrowRight') $('next1').click();
});

// ---------- part 2
const N = 512;
let i2 = 0, view = {s: 1, tx: 0, ty: 0}, nucOnly = false;
const undoStack = [];
const stage = $('stage'), viewEl = $('view'), rov = $('rov'), ctx = rov.getContext('2d');
function startPart2(){ show('part2'); buildRTabs(); const f = RECALL.findIndex(r => !st.recall[r.id].done); go2(f < 0 ? 0 : f); }
function buildRTabs(){ const t = $('rtabs'); t.innerHTML = ''; RECALL.forEach((r, i) => { const b = document.createElement('button'); b.textContent = r.id; b.onclick = () => {
  if (!st.recall[RECALL[i2].id].done && i !== i2) { $('msg2').textContent = 'Mark this crop done before moving to another one.'; return; }
  go2(i); }; t.appendChild(b); }); }
function refreshRTabs(){ [...$('rtabs').children].forEach((b, i) => { b.classList.toggle('done', st.recall[RECALL[i].id].done); b.classList.toggle('cur', i === i2); });
  $('cnt2').textContent = `· crop ${i2 + 1} / ${RECALL.length} · ${doneRecall()} done`; }
function go2(i){ i2 = i; const r = RECALL[i2]; $('rimg').src = r.img; $('rnuc').src = r.nuc; $('note2').value = st.recall[r.id].note || '';
  $('rdone').textContent = st.recall[r.id].done ? 'Done ✓ (tap to reopen)' : 'Done with this crop (all visible cells tapped)';
  $('msg2').textContent = ''; refreshRTabs(); setTimeout(fit, 0); }
function fit(){ const b = stage.getBoundingClientRect(); view.s = Math.min(b.width, b.height) / N; view.tx = (b.width - N * view.s) / 2; view.ty = (b.height - N * view.s) / 2; apply(); }
function clampView(){ const b = stage.getBoundingClientRect(); const w = N * view.s;
  if (w <= b.width) view.tx = (b.width - w) / 2; else view.tx = Math.min(0, Math.max(b.width - w, view.tx));
  if (w <= b.height) view.ty = (b.height - w) / 2; else view.ty = Math.min(b.height - w, Math.max(b.height - w, view.ty)); }
function apply(){ clampView(); viewEl.style.transform = `translate(${view.tx}px,${view.ty}px) scale(${view.s})`; drawDots(); }
function zoomAt(f, cx, cy){ const b = stage.getBoundingClientRect(); if (cx === undefined) { cx = b.width / 2; cy = b.height / 2; }
  const fs = Math.min(b.width, b.height) / N; const ns = Math.max(fs, Math.min(fs * 12, view.s * f));
  const ix = (cx - view.tx) / view.s, iy = (cy - view.ty) / view.s; view.s = ns; view.tx = cx - ix * ns; view.ty = cy - iy * ns; apply(); }
function drawDots(){ const r = RECALL[i2], s = st.recall[r.id]; ctx.clearRect(0, 0, N, N);
  const px = 1 / view.s;
  s.dots.forEach(d => { ctx.beginPath(); ctx.arc(d[0], d[1], 5 * px, 0, 2 * Math.PI); ctx.fillStyle = 'rgba(56,189,248,0.85)'; ctx.fill();
    ctx.lineWidth = 1.5 * px; ctx.strokeStyle = '#fff'; ctx.stroke(); });
  $('rdots').textContent = `${s.dots.length} cells tapped`;
}
function tapAt(sx, sy){ const ix = (sx - view.tx) / view.s, iy = (sy - view.ty) / view.s; if (ix < 0 || iy < 0 || ix >= N || iy >= N) return;
  const s = st.recall[RECALL[i2].id]; undoStack.push({id: RECALL[i2].id, dots: JSON.stringify(s.dots)});
  const tol = 12 / view.s; let hit = -1, best = tol;
  s.dots.forEach((d, i) => { const dd = Math.hypot(d[0] - ix, d[1] - iy); if (dd <= best) { best = dd; hit = i; } });
  if (hit >= 0) s.dots.splice(hit, 1); else s.dots.push([Math.round(ix * 10) / 10, Math.round(iy * 10) / 10]);
  if (s.done) { s.done = false; $('rdone').textContent = 'Done with this crop (all visible cells tapped)'; refreshRTabs(); }
  save(); drawDots(); }
const pts = new Map(); let gesture = null;
stage.addEventListener('pointerdown', e => { stage.setPointerCapture(e.pointerId); pts.set(e.pointerId, {x: e.clientX, y: e.clientY});
  if (pts.size === 1) gesture = {type: 'tap', x0: e.clientX, y0: e.clientY, tx: view.tx, ty: view.ty, moved: false, t0: Date.now()};
  else if (pts.size === 2) { const [a, b] = [...pts.values()]; gesture = {type: 'pinch', d0: Math.hypot(a.x-b.x, a.y-b.y), s0: view.s, mx: (a.x+b.x)/2, my: (a.y+b.y)/2, tx: view.tx, ty: view.ty}; } });
stage.addEventListener('pointermove', e => { if (!pts.has(e.pointerId) || !gesture) return; pts.set(e.pointerId, {x: e.clientX, y: e.clientY});
  const b = stage.getBoundingClientRect();
  if (gesture.type === 'pinch' && pts.size >= 2) { const [a, c] = [...pts.values()]; const d = Math.hypot(a.x-c.x, a.y-c.y);
    const mx = (a.x+c.x)/2 - b.left, my = (a.y+c.y)/2 - b.top; const fs = Math.min(b.width, b.height) / N;
    const ns = Math.max(fs, Math.min(fs * 12, gesture.s0 * d / gesture.d0)); const gx = gesture.mx - b.left, gy = gesture.my - b.top;
    const ix = (gx - gesture.tx) / gesture.s0, iy = (gy - gesture.ty) / gesture.s0; view.s = ns; view.tx = mx - ix * ns; view.ty = my - iy * ns; apply(); }
  else if (pts.size === 1) { const dx = e.clientX - gesture.x0, dy = e.clientY - gesture.y0; if (Math.hypot(dx, dy) > 8) gesture.moved = true;
    if (gesture.moved) { view.tx = gesture.tx + dx; view.ty = gesture.ty + dy; apply(); } } });
function endPointer(e){ if (!pts.has(e.pointerId)) return; pts.delete(e.pointerId);
  if (gesture && gesture.type === 'tap' && !gesture.moved && e.type === 'pointerup' && Date.now() - gesture.t0 < 600) { const b = stage.getBoundingClientRect(); tapAt(e.clientX - b.left, e.clientY - b.top); }
  if (pts.size === 1) { const p = [...pts.values()][0]; gesture = {type: 'pan', x0: p.x, y0: p.y, tx: view.tx, ty: view.ty, moved: true}; } else if (pts.size === 0) gesture = null; }
stage.addEventListener('pointerup', endPointer); stage.addEventListener('pointercancel', endPointer);
stage.addEventListener('wheel', e => { e.preventDefault(); const b = stage.getBoundingClientRect(); zoomAt(e.deltaY < 0 ? 1.2 : 1/1.2, e.clientX - b.left, e.clientY - b.top); }, {passive: false});
$('zin').onclick = () => zoomAt(1.6); $('zout').onclick = () => zoomAt(1/1.6); $('zfit').onclick = fit;
$('rnuctog').onclick = () => { nucOnly = !nucOnly; $('rnuc').classList.toggle('hidden', !nucOnly); $('rimg').classList.toggle('hidden', nucOnly); $('rnuctog').classList.toggle('primary', nucOnly); };
$('rundo').onclick = () => { const u = undoStack.pop(); if (!u) return toast('Nothing to undo'); st.recall[u.id].dots = JSON.parse(u.dots); save();
  const i = RECALL.findIndex(r => r.id === u.id); if (i !== i2) go2(i); else drawDots(); };
$('note2').oninput = () => { st.recall[RECALL[i2].id].note = $('note2').value; save(); };
$('rdone').onclick = () => { const s = st.recall[RECALL[i2].id];
  if (s.done) { s.done = false; save(); go2(i2); return; }
  if (s.dots.length === 0 && !confirm('No cells tapped on this crop. Mark it done anyway?')) return;
  s.done = true; save();
  const f = RECALL.findIndex(r => !r.done && !st.recall[r.id].done);
  if (f >= 0) go2(f); else showFinish();
};
$('rnext').onclick = () => { if (!st.recall[RECALL[i2].id].done) { $('msg2').textContent = 'Press "Done with this crop" before moving on.'; return; }
  if (i2 < RECALL.length - 1) go2(i2 + 1); else showFinish(); };
window.addEventListener('resize', () => { if (!$('part2').classList.contains('hidden')) fit(); });

// ---------- finish
function showFinish(){ show('finish');
  const un = ITEMS.filter(it => !(st.answers[it.id] && st.answers[it.id].a)).map(it => it.id);
  const ur = RECALL.filter(r => !st.recall[r.id].done).map(r => r.id);
  $('summary').innerHTML = `<p>Reviewer: <b>${st.reviewer || '(not set)'}</b></p>` +
    `<p>Part 1: ${answeredCount()} / ${ITEMS.length} answered${un.length ? ' · <span class="warn">unanswered: ' + un.join(', ') + '</span>' : ''}</p>` +
    `<p>Part 2: ${doneRecall()} / ${RECALL.length} crops done${ur.length ? ' · <span class="warn">not done: ' + ur.join(', ') + '</span>' : ''}</p>` +
    (un.length || ur.length ? '<p class="warn">The export will list the missing items. You can still export and continue later.</p>' : '<p>Everything is answered.</p>');
}
function exportText(){
  const out = {format: 'blind_review_v2', reviewer: st.reviewer, exported: new Date().toISOString(),
    coord: 'recall dots: crop pixels, x=column, y=row, origin top-left',
    answers: {}, recall: {},
    unanswered: ITEMS.filter(it => !(st.answers[it.id] && st.answers[it.id].a)).map(it => it.id),
    recall_not_done: RECALL.filter(r => !st.recall[r.id].done).map(r => r.id)};
  for (const it of ITEMS) { const r = st.answers[it.id] || {}; out.answers[it.id] = r.a ? (r.note ? {a: r.a, note: r.note} : r.a) : null; }
  for (const r of RECALL) { const s = st.recall[r.id]; out.recall[r.id] = {done: !!s.done, dots: s.dots, note: s.note || ''}; }
  out.complete = out.unanswered.length === 0 && out.recall_not_done.length === 0;
  return JSON.stringify(out);
}
$('exp').onclick = () => { const t = exportText(); $('export').value = t; copyText(t); };
$('copy').onclick = () => { if (!$('export').value) $('export').value = exportText(); copyText($('export').value); };
$('back2').onclick = startPart2; $('back1').onclick = startPart1;
function copyText(t){ const done = () => toast('Copied. Paste it into the chat.');
  const fb = () => { const ta = $('export'); ta.focus(); ta.select(); let ok = false; try { ok = document.execCommand('copy'); } catch(e) {} toast(ok ? 'Copied. Paste it into the chat.' : 'Select the text below and copy it.'); };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(t).then(done, fb); else fb(); }

show('start');
window.__blind = {state: () => st, view: () => view, exportText, ITEMS, RECALL, go1: j => { show('part1'); go1(j); }, startPart2};
</script>
</body>
</html>
'''

if __name__ == '__main__':
    main()
