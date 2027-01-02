"""Build the self-contained phone review page for yes/no validation of the AI cell masks.

Reads the local annotation crops (/data/eth_images/annotation) and the local method masks
(/data/eth_images/work/masks) and writes one HTML file with every image embedded as base64.
The HTML contains ETH image crops and label maps: keep it local, never commit or upload it.

Reference shown per field:
  F01-F08  AI consensus (micro-SAM + micro-SAM 2, IoU >= 0.5, intersection)
  F09      pipeline v2 (Cellpose cyto3): the flow5 consensus is empty here and Cellpose-SAM
           junction+nuclei breaks the cells into small fragments
  F10      Cellpose-SAM (junctions + nuclei)

Usage: python build_review_html.py [--out /workspace/endothelium-paper/imaging/review/cell_review.html]
"""
import os, io, json, base64, argparse, csv
import numpy as np, tifffile
from PIL import Image
from skimage.segmentation import find_boundaries
from skimage.measure import regionprops

ANN = '/data/eth_images/annotation'
MASKS = '/data/eth_images/work/masks'
CROP = (slice(256, 768), slice(256, 768))
SOURCES = {  # field -> (source key, human label)
}
for i in range(1, 9):
    SOURCES[f'F{i:02d}'] = ('ai_consensus', 'AI consensus (micro-SAM + micro-SAM 2)')
SOURCES['F09'] = ('pipeline_v2', 'pipeline v2 (Cellpose cyto3) - consensus empty on this flow5 field')
SOURCES['F10'] = ('cellpose_sam_junction_nuclei', 'Cellpose-SAM (junctions + nuclei) - consensus sparse on this flow5 field')


def stretch8(a, plo=1, phi=99.8):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [plo, phi])
    return (np.clip((a - lo) / (hi - lo if hi > lo else 1), 0, 1) * 255).astype(np.uint8)


def jpg_b64(rgb, q):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, 'JPEG', quality=q, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def png_b64(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def labels_for(fid, key):
    src = SOURCES[fid][0]
    d = os.path.join(ANN, fid)
    if src == 'ai_consensus':
        return tifffile.imread(os.path.join(d, f'{fid}_crop_consensus_to_correct.tif')).astype(np.int32)
    if src == 'pipeline_v2':
        return np.load(os.path.join(MASKS, key + '.npz'))['v2_cells'][CROP].astype(np.int32)
    if src == 'cellpose_sam_junction_nuclei':
        return np.load(os.path.join(MASKS, key + '_cmp.npz'))['cpsam_cells'][CROP].astype(np.int32)
    raise ValueError(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/workspace/endothelium-paper/imaging/review/cell_review.html')
    ap.add_argument('--quality', type=int, default=82)
    args = ap.parse_args()
    man = {r['field_id']: r for r in csv.DictReader(open(os.path.join(ANN, 'manifest.csv')))}
    fields = []
    for fid in sorted(man):
        r = man[fid]
        d = os.path.join(ANN, fid)
        j = stretch8(tifffile.imread(os.path.join(d, f'{fid}_crop_junctions.tif')))
        n = stretch8(tifffile.imread(os.path.join(d, f'{fid}_crop_nuclei.tif')))
        lab = labels_for(fid, r['key'])
        assert lab.max() < 65535
        H, W = lab.shape
        # junction image: grey
        jrgb = np.stack([j] * 3, -1)
        # nuclei overlay: junctions grey, nuclei in cyan-blue
        nn = n.astype(np.float32) / 255
        jj = j.astype(np.float32) / 255
        ov = np.stack([jj * (1 - 0.6 * nn), np.clip(jj + 0.55 * nn, 0, 1), np.clip(jj + 0.9 * nn, 0, 1)], -1)
        ov = (ov * 255).astype(np.uint8)
        # outlines, drawn just outside each cell
        ob = find_boundaries(lab, mode='outer') & (lab == 0)
        outl = np.zeros((H, W, 4), np.uint8)
        outl[ob] = [255, 214, 0, 255]
        # label map encoded in R (low byte) and G (high byte)
        lm = np.zeros((H, W, 3), np.uint8)
        lm[..., 0] = lab & 255
        lm[..., 1] = (lab >> 8) & 255
        cells = []
        for rp in regionprops(lab):
            cy, cx = rp.centroid
            cells.append([int(rp.label), round(float(cx), 1), round(float(cy), 1), int(rp.area)])
        fields.append(dict(
            id=fid, key=r['key'], series=r['series'], condition=r['condition'], magnification=r['magnification'],
            source=SOURCES[fid][0], source_label=SOURCES[fid][1], width=W, height=H, cells=cells,
            img_j=jpg_b64(jrgb, args.quality), img_n=jpg_b64(ov, args.quality),
            img_o=png_b64(outl), img_l=png_b64(lm)))
        print(fid, SOURCES[fid][0], len(cells), 'cells')
    html = TEMPLATE.replace('/*DATA*/', json.dumps(fields, separators=(',', ':')))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(html)
    print(args.out, round(os.path.getsize(args.out) / 1e6, 2), 'MB')


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>Cell mask review</title>
<style>
:root{--bg:#111;--fg:#eee;--mut:#aaa;--acc:#3b82f6;--bad:#ef4444;--ms:#f59e0b;--ok:#22c55e}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
header{padding:10px 12px 6px}
h1{font-size:18px;margin:0 0 6px}
.instr{color:#ddd;font-size:14px;margin:0 0 6px}
.bar{display:flex;gap:6px;align-items:center;flex-wrap:wrap;padding:6px 10px;background:#1b1b1b;border-bottom:1px solid #333}
button,select{font:inherit;color:var(--fg);background:#2a2a2a;border:1px solid #444;border-radius:8px;padding:7px 10px;min-height:38px}
button.on{background:var(--acc);border-color:var(--acc)}
button.good{background:#166534;border-color:#22c55e}
.tabs{display:flex;gap:4px;overflow-x:auto;padding:6px 10px;background:#161616}
.tabs button{min-width:52px;padding:6px 8px;position:relative}
.tabs button.done::after{content:"";position:absolute;right:4px;top:4px;width:7px;height:7px;border-radius:50%;background:var(--ok)}
.tabs button.cur{outline:2px solid #fff}
#meta{padding:6px 12px;font-size:13px;color:var(--mut)}
#meta b{color:#fde047}
#stage{position:relative;width:100vw;height:min(100vw, 70vh);overflow:hidden;background:#000;touch-action:none;user-select:none;-webkit-user-select:none}
#view{position:absolute;left:0;top:0;transform-origin:0 0}
#view img,#view canvas{position:absolute;left:0;top:0;width:512px;height:512px;image-rendering:pixelated}
#ov{pointer-events:none}
.tools{display:flex;gap:6px;flex-wrap:wrap;padding:8px 10px;align-items:center}
.legend{padding:0 12px 6px;font-size:13px;color:var(--mut)}
.legend span{display:inline-block;margin-right:10px}
.sw{display:inline-block;width:11px;height:11px;border-radius:3px;vertical-align:-1px;margin-right:3px}
textarea{width:calc(100% - 20px);margin:4px 10px;background:#1c1c1c;color:#eee;border:1px solid #444;border-radius:8px;padding:6px;font:inherit}
#notes{height:54px}
#export{height:180px;font:12px/1.3 ui-monospace,Menlo,monospace}
.prog{margin-left:auto;font-size:13px;color:#ccc}
#toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);background:#333;padding:8px 14px;border-radius:8px;display:none;z-index:9}
small{color:var(--mut)}
</style>
</head>
<body>
<header>
<h1>Cell mask review</h1>
<p class="instr">Each field shows the junction image with the outlines of the cells found by the AI, numbered. Tap a cell once to mark it wrong (red), twice to mark it merged or split (orange), and a third time to clear it. Tap an empty spot to mark a cell the AI missed (blue cross; tap the cross again to remove it). Use +/&minus; or pinch to zoom and drag to pan; when you are done with a field press "All reviewed", then press Export at the end and paste the text into the chat.</p>
</header>
<div class="tabs" id="tabs"></div>
<div class="bar">
  <button id="prev">&lsaquo;</button>
  <select id="sel"></select>
  <button id="next">&rsaquo;</button>
  <span class="prog" id="prog"></span>
</div>
<div id="meta"></div>
<div id="stage"><div id="view">
  <img id="imj" alt=""><img id="imn" alt="" style="display:none">
  <img id="imo" alt="">
  <canvas id="ov" width="512" height="512"></canvas>
</div></div>
<div class="tools">
  <button id="zout">&minus;</button><button id="zin">+</button><button id="zfit">Fit</button>
  <button id="tnuc">Nuclei</button><button id="tnum" class="on">Numbers</button><button id="tout" class="on">Outlines</button>
  <button id="undo">Undo</button>
</div>
<div class="legend">
  <span><i class="sw" style="background:#ffd600"></i>AI outline</span>
  <span><i class="sw" style="background:#ef4444"></i>wrong</span>
  <span><i class="sw" style="background:#f59e0b"></i>merged/split</span>
  <span><i class="sw" style="background:#38bdf8"></i>missed cell</span>
  <span id="counts"></span>
</div>
<div class="tools">
  <button id="allgood" class="good">All reviewed / all good</button>
  <button id="clearf">Clear this field</button>
</div>
<textarea id="notes" placeholder="Notes on this field (optional)"></textarea>
<div class="tools">
  <button id="exp" style="background:#1d4ed8;border-color:#3b82f6">Export results</button>
  <button id="copy">Copy</button>
  <small id="expinfo"></small>
</div>
<textarea id="export" readonly placeholder="The export text will appear here"></textarea>
<div id="toast"></div>
<script>
const FIELDS = /*DATA*/;
const KEY = 'cell_review_v1';
const N = 512;
let state = load();
let cur = 0;
let view = {s: 1, tx: 0, ty: 0};
let showNums = true, showOut = true, showNuc = false;
const undoStack = [];

function load(){
  let s = {};
  try { s = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch(e) { s = {}; }
  for (const f of FIELDS) {
    if (!s[f.id]) s[f.id] = {wrong: [], merged_split: [], missed: [], reviewed: false, notes: ''};
  }
  return s;
}
function save(){ try { localStorage.setItem(KEY, JSON.stringify(state)); } catch(e) {} }

// label map
const labelMaps = {};
function getLabels(f, cb){
  if (labelMaps[f.id]) return cb(labelMaps[f.id]);
  const im = new Image();
  im.onload = () => {
    const c = document.createElement('canvas'); c.width = f.width; c.height = f.height;
    const g = c.getContext('2d', {willReadFrequently: true});
    g.drawImage(im, 0, 0);
    const d = g.getImageData(0, 0, f.width, f.height).data;
    const L = new Int32Array(f.width * f.height);
    for (let i = 0; i < L.length; i++) L[i] = d[4*i] + 256 * d[4*i+1];
    labelMaps[f.id] = L; cb(L);
  };
  im.src = f.img_l;
}

const $ = id => document.getElementById(id);
const stage = $('stage'), viewEl = $('view'), ov = $('ov'), ctx = ov.getContext('2d');

function buildNav(){
  const tabs = $('tabs'), sel = $('sel');
  FIELDS.forEach((f, i) => {
    const b = document.createElement('button'); b.textContent = f.id; b.dataset.i = i;
    b.onclick = () => go(i); tabs.appendChild(b);
    const o = document.createElement('option'); o.value = i; o.textContent = f.id + ' (' + f.series + ', ' + f.condition + ')'; sel.appendChild(o);
  });
  sel.onchange = () => go(+sel.value);
  $('prev').onclick = () => go(Math.max(0, cur - 1));
  $('next').onclick = () => go(Math.min(FIELDS.length - 1, cur + 1));
}
function refreshNav(){
  let done = 0;
  [...$('tabs').children].forEach((b, i) => {
    const st = state[FIELDS[i].id];
    b.classList.toggle('done', !!st.reviewed); b.classList.toggle('cur', i === cur);
    if (st.reviewed) done++;
  });
  $('sel').value = cur;
  $('prog').textContent = done + ' / ' + FIELDS.length + ' reviewed';
}

function go(i){
  cur = i;
  const f = FIELDS[cur], st = state[f.id];
  $('imj').src = f.img_j; $('imn').src = f.img_n; $('imo').src = f.img_o;
  $('imn').style.display = showNuc ? '' : 'none'; $('imj').style.display = showNuc ? 'none' : '';
  $('notes').value = st.notes || '';
  $('meta').innerHTML = '<b>' + f.id + '</b> &middot; ' + f.series + ' &middot; ' + f.condition + ' &middot; ' + f.magnification +
    ' &middot; ' + f.cells.length + ' outlined cells<br>Outlines shown: <b>' + f.source_label + '</b>';
  getLabels(f, () => {});
  fit();
  refreshNav();
}

function fit(){
  const r = stage.getBoundingClientRect();
  view.s = Math.min(r.width, r.height) / N;
  view.tx = (r.width - N * view.s) / 2; view.ty = (r.height - N * view.s) / 2;
  apply();
}
function clampView(){
  const r = stage.getBoundingClientRect();
  const w = N * view.s, h = N * view.s;
  if (w <= r.width) view.tx = (r.width - w) / 2; else view.tx = Math.min(0, Math.max(r.width - w, view.tx));
  if (h <= r.height) view.ty = (r.height - h) / 2; else view.ty = Math.min(0, Math.max(r.height - h, view.ty));
}
function apply(){
  clampView();
  viewEl.style.transform = 'translate(' + view.tx + 'px,' + view.ty + 'px) scale(' + view.s + ')';
  draw();
}
function zoomAt(factor, cx, cy){
  const r = stage.getBoundingClientRect();
  if (cx === undefined) { cx = r.width / 2; cy = r.height / 2; }
  const fitS = Math.min(r.width, r.height) / N;
  const ns = Math.max(fitS, Math.min(fitS * 12, view.s * factor));
  const ix = (cx - view.tx) / view.s, iy = (cy - view.ty) / view.s;
  view.s = ns; view.tx = cx - ix * ns; view.ty = cy - iy * ns;
  apply();
}

function cellState(st, id){
  if (st.wrong.includes(id)) return 'wrong';
  if (st.merged_split.includes(id)) return 'ms';
  return 'ok';
}

function draw(){
  const f = FIELDS[cur], st = state[f.id];
  ctx.clearRect(0, 0, N, N);
  // outlines of flagged cells: redraw from label map in colour
  const L = labelMaps[f.id];
  if (L && (st.wrong.length || st.merged_split.length)) {
    const img = ctx.createImageData(N, N);
    const W = f.width;
    const flag = new Map();
    st.wrong.forEach(id => flag.set(id, [239, 68, 68]));
    st.merged_split.forEach(id => flag.set(id, [245, 158, 11]));
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const l = L[y*W + x]; if (!l) continue;
      const c = flag.get(l); if (!c) continue;
      const k = 4 * (y*N + x);
      img.data[k] = c[0]; img.data[k+1] = c[1]; img.data[k+2] = c[2]; img.data[k+3] = 95;
      // border highlight
      const edge = (x>0 && L[y*W+x-1]!==l) || (x<W-1 && L[y*W+x+1]!==l) || (y>0 && L[(y-1)*W+x]!==l) || (y<N-1 && L[(y+1)*W+x]!==l) || x===0 || y===0 || x===W-1 || y===N-1;
      if (edge) img.data[k+3] = 255;
    }
    // put on temp canvas then draw
    if (!draw.tmp) draw.tmp = document.createElement('canvas');
    draw.tmp.width = N; draw.tmp.height = N;
    draw.tmp.getContext('2d').putImageData(img, 0, 0);
    ctx.drawImage(draw.tmp, 0, 0);
  }
  // sizes in image pixels that stay roughly constant on screen
  const px = 1 / view.s; // one screen pixel in image pixels
  if (showNums) {
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const fs = Math.max(7, 11 * px);
    ctx.font = 'bold ' + fs + 'px sans-serif';
    for (const c of f.cells) {
      const cs = cellState(st, c[0]);
      ctx.lineWidth = 3 * px; ctx.strokeStyle = 'rgba(0,0,0,0.85)';
      ctx.fillStyle = cs === 'wrong' ? '#fca5a5' : cs === 'ms' ? '#fcd34d' : '#ffffff';
      ctx.strokeText(c[0], c[1], c[2]); ctx.fillText(c[0], c[1], c[2]);
    }
  }
  st.missed.forEach((m, i) => {
    const r = 9 * px;
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.5 * px;
    ctx.beginPath(); ctx.arc(m[0], m[1], r, 0, 2*Math.PI); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(m[0]-r*1.5, m[1]); ctx.lineTo(m[0]+r*1.5, m[1]);
    ctx.moveTo(m[0], m[1]-r*1.5); ctx.lineTo(m[0], m[1]+r*1.5); ctx.stroke();
  });
  $('counts').textContent = 'wrong ' + st.wrong.length + ', merged/split ' + st.merged_split.length + ', missed ' + st.missed.length + (st.reviewed ? ', reviewed' : '');
}

function snapshot(){
  const f = FIELDS[cur];
  undoStack.push({id: f.id, s: JSON.stringify(state[f.id])});
  if (undoStack.length > 100) undoStack.shift();
}

function handleTap(sx, sy){
  const f = FIELDS[cur], st = state[f.id];
  const ix = (sx - view.tx) / view.s, iy = (sy - view.ty) / view.s;
  if (ix < 0 || iy < 0 || ix >= f.width || iy >= f.height) return;
  getLabels(f, L => {
    // missed marker hit? radius ~14 screen px
    const tol = 14 / view.s;
    let hit = -1, best = tol;
    st.missed.forEach((m, i) => { const d = Math.hypot(m[0] - ix, m[1] - iy); if (d <= best) { best = d; hit = i; } });
    if (hit >= 0) { snapshot(); st.missed.splice(hit, 1); save(); draw(); return; }
    const x = Math.floor(ix), y = Math.floor(iy);
    let lab = L[y * f.width + x];
    if (lab === 0) {
      let bd = 99;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= f.width || yy >= f.height) continue;
        const l = L[yy * f.width + xx]; const d = Math.hypot(dx, dy);
        if (l > 0 && d <= 2.5 && d < bd) { bd = d; lab = l; }
      }
    }
    snapshot();
    if (lab > 0) {
      const cs = cellState(st, lab);
      st.wrong = st.wrong.filter(v => v !== lab); st.merged_split = st.merged_split.filter(v => v !== lab);
      if (cs === 'ok') st.wrong.push(lab);
      else if (cs === 'wrong') st.merged_split.push(lab);
    } else {
      st.missed.push([Math.round(ix * 10) / 10, Math.round(iy * 10) / 10]);
    }
    save(); draw();
  });
}

// pointer handling: tap, pan, pinch
const pts = new Map();
let gesture = null;
stage.addEventListener('pointerdown', e => {
  stage.setPointerCapture(e.pointerId);
  pts.set(e.pointerId, {x: e.clientX, y: e.clientY});
  if (pts.size === 1) gesture = {type: 'tap', x0: e.clientX, y0: e.clientY, tx: view.tx, ty: view.ty, moved: false, t0: Date.now()};
  else if (pts.size === 2) {
    const [a, b] = [...pts.values()];
    gesture = {type: 'pinch', d0: Math.hypot(a.x-b.x, a.y-b.y), s0: view.s,
      mx: (a.x+b.x)/2, my: (a.y+b.y)/2, tx: view.tx, ty: view.ty};
  }
});
stage.addEventListener('pointermove', e => {
  if (!pts.has(e.pointerId) || !gesture) return;
  pts.set(e.pointerId, {x: e.clientX, y: e.clientY});
  const r = stage.getBoundingClientRect();
  if (gesture.type === 'pinch' && pts.size >= 2) {
    const [a, b] = [...pts.values()];
    const d = Math.hypot(a.x-b.x, a.y-b.y);
    const mx = (a.x+b.x)/2 - r.left, my = (a.y+b.y)/2 - r.top;
    const fitS = Math.min(r.width, r.height) / N;
    const ns = Math.max(fitS, Math.min(fitS * 12, gesture.s0 * d / gesture.d0));
    const gx = gesture.mx - r.left, gy = gesture.my - r.top;
    const ix = (gx - gesture.tx) / gesture.s0, iy = (gy - gesture.ty) / gesture.s0;
    view.s = ns; view.tx = mx - ix * ns; view.ty = my - iy * ns;
    apply();
  } else if (pts.size === 1) {
    const dx = e.clientX - gesture.x0, dy = e.clientY - gesture.y0;
    if (Math.hypot(dx, dy) > 8) gesture.moved = true;
    if (gesture.moved) { view.tx = gesture.tx + dx; view.ty = gesture.ty + dy; apply(); }
  }
});
function endPointer(e){
  if (!pts.has(e.pointerId)) return;
  pts.delete(e.pointerId);
  if (gesture && gesture.type === 'tap' && !gesture.moved && e.type === 'pointerup' && Date.now() - gesture.t0 < 600) {
    const r = stage.getBoundingClientRect();
    handleTap(e.clientX - r.left, e.clientY - r.top);
  }
  if (pts.size === 1) {
    const p = [...pts.values()][0];
    gesture = {type: 'pan', x0: p.x, y0: p.y, tx: view.tx, ty: view.ty, moved: true};
  } else if (pts.size === 0) gesture = null;
}
stage.addEventListener('pointerup', endPointer);
stage.addEventListener('pointercancel', endPointer);
stage.addEventListener('wheel', e => { e.preventDefault(); const r = stage.getBoundingClientRect(); zoomAt(e.deltaY < 0 ? 1.2 : 1/1.2, e.clientX - r.left, e.clientY - r.top); }, {passive: false});

$('zin').onclick = () => zoomAt(1.6);
$('zout').onclick = () => zoomAt(1/1.6);
$('zfit').onclick = fit;
$('tnuc').onclick = () => { showNuc = !showNuc; $('tnuc').classList.toggle('on', showNuc); $('imn').style.display = showNuc ? '' : 'none'; $('imj').style.display = showNuc ? 'none' : ''; };
$('tnum').onclick = () => { showNums = !showNums; $('tnum').classList.toggle('on', showNums); draw(); };
$('tout').onclick = () => { showOut = !showOut; $('tout').classList.toggle('on', showOut); $('imo').style.display = showOut ? '' : 'none'; };
$('undo').onclick = () => {
  const u = undoStack.pop(); if (!u) return toast('Nothing to undo');
  state[u.id] = JSON.parse(u.s); save();
  const i = FIELDS.findIndex(f => f.id === u.id); if (i !== cur) go(i); else { $('notes').value = state[u.id].notes || ''; draw(); refreshNav(); }
};
$('allgood').onclick = () => { const st = state[FIELDS[cur].id]; snapshot(); st.reviewed = true; save(); refreshNav(); draw();
  if (cur < FIELDS.length - 1) go(cur + 1); else toast('All fields done? Press Export.'); };
$('clearf').onclick = () => { const f = FIELDS[cur]; snapshot(); const n = state[f.id].notes; state[f.id] = {wrong: [], merged_split: [], missed: [], reviewed: false, notes: n}; save(); draw(); refreshNav(); };
$('notes').oninput = () => { state[FIELDS[cur].id].notes = $('notes').value; save(); };
window.addEventListener('resize', fit);

function exportText(){
  const out = {format: 'cell_review_v1', exported: new Date().toISOString(), coord: 'crop pixels, x=column, y=row, origin top-left', fields: {}};
  for (const f of FIELDS) {
    const st = state[f.id];
    out.fields[f.id] = {source: f.source, n_cells_shown: f.cells.length, reviewed: !!st.reviewed,
      wrong: [...st.wrong].sort((a,b)=>a-b), merged_split: [...st.merged_split].sort((a,b)=>a-b),
      missed: st.missed.map(m => [m[0], m[1]]), notes: st.notes || ''};
  }
  return JSON.stringify(out);
}
$('exp').onclick = () => {
  const t = exportText();
  $('export').value = t;
  const notRev = FIELDS.filter(f => !state[f.id].reviewed).map(f => f.id);
  $('expinfo').textContent = notRev.length ? 'Not marked reviewed: ' + notRev.join(', ') : 'All 10 fields reviewed';
  copyText(t);
};
$('copy').onclick = () => { if (!$('export').value) $('export').value = exportText(); copyText($('export').value); };
function copyText(t){
  const done = () => toast('Copied. Paste it into the chat.');
  const fallback = () => { const ta = $('export'); ta.focus(); ta.select(); ta.setSelectionRange(0, t.length);
    let ok = false; try { ok = document.execCommand('copy'); } catch(e) {}
    toast(ok ? 'Copied. Paste it into the chat.' : 'Select the text below and copy it.'); };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(t).then(done, fallback); else fallback();
}
let toastT;
function toast(m){ const t = $('toast'); t.textContent = m; t.style.display = 'block'; clearTimeout(toastT); toastT = setTimeout(() => t.style.display = 'none', 2200); }

buildNav();
// preload label maps
FIELDS.forEach(f => getLabels(f, () => { if (FIELDS[cur] === f) draw(); }));
go(0);
window.__review = {state: () => state, view: () => view, exportText, go, FIELDS, labelMaps};
</script>
</body>
</html>
'''

if __name__ == '__main__':
    main()
