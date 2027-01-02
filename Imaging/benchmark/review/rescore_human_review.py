"""Rescore every segmentation method against the human-validated reference from the phone review page.

Input: the JSON text exported by cell_review.html (file, or '-' for stdin). Per field it lists the ids of
cells marked wrong, cells marked merged/split, and missed-cell markers (crop pixel coordinates, x = column,
y = row).

Reference per field (central 512 x 512 crop), identical to what the page displayed:
  F01-F08  AI consensus labels (annotation/<F>/<F>_crop_consensus_to_correct.tif)
  F09      pipeline v2 cells (masks/<key>.npz, v2_cells)
  F10      Cellpose-SAM junctions + nuclei (masks/<key>_cmp.npz, cpsam_cells)
Human-validated reference = displayed cells minus wrong cells minus merged/split cells.
  * wrong cells: removed. A predicted object that overlaps a wrong cell is a false positive as usual.
  * merged/split cells: removed, and predicted objects lying mostly (>= 50 %) inside them are ignored
    (neither TP nor FP), because the reviewer judged the outline, not the presence of a cell.
  * missed markers: each marker is a reference cell with no outline. A method finds it if the marker lies
    inside a predicted object (or within 3 px of one) that is not already matched to a kept reference cell
    and not already used by another marker; otherwise it is a false negative.
Matching is one-to-one (Hungarian) at IoU >= 0.5 and >= 0.75, as in consensus.py.
Fields not marked reviewed are still scored, but flagged.

Writes aggregate CSV tables only (no images or masks). Default output: /workspace/endothelium-paper/imaging/review/rescored/

Usage: python rescore_human_review.py export.json [--out DIR] [--allow-unreviewed]
"""
import os, sys, json, csv, argparse
import numpy as np, tifffile
from scipy.optimize import linear_sum_assignment
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, '/data/eth_images/work')
from agree_lib import iou_pairs
from segment_bench import MASKS, watershed_nuclei, inputs, true_px

ANN = '/data/eth_images/annotation'
CROP = (slice(256, 768), slice(256, 768))


def field_keys():
    return {r['field_id']: r for r in csv.DictReader(open(os.path.join(ANN, 'manifest.csv')))}


def reference(fid, key, source):
    d = os.path.join(ANN, fid)
    if source == 'ai_consensus':
        return tifffile.imread(os.path.join(d, f'{fid}_crop_consensus_to_correct.tif')).astype(np.int32)
    if source == 'pipeline_v2':
        return np.load(os.path.join(MASKS, key + '.npz'))['v2_cells'][CROP].astype(np.int32)
    if source == 'cellpose_sam_junction_nuclei':
        return np.load(os.path.join(MASKS, key + '_cmp.npz'))['cpsam_cells'][CROP].astype(np.int32)
    raise ValueError(f'unknown source {source} for {fid}')


def methods(key):
    m = dict(np.load(os.path.join(MASKS, key + '.npz')))
    out = {'pipeline_v2_cellpose_cyto3': m['v2_cells'], 'pipeline_v2.1_grown': m['v21_cells'],
           'watershed_cellpose_nuclei': m['ws_cells']}
    pc = os.path.join(MASKS, key + '_cmp.npz')
    if os.path.exists(pc):
        c = dict(np.load(pc))
        out['cellpose_sam_junction_nuclei'] = c['cpsam_cells']
        out['cellpose_sam_junction_only'] = c['cpsam_junc_only_cells']
        cad_top = inputs(key)[1]
        out['watershed_stardist_nuclei'] = watershed_nuclei(c['stardist_nuclei'], cad_top, true_px(key))
    ai = dict(np.load(os.path.join(MASKS, key + '_ai.npz')))
    out['annotator_microsam1'] = ai['msam1_cells']
    out['annotator_microsam2'] = ai['msam2_cells']
    cons = os.path.join(MASKS, key + '_consensus.npz')
    if os.path.exists(cons):
        out['ai_consensus'] = np.load(cons)['consensus']
    return {k: v[CROP].astype(np.int32) for k, v in out.items()}


def ids_of(lab):
    u = np.unique(lab)
    return u[u > 0]


def match(ref, pred, thr):
    ids_r, ids_p, iou = iou_pairs(ref, pred)
    pairs = []
    if len(ids_r) and len(ids_p):
        r, c = linear_sum_assignment(-iou)
        pairs = [(ids_r[i], ids_p[j]) for i, j in zip(r, c) if iou[i, j] >= thr]
    return list(ids_p), pairs


def label_at(pred, x, y, radius=3):
    H, W = pred.shape
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < W and 0 <= yi < H):
        return 0
    if pred[yi, xi] > 0:
        return int(pred[yi, xi])
    best, bd = 0, radius + 1
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            xx, yy = xi + dx, yi + dy
            if 0 <= xx < W and 0 <= yy < H and pred[yy, xx] > 0:
                d = (dx * dx + dy * dy) ** 0.5
                if d < bd:
                    bd, best = d, int(pred[yy, xx])
    return best


def score(ref, ignore_mask, missed, pred, thr):
    ids_p, pairs = match(ref, pred, thr)
    matched_p = {p for _, p in pairs}
    tp = len(pairs)
    fn = len(ids_of(ref)) - tp
    found = 0
    used = set()
    for (x, y) in missed:
        p = label_at(pred, x, y)
        if p > 0 and p not in matched_p and p not in used:
            used.add(p); found += 1
    fp, ign = 0, 0
    for p in ids_p:
        if p in matched_p or p in used:
            continue
        mm = pred == p
        if ignore_mask is not None and ignore_mask[mm].mean() >= 0.5:
            ign += 1
        else:
            fp += 1
    tp_all = tp + found
    fn_all = fn + (len(missed) - found)
    n_ref = len(ids_of(ref)) + len(missed)
    prec = tp_all / (tp_all + fp) if tp_all + fp else np.nan
    rec = tp_all / (tp_all + fn_all) if tp_all + fn_all else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec > 0 and rec > 0 else 0.0
    return dict(ref_cells=n_ref, ref_outlined=len(ids_of(ref)), missed_markers=len(missed), missed_found=found,
                pred_objects=len(ids_p), tp=tp_all, fp=fp, fn=fn_all, pred_ignored_in_merged_split=ign,
                precision=prec, recall=rec, f1=f1)


def parse_export(text):
    text = text.strip()
    a, b = text.find('{'), text.rfind('}')
    return json.loads(text[a:b + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('export')
    ap.add_argument('--out', default='/workspace/endothelium-paper/imaging/review/rescored')
    ap.add_argument('--allow-unreviewed', action='store_true')
    args = ap.parse_args()
    text = sys.stdin.read() if args.export == '-' else open(args.export).read()
    ex = parse_export(text)
    if ex.get('format') != 'cell_review_v1':
        print('warning: unexpected format', ex.get('format'))
    man = field_keys()
    os.makedirs(args.out, exist_ok=True)
    rows, ref_rows = [], []
    for fid, fr in ex['fields'].items():
        key = man[fid]['key']
        src = fr['source']
        shown = reference(fid, key, src)
        ids = set(int(v) for v in ids_of(shown))
        wrong = [int(v) for v in fr.get('wrong', [])]
        ms = [int(v) for v in fr.get('merged_split', [])]
        bad = [v for v in wrong + ms if v not in ids]
        if bad:
            raise SystemExit(f'{fid}: ids not in the displayed reference ({src}): {bad}')
        missed = [(float(p[0]), float(p[1])) for p in fr.get('missed', [])]
        ref = shown.copy()
        for v in wrong + ms:
            ref[ref == v] = 0
        ign = np.isin(shown, ms) if ms else None
        reviewed = bool(fr.get('reviewed'))
        if not reviewed and not args.allow_unreviewed:
            print(f'note: {fid} was not marked reviewed')
        ref_rows.append(dict(field=fid, key=key, series=man[fid]['series'], condition=man[fid]['condition'],
                             magnification=man[fid]['magnification'], source=src, reviewed=reviewed,
                             cells_shown=len(ids), wrong=len(wrong), merged_split=len(ms), missed=len(missed),
                             reference_cells=len(ids) - len(wrong) - len(ms) + len(missed),
                             wrong_ids=' '.join(map(str, sorted(wrong))), merged_split_ids=' '.join(map(str, sorted(ms))),
                             missed_xy=';'.join(f'{x:g},{y:g}' for x, y in missed), notes=fr.get('notes', '')))
        for name, pred in methods(key).items():
            for thr in (0.5, 0.75):
                d = score(ref, ign, missed, pred, thr)
                d.update(field=fid, key=key, series=man[fid]['series'], condition=man[fid]['condition'],
                         magnification=man[fid]['magnification'], reference_source=src, reviewed=reviewed,
                         method=name, iou_threshold=thr)
                rows.append(d)
    import pandas as pd
    df = pd.DataFrame(rows)
    rr = pd.DataFrame(ref_rows)
    front = ['field', 'series', 'condition', 'magnification', 'reference_source', 'reviewed', 'method', 'iou_threshold']
    df = df[front + [c for c in df.columns if c not in front and c != 'key'] + ['key']]
    df.to_csv(os.path.join(args.out, 'human_validated_scores_per_field.csv'), index=False)
    rr.to_csv(os.path.join(args.out, 'human_validated_reference_per_field.csv'), index=False)
    # summary: pooled counts over reviewed fields, split into F01-F08 and F09-F10 (different reference source)
    summ = []
    df['group'] = np.where(df.field.isin(['F09', 'F10']), 'F09-F10 flow5', 'F01-F08')
    use = df[df.reviewed] if df.reviewed.any() else df
    for (g, thr, meth), sub in use.groupby(['group', 'iou_threshold', 'method']):
        tp, fp, fn = sub.tp.sum(), sub.fp.sum(), sub.fn.sum()
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else np.nan
        summ.append(dict(group=g, iou_threshold=thr, method=meth, fields=len(sub), tp=tp, fp=fp, fn=fn,
                         precision=p, recall=r, f1=2 * p * r / (p + r) if p > 0 and r > 0 else 0.0,
                         mean_field_f1=sub.f1.mean()))
    pd.DataFrame(summ).to_csv(os.path.join(args.out, 'human_validated_scores_summary.csv'), index=False)
    print(rr[['field', 'source', 'reviewed', 'cells_shown', 'wrong', 'merged_split', 'missed', 'reference_cells']].to_string(index=False))
    s = pd.DataFrame(summ)
    print(s[s.iou_threshold == 0.5].round(3).to_string(index=False))
    print('written to', args.out)


if __name__ == '__main__':
    main()
