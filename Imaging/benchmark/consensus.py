"""Consensus reference from two local AI annotators (micro-SAM vit_b_lm, micro-SAM 2 hvit_l_cells) and scoring of
pipeline v2, v2.1, Cellpose-SAM, watershed and StarDist-seeded watershed against it.

Consensus object: a pair of annotator objects matched one-to-one (Hungarian on IoU) with IoU >= 0.5. Its mask is the
intersection of the two objects, so every consensus pixel was called the same cell by both annotators.
Disputed pixels: pixels inside an annotator object that are not consensus pixels. A predicted object whose pixels lie
mostly (>= 50 %) in disputed area is not counted as a false positive, because the reference is undecided there.
Border-touching objects are kept on both sides.
Writes consensus masks locally and aggregate tables to /workspace/endothelium-paper/imaging/results.
"""
import os, sys, math
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy import ndimage
from skimage.measure import regionprops
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import inputs, true_px, watershed_nuclei, MASKS
import seg_eval as se
from agree_lib import iou_pairs

SUB = [l.strip() for l in open('/data/eth_images/work/subset.txt') if l.strip()]
OUT = '/workspace/endothelium-paper/imaging/results'

def group(key):
    if '_A1_' in key:
        s = 'A1'; cond = 'static' if key.startswith('0Pa') else '1.4Pa'
    elif '_05mar19_' in key:
        s = 'U flow3'; cond = 'static' if key.startswith('0Pa') else '1.4Pa'
    else:
        s = 'U flow5'; cond = 'static' if key.startswith('0Pa') else '8Pa-1.4Pa'
    return s, cond, ('40x' if '_40x_' in key else '20x')

def match(ref, pred, thr=0.5):
    ids_r, ids_p, iou = iou_pairs(ref, pred)
    pairs = []
    if len(ids_r) and len(ids_p):
        r, c = linear_sum_assignment(-iou)
        pairs = [(ids_r[i], ids_p[j], iou[i, j]) for i, j in zip(r, c) if iou[i, j] >= thr]
    return ids_r, ids_p, iou, pairs

def consensus(a, b):
    ids_a, ids_b, iou, pairs = match(a, b)
    cons = np.zeros(a.shape, np.uint32)
    k = 0
    for ia, ib, v in pairs:
        inter = (a == ia) & (b == ib)
        if inter.sum() == 0:
            continue
        k += 1
        cons[inter] = k
    disputed = ((a > 0) | (b > 0)) & (cons == 0)
    info = dict(annot_a_objects=len(ids_a), annot_b_objects=len(ids_b), consensus_objects=k,
                annot_a_agreed_frac=k / len(ids_a) if len(ids_a) else np.nan,
                annot_b_agreed_frac=k / len(ids_b) if len(ids_b) else np.nan,
                consensus_covered_pct=100 * (cons > 0).mean(), disputed_pct=100 * disputed.mean())
    return cons, disputed, info

def axial(rp):
    return (90.0 + math.degrees(rp.orientation)) % 180.0

def axial_diff(x, y):
    d = abs(x - y) % 180.0
    return min(d, 180.0 - d)

def props(lab):
    return {rp.label: rp for rp in regionprops(lab)}

def nematic(lab, border_ids):
    ps = [rp for rp in regionprops(lab) if rp.label not in border_ids]
    if len(ps) < 5:
        return np.nan, np.nan
    z = np.mean([np.exp(2j * np.deg2rad(axial(rp))) for rp in ps])
    return abs(z), float(np.real(z))

def score(cons, disputed, pred, thr=0.5):
    ids_r, ids_p, iou, pairs = match(cons, pred, thr)
    matched_p = {p for _, p, _ in pairs}
    fp = 0; ign = 0
    for p in ids_p:
        if p in matched_p:
            continue
        m = pred == p
        if disputed[m].mean() >= 0.5:
            ign += 1
        else:
            fp += 1
    tp = len(pairs); fn = len(ids_r) - tp
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and prec + rec > 0 else 0.0
    # unmatched predictions counted as FP regardless of disputed area (strict variant)
    fp_strict = len(ids_p) - tp
    prec_s = tp / (tp + fp_strict) if tp + fp_strict else np.nan
    f1_s = 2 * prec_s * rec / (prec_s + rec) if prec_s and rec and prec_s + rec > 0 else 0.0
    rc, pc = props(cons), props(pred)
    diffs = [axial_diff(axial(rc[r]), axial(pc[p])) for r, p, _ in pairs]
    # split / merge: predicted object overlapping >= 50% of >=2 consensus objects, etc.
    return dict(ref_objects=len(ids_r), pred_objects=len(ids_p), tp=tp, fp=fp, fn=fn, pred_unmatched_in_disputed=ign,
                precision=prec, recall=rec, f1=f1, precision_strict=prec_s, f1_strict=f1_s,
                median_iou_matched=float(np.median([v for _, _, v in pairs])) if pairs else np.nan,
                axial_diff_median_deg=float(np.median(diffs)) if diffs else np.nan,
                axial_diff_p90_deg=float(np.percentile(diffs, 90)) if diffs else np.nan,
                axial_within_15deg_frac=float(np.mean(np.array(diffs) <= 15)) if diffs else np.nan,
    ), pairs

def main():
    rows, ann, fields = [], [], []
    for key in SUB:
        pa = os.path.join(MASKS, f'{key}_ai.npz')
        if not os.path.exists(pa):
            print('missing ai', key); continue
        ai = dict(np.load(pa))
        a, b = ai['msam1_cells'], ai['msam2_cells']
        cons, disputed, info = consensus(a, b)
        np.savez_compressed(os.path.join(MASKS, f'{key}_consensus.npz'), consensus=cons, disputed=disputed.astype(np.uint8))
        s, cond, mag = group(key)
        um = true_px(key)
        cad_raw, cad_top, nuc_raw, nuc_in, _ = inputs(key)
        m = dict(np.load(os.path.join(MASKS, key + '.npz')))
        pc = os.path.join(MASKS, key + '_cmp.npz')
        cmp_ = dict(np.load(pc)) if os.path.exists(pc) else {}
        methods = {'pipeline_v2_cellpose_cyto3': m['v2_cells'], 'pipeline_v2.1_grown': m['v21_cells'],
                   'watershed_cellpose_nuclei': m['ws_cells'],
                   'annotator_microsam1': a, 'annotator_microsam2': b}
        if 'cpsam_cells' in cmp_:
            methods['cellpose_sam_junction_nuclei'] = cmp_['cpsam_cells']
            methods['cellpose_sam_junction_only'] = cmp_['cpsam_junc_only_cells']
            methods['watershed_stardist_nuclei'] = watershed_nuclei(cmp_['stardist_nuclei'], cad_top, um)
        bc = se.border_ids(cons)
        S_ref, O_ref = nematic(cons, bc)
        info.update(key=key, series=s, condition=cond, magnification=mag, consensus_nematic_S=S_ref, consensus_order_along_flow=O_ref)
        ann.append(info)
        for name, pred in methods.items():
            for thr in (0.5, 0.75):
                d, pairs = score(cons, disputed, pred, thr)
                d.update(key=key, series=s, condition=cond, magnification=mag, method=name, iou_threshold=thr)
                if thr == 0.5:
                    Sp, Op = nematic(pred, se.border_ids(pred))
                    d.update(pred_nematic_S=Sp, consensus_nematic_S=S_ref, nematic_S_diff=Sp - S_ref,
                             pred_order_along_flow=Op, consensus_order_along_flow=O_ref, order_along_flow_diff=Op - O_ref)
                rows.append(d)
    df = pd.DataFrame(rows); an = pd.DataFrame(ann)
    df.to_csv(os.path.join(OUT, 'consensus_scores_per_field.csv'), index=False)
    an.to_csv(os.path.join(OUT, 'consensus_annotator_agreement_per_field.csv'), index=False)
    print(len(an), 'fields with consensus')

if __name__ == '__main__':
    main()
