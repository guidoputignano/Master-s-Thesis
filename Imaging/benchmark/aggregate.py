"""Collect per-field aggregate measures and method agreement from locally stored masks. No images or masks are written out."""
import os, sys, glob, itertools, json
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import inputs, true_px, field_stats, watershed_nuclei, MASKS
import seg_eval as se

SUB = [l.strip() for l in open('/data/eth_images/work/subset.txt') if l.strip()]

def group(key):
    if '_A1_' in key:
        s = 'A1'; cond = 'static' if key.startswith('0Pa') else '1.4Pa'; exp = key.split('_')[2]
    elif '_05mar19_' in key:
        s = 'U flow3'; cond = 'static' if key.startswith('0Pa') else '1.4Pa'; exp = '05mar19'
    else:
        s = 'U flow5'; cond = 'static' if key.startswith('0Pa') else '8Pa-1.4Pa'; exp = '03apr19'
    mag = '40x' if '_40x_' in key else '20x'
    return s, cond, exp, mag

def iou_pairs(a, b):
    ids_a, ids_b, inter, area_a, area_b = se.overlap(a, b)
    if inter.size == 0:
        return ids_a, ids_b, np.zeros((len(ids_a), len(ids_b)))
    iou = se.iou_matrix(inter, area_a, area_b)
    return ids_a, ids_b, iou

def agree(a, b):
    ids_a, ids_b, iou = iou_pairs(a, b)
    na, nb = len(ids_a), len(ids_b)
    if na == 0 or nb == 0:
        return dict(n_a=na, n_b=nb)
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] >= 0.5
    matched_iou = iou[r, c][ok]
    # split/merge by majority overlap
    return dict(n_a=na, n_b=nb, matched=int(ok.sum()),
                frac_a_matched=ok.sum() / na, frac_b_matched=ok.sum() / nb,
                median_iou_matched=float(np.median(matched_iou)) if ok.any() else np.nan)

def nucleus_detection(ref, other):
    """Fraction of ref nuclei hit by an other nucleus centroid, and vice versa (centroid-in-mask)."""
    from skimage.measure import regionprops
    def hit(src, dst):
        n = 0; tot = 0
        for rp in regionprops(src):
            y, x = rp.centroid; tot += 1
            if dst[int(round(y)), int(round(x))] > 0:
                n += 1
        return n, tot
    a, ta = hit(ref, other); b, tb = hit(other, ref)
    return a, ta, b, tb

rows, ag, nuc = [], [], []
for key in SUB:
    p3 = os.path.join(MASKS, key + '.npz')
    if not os.path.exists(p3):
        continue
    m = dict(np.load(p3))
    pc = os.path.join(MASKS, key + '_cmp.npz')
    cmp_ = dict(np.load(pc)) if os.path.exists(pc) else {}
    um = true_px(key)
    cad_raw, cad_top, nuc_raw, nuc_in, _ = inputs(key)
    methods = {'v2_cellpose_cyto3': (m['v2_cells'], m['nuclei'], None),
               'v2.1_grown': (m['v21_cells'], m['nuclei'], m['v21_gaps'] > 0),
               'watershed_cellpose_nuclei': (m['ws_cells'], m['nuclei'], None)}
    if 'stardist_nuclei' in cmp_:
        methods['watershed_stardist_nuclei'] = (watershed_nuclei(cmp_['stardist_nuclei'], cad_top, um), cmp_['stardist_nuclei'], None)
    if 'cpsam_cells' in cmp_:
        methods['cellpose_sam_junction_nuclei'] = (cmp_['cpsam_cells'], m['nuclei'], None)
        methods['cellpose_sam_junction_only'] = (cmp_['cpsam_junc_only_cells'], m['nuclei'], None)
    s, cond, exp, mag = group(key)
    for name, (c, n, g) in methods.items():
        r = dict(key=key, series=s, condition=cond, experiment=exp, magnification=mag, method=name, pixel_size_setting='stage_or_recorded_true')
        r.update(field_stats(c, n, g, um, key))
        rows.append(r)
    pr = os.path.join(MASKS, key + '_recpx.npz')
    if os.path.exists(pr):
        mr = dict(np.load(pr))
        for name, c, n, g in (('v2_cellpose_cyto3', mr['v2_cells'], mr['nuclei'], None),
                              ('v2.1_grown', mr['v21_cells'], mr['nuclei'], mr['v21_gaps'] > 0),
                              ('watershed_cellpose_nuclei', mr['ws_cells'], mr['nuclei'], None)):
            r = dict(key=key, series=s, condition=cond, experiment=exp, magnification=mag, method=name, pixel_size_setting='recorded_0.429')
            r.update(field_stats(c, n, g, um, key))
            rows.append(r)
        # mask identity / overlap between the two pixel-size settings
        for name, a, b in (('v2_cellpose_cyto3', m['v2_cells'], mr['v2_cells']), ('v2.1_grown', m['v21_cells'], mr['v21_cells'])):
            d = agree(a, b); d.update(key=key, series=s, condition=cond, method_a=name + ' [true px]', method_b=name + ' [recorded px]')
            ag.append(d)
    for (na_, a), (nb_, b) in itertools.combinations(methods.items(), 2):
        d = agree(a[0], b[0]); d.update(key=key, series=s, condition=cond, method_a=na_, method_b=nb_)
        ag.append(d)
    if 'stardist_nuclei' in cmp_:
        a, ta, b, tb = nucleus_detection(m['nuclei'], cmp_['stardist_nuclei'])
        nuc.append(dict(key=key, series=s, condition=cond, magnification=mag, cellpose_nuclei=int(m['nuclei'].max()),
                        stardist_nuclei=int(cmp_['stardist_nuclei'].max()),
                        cellpose_nuclei_hit_by_stardist=a, stardist_nuclei_hit_by_cellpose=b))
    if 'pjam_cells' in cmp_:
        pass

out = '/workspace/endothelium-paper/imaging/results'
os.makedirs(out, exist_ok=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'per_field_methods.csv'), index=False)
pj = os.path.join('/data/eth_images/work', 'pjam_per_field.csv')
if os.path.exists(pj):
    pd.read_csv(pj).to_csv(os.path.join(out, 'per_field_polarityjam.csv'), index=False)
pd.DataFrame(ag).to_csv(os.path.join(out, 'per_field_agreement.csv'), index=False)
pd.DataFrame(nuc).to_csv(os.path.join(out, 'per_field_nuclei_cellpose_vs_stardist.csv'), index=False)
print(len(df), 'rows;', df.groupby(['method', 'pixel_size_setting']).size().to_string())
