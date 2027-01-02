"""Run pipeline v2 / v2.1 and comparators on projected fields; write masks locally and per-field aggregates.

Runs in env_pjam (Cellpose 3.1.1.3: cyto3, nuclei). StarDist and Cellpose-SAM run in env (separate process).
Preprocessing follows manuscript/xi_reanalysis/xi_segment.py: min-max normalisation, white top-hat with a
15 px disk at 20x (30 px at 40x, same physical size), rescale. Nuclear input: top-hat at 20x, projection
without top-hat at 40x (pipeline_v2 README). Pipeline lengths use the true pixel size, as pipeline_v2 does.
"""
import os, sys, json, time, math
import numpy as np, pandas as pd
from scipy import ndimage
from skimage import exposure, morphology
from skimage.measure import regionprops
from skimage.segmentation import watershed, relabel_sequential
from skimage.feature import peak_local_max

P2 = '/workspace/endothelium-paper/repo/Imaging/pipeline_v2'
sys.path.insert(0, P2); sys.path.insert(0, '/workspace/endothelium-paper/repo/Imaging/Validation')
import features as ft, segment_v2 as sg, refine_v2 as rf, seg_eval as se  # noqa

PROJ = '/data/eth_images/work/proj'
MASKS = '/data/eth_images/work/masks'
TOPHAT_UM = 15 * 0.429
PIPE = 0.429043 / 0.6502

def true_px(key):
    if '_A1_' in key:
        return 0.325 if '_40x_' in key else 0.650
    if '_U_05mar19_' in key:
        return 0.6510518956047104
    if '_U_03apr19_' in key:
        return 0.3217821782178218 if '_40x_' in key else 0.6731086705747604
    raise ValueError(key)

def norm(a):
    a = np.asarray(a, np.float32); lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else a * 0

def tophat(img, um_pipe):
    t = morphology.white_tophat(img, morphology.disk(max(1, int(round(TOPHAT_UM / um_pipe)))))
    return norm(exposure.rescale_intensity(t))

def inputs(key, px_scale=1.0):
    """px_scale multiplies the pixel size assumed by the pipeline (sensitivity runs)."""
    d = np.load(os.path.join(PROJ, key + '.npz'))
    um = true_px(key) * px_scale
    up = um * PIPE
    cad_raw, nuc_raw = norm(d['junc']), norm(d['nuc'])
    cad_top, nuc_top = tophat(cad_raw, up), tophat(nuc_raw, up)
    nuc_in = nuc_top if '_40x_' not in key else nuc_raw
    return cad_raw, cad_top, nuc_raw, nuc_in, um

def field_stats(cells, nuclei, gaps, um, key):
    edge = se.border_ids(cells)
    owner, n_ids, n_area = ft.nuclei_assignment(cells, nuclei) if nuclei is not None else ({}, [], [])
    per = {}
    for n, a in zip(list(n_ids), list(n_area)):
        if n in owner:
            per.setdefault(owner[n], []).append(a)
    rows = []
    for rp in regionprops(cells):
        axial = (90.0 + math.degrees(rp.orientation)) % 180.0
        rows.append(dict(label=rp.label, area=rp.area * um ** 2,
                         ar=rp.axis_major_length / rp.axis_minor_length if rp.axis_minor_length > 0 else np.nan,
                         axial=axial, mis=min(axial, 180 - axial), border=rp.label in edge,
                         nnuc=len(per.get(rp.label, []))))
    df = pd.DataFrame(rows)
    fov = cells.size * (um / 1000) ** 2
    out = dict(cells=len(df))
    if df.empty:
        return out
    i = df[~df.border]
    w = np.where(df.border, 0.5, 1.0).sum()
    z_all = np.exp(2j * np.deg2rad(i.axial)).mean() if len(i) else np.nan
    el = i[i.ar >= 1.3]
    z_el = np.exp(2j * np.deg2rad(el.axial)).mean() if len(el) >= 5 else np.nan
    out.update(interior=len(i), density_mm2=w / fov,
               area_median_um2=i.area.median(), ar_mean=i.ar.mean(),
               misalign_mean_deg=i.mis.mean(),
               nematic_S=abs(z_all) if len(i) else np.nan,
               order_along_flow=float(np.real(z_all)) if len(i) else np.nan,
               nematic_S_elongated=abs(z_el) if len(el) >= 5 else np.nan,
               order_along_flow_elongated=float(np.real(z_el)) if len(el) >= 5 else np.nan,
               director_deg=(np.degrees(np.angle(z_all)) / 2) % 180 if len(i) else np.nan,
               multinucleated_pct=100 * (i.nnuc >= 2).mean() if nuclei is not None else np.nan,
               no_nucleus_pct=100 * (i.nnuc == 0).mean() if nuclei is not None else np.nan,
               covered_pct=100 * (cells > 0).mean(),
               gap_pct=100 * gaps.mean() if gaps is not None else np.nan,
               nuclei=int(len(n_ids)) if nuclei is not None else np.nan)
    return out

def watershed_nuclei(nuc_labels, cad_top, um):
    """Marker-controlled watershed: one region per nucleus on the junction-channel gradient."""
    grad = morphology.dilation(cad_top, morphology.disk(1)) - morphology.erosion(cad_top, morphology.disk(1))
    grad = ndimage.gaussian_filter(grad, 1.0 * ft.SCALE / um * 0.66)
    return watershed(grad, markers=nuc_labels).astype(np.uint32)

def main():
    from cellpose import models
    keys = sys.argv[1:]
    os.makedirs(MASKS, exist_ok=True)
    cyto = models.CellposeModel(model_type='cyto3', gpu=False)
    nucm = models.CellposeModel(model_type='nuclei', gpu=False)
    rows = []
    for key in keys:
        for px_scale, tag in ((1.0, ''), (0.429043 / 0.6502, '_recpx')) if '_A1_' in key else ((1.0, ''),):
            t = time.time()
            cad_raw, cad_top, nuc_raw, nuc_in, um = inputs(key, px_scale)
            um_diam = true_px(key)   # diameters in px fixed by the true pixel size unless testing the recorded scale
            d_cell = round(sg.CELL_DIAMETER_UM / (um_diam * px_scale)); d_nuc = round(sg.NUC_DIAMETER_UM / (um_diam * px_scale))
            cells, _, _ = cyto.eval(np.stack([cad_top, nuc_in], -1).astype(np.float32), channels=[1, 2], diameter=d_cell)
            nuclei, _, _ = nucm.eval(nuc_in.astype(np.float32), channels=[0, 0], diameter=d_nuc)
            cells, nuclei = cells.astype(np.uint32), nuclei.astype(np.uint32)
            grown, gaps, sens, info = rf.refine(cells, nuclei, cad_top, cad_raw, nuc_in, um)
            ws = watershed_nuclei(nuclei, cad_top, um)
            np.savez_compressed(os.path.join(MASKS, f'{key}{tag}.npz'), v2_cells=cells, nuclei=nuclei,
                                v21_cells=grown, v21_gaps=gaps.astype(np.uint8), ws_cells=ws)
            for meth, c, g in (('v2_cellpose_cyto3', cells, None), ('v2.1_grown', grown, gaps), ('watershed_nuclei', ws, None)):
                r = dict(key=key, method=meth, px_scale=round(px_scale, 4), px_um=um, d_cell_px=d_cell, d_nuc_px=d_nuc)
                r.update(field_stats(c, nuclei, g, true_px(key), key))
                rows.append(r)
            print(key, tag, 'cells v2', int(cells.max()), 'v2.1', int(grown.max()), 'nuc', int(nuclei.max()), f'{time.time()-t:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv('/data/eth_images/work/bench_cp3_' + str(os.getpid()) + '.csv', index=False)

if __name__ == '__main__':
    main()
