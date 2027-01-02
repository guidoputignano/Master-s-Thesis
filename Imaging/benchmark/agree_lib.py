import numpy as np
from scipy.optimize import linear_sum_assignment
import sys; sys.path.insert(0, '/workspace/endothelium-paper/repo/Imaging/Validation')
import seg_eval as se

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

