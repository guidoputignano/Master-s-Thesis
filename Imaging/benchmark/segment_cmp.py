"""Comparators in env (Cellpose 4.3 cpsam_v2, StarDist 2D_versatile_fluo): masks saved locally, aggregates later."""
import os, sys, time
import numpy as np
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import inputs, true_px, MASKS
import segment_v2 as sg

def main():
    from cellpose import models
    from stardist.models import StarDist2D
    from csbdeep.utils import normalize
    sam = models.CellposeModel(gpu=False)
    sd = StarDist2D.from_pretrained('2D_versatile_fluo')
    for key in sys.argv[1:]:
        t = time.time()
        cad_raw, cad_top, nuc_raw, nuc_in, um = inputs(key)
        d_cell = round(sg.CELL_DIAMETER_UM / true_px(key))
        out = {}
        c, _, _ = sam.eval(np.stack([cad_top, nuc_in], -1).astype(np.float32), diameter=d_cell)
        out['cpsam_cells'] = c.astype(np.uint32)
        c2, _, _ = sam.eval(cad_top.astype(np.float32), diameter=d_cell)
        out['cpsam_junc_only_cells'] = c2.astype(np.uint32)
        lab, _ = sd.predict_instances(normalize(nuc_in, 1, 99.8))
        out['stardist_nuclei'] = lab.astype(np.uint32)
        np.savez_compressed(os.path.join(MASKS, f'{key}_cmp.npz'), **out)
        print(key, {k: int(v.max()) for k, v in out.items()}, f'{time.time()-t:.0f}s', flush=True)

if __name__ == '__main__':
    main()
