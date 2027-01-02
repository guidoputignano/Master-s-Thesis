"""Polarity-JaM 0.4.2 on the same fields, using the v2.1 cell masks (given mask), locally."""
import os, sys, time, math, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import inputs, true_px, MASKS
import polarityjam as pjam
from polarityjam import ImageParameter, RuntimeParameter
from polarityjam.model.collection import PropertiesCollection
from polarityjam.controller.extractor import Extractor

rows = []
for key in sys.argv[1:]:
    t = time.time()
    m = dict(np.load(os.path.join(MASKS, key + '.npz')))
    cad_raw, cad_top, nuc_raw, nuc_in, um = inputs(key)
    d = np.load(f'/data/eth_images/work/proj/{key}.npz')
    img = np.stack([cad_top, nuc_in, d['red'].astype(np.float32)], -1)
    ip = ImageParameter(dict(channel_junction=0, channel_nucleus=1, channel_organelle=2, pixel_to_micron_ratio=1.0 / um))
    rp = RuntimeParameter()
    rp.clear_border = False
    ex = Extractor(rp)
    coll = PropertiesCollection()
    try:
        with tempfile.TemporaryDirectory() as td:
            ex.extract(img, ip, m['v21_cells'].astype(np.int32), key, td, coll, segmentation_mask_nuclei=m['nuclei'].astype(np.int32))
    except Exception as e:
        print({'key': key, 'pjam_error': repr(e), 'v21_background_frac': float((m['v21_cells'] == 0).mean())}, flush=True)
        continue
    df = coll.dataset

    cols = [c for c in df.columns if 'orientation' in c]
    r = dict(key=key, pjam_cells=len(df), cols='|'.join(cols))
    if 'cell_shape_orientation_deg' in df.columns:
        a = df['cell_shape_orientation_deg'].astype(float).values % 180.0
        z = np.exp(2j * np.deg2rad(a)).mean()
        r.update(pjam_nematic_S=abs(z), pjam_order_along_flow=float(np.real(np.exp(-2j * np.deg2rad(a)).mean())),
                 pjam_mean_acute_to_flow_deg=float(np.minimum(a, 180 - a).mean()))
    r['sec'] = round(time.time() - t, 1)
    rows.append(r)
    print(r, flush=True)
pd.DataFrame(rows).to_csv('/data/eth_images/work/pjam_per_field_rest.csv', index=False)
