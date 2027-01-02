"""Prepare napari-ready files for human correction of the AI consensus masks.
Everything stays under /data/eth_images/annotation (local, not versioned, not uploaded).
Per field: junctions and nuclei projections (uint16, 1-99.8 % stretched), the consensus labels to correct,
the disputed-area mask, and both annotator label sets for reference. A 512 x 512 px central crop is also written,
because correcting a crop is faster than a whole 1024 x 1024 field."""
import os, sys, json
import numpy as np, tifffile
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import MASKS, PROJ, true_px
from consensus import consensus, group

OUT = '/data/eth_images/annotation'
FIELDS = [
    ('F01', '0Pa_A1_19dec21_20xA_L2RA_FlatA_seq001'),
    ('F02', '0Pa_A1_20dec21_20xA_L2RA_FlatA_seq011'),
    ('F03', '1.4Pa_A1_19dec21_20xA_L2RA_FlatA_seq004'),
    ('F04', '1.4Pa_A1_20dec21_20xA_L2RA_FlatA_seq015'),
    ('F05', '0Pa_A1_19dec21_40x_L2RA_FlatA_seq001'),
    ('F06', '1.4Pa_A1_19dec21_40x_L2RA_FlatA_seq001'),
    ('F07', '0Pa_U_05mar19_20x_L2RA_Flat_seq002'),
    ('F08', '1.4Pa_U_05mar19_20x_L2R_Flat_seq003'),
    ('F09', '0Pa_U_03apr19_20x_L2RA_Flat_seq003'),
    ('F10', '8Pa-1.4Pa_U_03apr19_20x_R2L_Flat_seq011'),
]

def stretch(a):
    lo, hi = np.percentile(a, [1, 99.8])
    return (np.clip((a - lo) / (hi - lo if hi > lo else 1), 0, 1) * 65535).astype(np.uint16)

def main():
    man = []
    for fid, key in FIELDS:
        pa = os.path.join(MASKS, f'{key}_ai.npz')
        if not os.path.exists(pa):
            print('missing', key); continue
        ai = dict(np.load(pa))
        cons, disputed, info = consensus(ai['msam1_cells'], ai['msam2_cells'])
        p = np.load(os.path.join(PROJ, key + '.npz'))
        d = os.path.join(OUT, fid); os.makedirs(d, exist_ok=True)
        j, n = stretch(p['junc']), stretch(p['nuc'])
        c0 = 256
        crop = (slice(c0, c0 + 512), slice(c0, c0 + 512))
        layers = {'junctions': j, 'nuclei': n, 'consensus_to_correct': cons.astype(np.uint16),
                  'disputed_area': disputed.astype(np.uint8),
                  'annotator_microsam1': ai['msam1_cells'].astype(np.uint16),
                  'annotator_microsam2': ai['msam2_cells'].astype(np.uint16)}
        for name, arr in layers.items():
            tifffile.imwrite(os.path.join(d, f'{fid}_{name}.tif'), arr)
            tifffile.imwrite(os.path.join(d, f'{fid}_crop_{name}.tif'), arr[crop])
        s, cond, mag = group(key)
        cc = cons[crop]
        man.append(dict(field_id=fid, key=key, series=s, condition=cond, magnification=mag, pixel_um=true_px(key),
                        consensus_objects_field=info['consensus_objects'],
                        consensus_objects_crop=int(len(np.unique(cc)) - (1 if (cc == 0).any() else 0)),
                        annotator_agreement_a=round(info['annot_a_agreed_frac'], 3),
                        annotator_agreement_b=round(info['annot_b_agreed_frac'], 3),
                        disputed_pct=round(info['disputed_pct'], 1)))
    import csv
    if man:
        with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(man[0])); w.writeheader(); w.writerows(man)
    for r in man:
        print(r)

if __name__ == '__main__':
    main()
