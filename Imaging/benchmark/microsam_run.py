"""AI annotators, local only: micro-SAM (SAM1, vit_b_lm) and micro-SAM 2 (SAM2, hvit_l_cells), decoder-based AIS
on the top-hat junction projection used by pipeline v2. Masks are written locally under /data/eth_images/work/masks."""
import os, sys, time
import numpy as np
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import inputs, MASKS

def main():
    from micro_sam.v1.instance_segmentation import get_predictor_and_decoder, InstanceSegmentationWithDecoder
    from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter
    p1, d1 = get_predictor_and_decoder(model_type='vit_b_lm', device='cpu')
    a1 = InstanceSegmentationWithDecoder(p1, d1)
    p2, a2 = get_predictor_and_segmenter(model_type='hvit_l_cells', device='cpu', segmentation_mode='ais')
    for key in sys.argv[1:]:
        outp = os.path.join(MASKS, f'{key}_ai.npz')
        if os.path.exists(outp):
            continue
        cad_raw, cad_top, nuc_raw, nuc_in, um = inputs(key)
        im = (np.clip(cad_top, 0, 1) * 255).astype(np.uint8)
        t = time.time(); a1.initialize(im); l1 = np.asarray(a1.generate()).astype(np.uint32); t1 = time.time() - t
        t = time.time(); a2.initialize(im, ndim=2); l2 = np.asarray(a2.generate()).astype(np.uint32); t2 = time.time() - t
        np.savez_compressed(outp, msam1_cells=l1, msam2_cells=l2)
        print(key, 'msam1', int(l1.max()), f'{t1:.0f}s', 'msam2', int(l2.max()), f'{t2:.0f}s', flush=True)

if __name__ == '__main__':
    main()
