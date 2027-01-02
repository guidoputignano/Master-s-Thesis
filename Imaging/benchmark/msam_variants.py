import sys, time
import numpy as np
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import inputs, norm
from micro_sam.v1.instance_segmentation import get_predictor_and_decoder, InstanceSegmentationWithDecoder
from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter
from skimage import exposure
p1, d1 = get_predictor_and_decoder(model_type='vit_b_lm', device='cpu'); a1 = InstanceSegmentationWithDecoder(p1, d1)
p2, a2 = get_predictor_and_segmenter(model_type='hvit_l_cells', device='cpu', segmentation_mode='ais')
for key in sys.argv[1:]:
    cad_raw, cad_top, nuc_raw, nuc_in, um = inputs(key)
    eq = norm(exposure.equalize_adapthist(cad_raw, clip_limit=0.01))
    for vn, img in (('inv_raw', 1 - cad_raw), ('inv_top', 1 - cad_top)):
        im = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        a1.initialize(im); l1 = np.asarray(a1.generate()).astype(np.uint32)
        a2.initialize(im, ndim=2); l2 = np.asarray(a2.generate()).astype(np.uint32)
        np.savez_compressed(f'/data/eth_images/work/masks/{key}_aivar_{vn}.npz', msam1_cells=l1, msam2_cells=l2)
        print(key, vn, 'msam1', len(np.unique(l1)) - 1, round((l1 > 0).mean(), 3), 'msam2', len(np.unique(l2)) - 1, round((l2 > 0).mean(), 3), flush=True)
