"""Project selected .nd2 fields to per-channel 2D images (local only; outputs stay under /data/eth_images).

Projection choice follows the xi_reanalysis path (manuscript/xi_reanalysis/xi_export.py, xi_segment.py):
confocal stacks -> maximum projection; widefield stacks -> extended depth of focus (EDF);
single planes -> the plane. Channels are identified by name: 395 = nuclei (DAPI), 470 = junctions,
555 = Golgi (A1) or F-actin (Wu series, per xi_reanalysis README).
"""
import os, sys, json, glob
import numpy as np, nd2
from scipy import ndimage as ndi

REPO = '/workspace/endothelium-paper/repo/Imaging/Validation'
sys.path.insert(0, REPO)
from export_nd2 import zcyx, best_planes  # noqa: E402

RAW = "/data/eth_images/raw/Guido Putignano Master's Thesis Data"
OUT = '/data/eth_images/work/proj'

def edf(stack_c, sigma=2.0, window=31):
    z = stack_c.shape[0]
    if z == 1:
        return stack_c[0].astype(np.float32)
    energy = np.empty(stack_c.shape, np.float32)
    for i in range(z):
        p = ndi.gaussian_filter(stack_c[i].astype(np.float32), 1.0)
        energy[i] = ndi.gaussian_filter(ndi.laplace(p) ** 2, sigma)
    depth = ndi.median_filter(energy.argmax(0), size=window)
    return np.take_along_axis(stack_c, depth[None].astype(np.intp), axis=0)[0].astype(np.float32)

def chan(names, tag):
    for i, n in enumerate(names):
        if tag in n:
            return i
    return None

def project(path):
    key = os.path.basename(path)[:-4]
    with nd2.ND2File(path) as f:
        names = [c.channel.name for c in f.metadata.channels]
        stack = zcyx(f)
    confocal = any('Confocal' in n for n in names)
    if confocal:
        src, how = stack.max(0), 'mip'
    elif stack.shape[0] > 1:
        src, how = np.stack([edf(stack[:, c]) for c in range(stack.shape[1])]), 'edf'
    else:
        src, how = stack[0], 'single_plane'
    i_n, i_j, i_r = chan(names, '395'), chan(names, '470'), chan(names, '555')
    np.savez_compressed(os.path.join(OUT, key + '.npz'), nuc=src[i_n].astype(np.float32),
                        junc=src[i_j].astype(np.float32), red=src[i_r].astype(np.float32),
                        projection=how, channels='|'.join(names))
    return key, how

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for k in sys.argv[1:]:
        hits = glob.glob(os.path.join(RAW, '*', k + '.nd2'))
        assert len(hits) == 1, (k, hits)
        if os.path.exists(os.path.join(OUT, k + '.npz')):
            continue
        print(*project(hits[0]), flush=True)
