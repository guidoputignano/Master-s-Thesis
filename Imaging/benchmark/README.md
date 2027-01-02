# Imaging benchmark (branch paper/v2-imaging-benchmark)

Scripts that run pipeline v2 / v2.1 and comparators on the ETH `.nd2` files, and the
per-field aggregate results. The raw images, projections and masks are not in this
repository: they stay in a private local folder (`/data/eth_images` on the analysis
machine). Only aggregate CSV tables are committed here.

| Script | Environment | What it does |
|---|---|---|
| `nd2_table.py` | `nd2` | per-file metadata (channels, planes, recorded pixel size, stage position, time) |
| `project.py` | `nd2` | per-channel projections: EDF for widefield stacks, maximum projection for confocal stacks, the plane for single planes |
| `segment_bench.py` | Cellpose 3.1.1.3 | v2 (Cellpose `cyto3` + `nuclei`), v2.1 (`refine_v2`), marker-controlled watershed from Cellpose nuclei; A1 also rerun with the pre-correction pixel scale |
| `segment_cmp.py` | Cellpose 4.3, StarDist 0.9.2 | Cellpose-SAM (`cpsam_v2`) on junctions + nuclei and on junctions only; StarDist `2D_versatile_fluo` nuclei |
| `pjam_run.py` | Polarity-JaM 0.4.2 | Polarity-JaM features on the v2.1 masks (given mask) |
| `aggregate.py` | | per-field measures, pairwise agreement at IoU >= 0.5, nucleus agreement |

Paths inside the scripts point to the local analysis folders and must be adjusted elsewhere.
Preprocessing follows `manuscript/xi_reanalysis/xi_segment.py` of the paper repository:
min-max normalisation and a white top-hat (15 px disk at 20x, 30 px at 40x). The thesis
projections were also denoised with Cellpose (`Imaging/denoising.ipynb`); that step is not
reproduced here, so these are re-derivations, not copies of the stored v2 masks.

`subset.txt` lists the 18 flat fields used for the first run.

## AI consensus reference

| Script | Environment | What it does |
|---|---|---|
| `microsam_run.py` | micro-SAM 2.1.1 (Python 3.12, CPU) | two local AI annotators on the top-hat junction projection: micro-SAM `vit_b_lm` (SAM) and micro-SAM 2 `hvit_l_cells` (SAM 2), decoder-based automatic instance segmentation |
| `msam_variants.py` | micro-SAM 2.1.1 | the same annotators on other inputs (raw, CLAHE, inverted), used to check the flow5 failures |
| `consensus.py` | | consensus reference where the two annotators agree (matched at IoU >= 0.5, mask = intersection), and precision, recall, F1 at IoU 0.5 and 0.75 plus orientation and nematic-order agreement for each method |
| `prepare_annotation.py` | tifffile | napari-ready TIFF layers for 10 fields, whole field and central 512 x 512 crop, written to `/data/eth_images/annotation/` |
| `agree_lib.py` | | matching helper used by the checks |

Neither annotator is a Cellpose model, so the reference is independent of pipeline v2's Cellpose `cyto3`.
The two annotators are both SAM-family models, so they are independent of the pipeline but not of each other.
Cellpose-SAM uses a SAM backbone, so its scores against this reference may be flattered by shared image features;
this is a circularity risk to state with its scores. On the four flow5 fields micro-SAM 2 found very few cells,
so the consensus there is not usable and those fields are reported separately.

Results: `results/consensus_annotator_agreement_per_field.csv`, `results/consensus_scores_per_field.csv`,
`results/consensus_scores_summary.csv`, `results/annotation_manifest.csv`. `ANNOTATION_HOW_TO.md` is the one-page
guide for correcting the consensus crops in napari.
