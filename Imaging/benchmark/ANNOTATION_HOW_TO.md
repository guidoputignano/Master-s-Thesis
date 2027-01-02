# Correcting the AI consensus masks: how to

These files stay on this computer, in `/data/eth_images/annotation/`. Please do not upload them, copy them into a git repository or send them on.

## What is here

There are ten fields, `F01` to `F10`, one folder each. `manifest.csv` lists the source file, series, condition and magnification of each one.

| Field | Series | Condition | Magnification |
|---|---|---|---|
| F01, F02 | A1 (Nafsika Chala, 70 % control + 30 % TNF-α) | static | 20x |
| F03, F04 | A1 | 1.4 Pa | 20x |
| F05 | A1 | static | 40x |
| F06 | A1 | 1.4 Pa | 40x |
| F07 | U flow3 (X. Wu) | static | 20x |
| F08 | U flow3 | 1.4 Pa | 20x |
| F09 | U flow5 (X. Wu) | static | 20x |
| F10 | U flow5 | 8 Pa → 1.4 Pa | 20x |

Each folder holds the junction image (`*_junctions.tif`), the nuclear image (`*_nuclei.tif`), the AI consensus labels to correct (`*_consensus_to_correct.tif`), a mask of the area where the two AI annotators disagreed (`*_disputed_area.tif`), and the two annotator label sets for reference. Files whose name contains `_crop_` are the central 512 × 512 px square of the same field. Please correct the crops. Together they hold about 680 consensus cells, plus the cells you add in F09 and F10.

The consensus keeps a cell only where micro-SAM and micro-SAM 2 found the same cell (IoU ≥ 0.5), and keeps only the pixels both assigned to it. It is a starting point, not a truth.

**F09 and F10 (flow5).** On the flow5 fields the second annotator found very few cells, so the consensus is nearly empty (F09's crop has no consensus cell). For these two fields start from `F09_crop_start_from_microsam1_instead.tif` and `F10_crop_start_from_microsam1_instead.tif`, and expect to draw or fix many cells.

## Steps in napari

1. Install napari once if needed: `pip install "napari[all]"` in a local Python environment.
2. Start napari and drag these three files of one crop into the window: `Fxx_crop_junctions.tif`, `Fxx_crop_nuclei.tif`, `Fxx_crop_consensus_to_correct.tif`. The labels file must open as a Labels layer. If it opens as an image, right-click it in the layer list and choose to convert it to labels.
3. Optionally add `Fxx_crop_disputed_area.tif` as a labels layer with low opacity, to see where the annotators disagreed.
4. Select the consensus Labels layer and correct it with the layer controls:
   - Paint (brush) to extend a cell to its junction, or to draw a missing cell. Give each new cell a new label number.
   - Eraser to remove label pixels that spill over a junction or cover a gap.
   - Fill bucket to fill a closed outline.
   - To split two cells that were merged, erase the bridge and repaint one of them with a new label.
   - To merge one cell that was split, paint the smaller part with the label of the larger part (pick the label with the colour picker).
5. Save the corrected layer as `Fxx_crop_corrected.tif` in the same folder (select the layer, File > Save Selected Layer(s), TIFF). Do not overwrite `*_consensus_to_correct.tif`.

## Rules

- Label every cell whose centre lies inside the crop, and draw it completely, even if it runs past the crop edge.
- A boundary follows the centre of the junction line. Where the junction is broken, close it by the shortest plausible path.
- Leave gaps (bare substrate) unlabelled, as background.
- A multinucleated cell is one label if it lies inside one continuous junction contour.
- Leave mitotic and dead cells unlabelled.
- If you cannot decide whether something is one cell or two, leave the consensus as it is and note the field and approximate position in a text file `notes.txt`.

## Time

The eight crops F01–F08 need corrections only. F09 and F10 need more drawing. A rough guess is a few hours in total, but the real time will be known after the first crop.

## What happens next

The corrected crops become the human reference. Each method (pipeline v2, v2.1, Cellpose-SAM, watershed) and the AI consensus itself are then scored against them, which shows how far the AI consensus is from a human judgement.
