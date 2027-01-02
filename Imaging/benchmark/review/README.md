# Phone review of the AI cell masks (yes/no)

`build_review_html.py` writes one self-contained HTML page (`/workspace/endothelium-paper/imaging/review/cell_review.html`)
in which each of the ten annotation crops is shown with numbered cell outlines. The reviewer taps a cell once to mark it
wrong, twice to mark it merged or split, taps an empty spot to mark a missed cell, and exports a compact JSON.

Outlines shown: AI consensus on F01-F08; pipeline v2 on F09 (flow5, consensus empty; Cellpose-SAM junction+nuclei
fragments the cells there); Cellpose-SAM junctions+nuclei on F10 (flow5, consensus sparse).

`rescore_human_review.py EXPORT.json` reads that JSON and scores every method against the human-validated reference
(displayed cells minus wrong and merged/split cells; missed markers count as reference cells, found when an unmatched
predicted object covers the marker or lies within 3 px). Predictions lying mostly in merged/split cells are ignored.
Matching is Hungarian at IoU 0.5 and 0.75, as in `consensus.py`.

The HTML, the crops and the masks stay in the local analysis folder and are never committed.
