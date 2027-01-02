# AI reviewers on the blind segmentation review (blind review v2, part 1)

On 2 January 2027 two AI models reviewed the same 108 single-object items that Guido (GP) had judged blind. Each item shows a junction-channel crop with one outline in yellow beside the same crop without the outline, and the question is "Is the outlined region exactly one whole cell?" (yes, no or unsure). The method, field, series and condition were hidden from every reviewer. Guido approved sending these 108 crops to Anthropic and OpenAI through T3 Code. Nothing else was sent: no full fields, no raw files, no masks and no key.

## How the review was run

The item images were taken from the review page itself. Each PNG (P001.png to P108.png) places the outlined panel on the left and the plain panel on the right, decoded from the JPEGs embedded in `blind_review_v2.html`, so the AI reviewers saw the same pixels Guido saw. Re-rendering the items with the builder's `render_item` reproduced the embedded images exactly (mean absolute difference 0). The files sit in `/data/eth_images/ai_review/items/`, outside any git repository, and carry no metadata.

Reviewer A was Claude (`claudeAgent`, claude-opus-5-6) and reviewer B was Codex 2 (`codex_2`, gpt-6.3-astra). Each had its own thread in a T3 project whose folder holds only the 108 PNGs. Both received the same instruction, which stated the page question and the criterion Guido applied: exactly one whole cell, not merged with neighbours, not a fragment, not including bare gaps, with unsure allowed. Neither saw the key, Guido's answers or the other model's answers. The work went in three batches of 36. The activity logs show that each model opened all 108 images with its image viewer. As a check, each batch asked for a one-sentence description of two items (P012, P030, P045, P066, P079, P101), and every description matched the image.

## Precision by method

Counts are out of 18 items per method. Precision is the post-stratified estimate used by `score_blind_review_v2.py`, with its 95 % interval.

| Method | GP yes/no/unsure | GP precision | Claude yes/no/unsure | Claude precision | Codex yes/no/unsure | Codex precision | Majority precision |
|---|---|---|---|---|---|---|---|
| Cellpose-SAM, junctions only | 16/1/1 | 0.89 (0.64–0.98) | 14/2/2 | 0.87 (0.56–0.97) | 14/4/0 | 0.85 (0.59–0.95) | 0.88 (0.63–0.97) |
| Pipeline v2 | 17/1/0 | 0.83 (0.58–0.95) | 11/5/2 | 0.77 (0.52–0.90) | 9/4/5 | 0.73 (0.48–0.88) | 0.80 (0.55–0.92) |
| Pipeline v2.1 | 13/5/0 | 0.79 (0.54–0.92) | 7/7/4 | 0.73 (0.48–0.86) | 8/9/1 | 0.60 (0.34–0.80) | 0.74 (0.50–0.87) |
| AI consensus | 14/3/1 | 0.73 (0.44–0.94) | 13/4/1 | 0.88 (0.60–0.97) | 11/6/1 | 0.72 (0.42–0.93) | 0.72 (0.43–0.93) |
| Cellpose-SAM, junctions + nuclei | 14/3/1 | 0.81 (0.58–0.91) | 7/10/1 | 0.58 (0.35–0.76) | 7/9/2 | 0.60 (0.37–0.78) | 0.60 (0.37–0.78) |
| Watershed, Cellpose nuclei | 8/7/3 | 0.59 (0.36–0.77) | 4/14/0 | 0.26 (0.12–0.46) | 5/12/1 | 0.41 (0.24–0.62) | 0.42 (0.25–0.63) |

The majority vote counts yes and no votes only, so an unsure answer is an abstention. Six items ended in a tie and are left out of the majority estimate.

## Agreement

| Pair | Items both yes/no | Agreement | Cohen's kappa | All items, unsure as a category: agreement | kappa |
|---|---|---|---|---|---|
| GP – Claude | 93 | 76.3 % | 0.47 | 66.7 % | 0.37 |
| GP – Codex | 93 | 76.3 % | 0.49 | 66.7 % | 0.38 |
| Claude – Codex | 89 | 91.0 % | 0.82 | 75.9 % | 0.58 |

Fleiss' kappa across the three reviewers is 0.61 on the 85 items that all three answered yes or no, and 0.44 on all 108 items with unsure as a third category.

## What the comparison shows

The two AI reviewers agree with each other far more than either agrees with Guido. Both are stricter than he is. Where Guido said yes, Claude said no 20 times and Codex 21 times, while the reverse happened only twice and once. On 14 items both models said no where Guido said yes. Their notes describe outlines that enclose a bare gap, hug a nucleus without following a cell boundary, or run past the membrane into a neighbour.

The ranking changes in degree but not in its broad shape. For Guido, pipeline v2 (17 yes) and Cellpose-SAM junctions only (16) were the top two, with Cellpose-SAM junctions plus nuclei and the AI consensus at 14, v2.1 at 13 and the watershed at 8. Both models put Cellpose-SAM junctions only first (14 yes each) and pipeline v2 second (11 and 9). The watershed stays last for every reviewer. The largest drop is Cellpose-SAM with nuclei, which Guido rated close to v2 and both models rated near the watershed. Pipeline v2.1 also falls, and Claude marked four of its items unsure. With 18 items per method the intervals overlap widely, so no reviewer separates the top methods from each other with confidence. What the AI review does support is that pipeline v2 is in the leading group together with Cellpose-SAM junctions only, and that the watershed is clearly worse.

One item needs Guido's eye. On P038 he answered yes and wrote "it's an hole", while both models answered no because the outline encloses a dark area with no nucleus. If that yes was meant as a no, the disagreement is smaller than these counts suggest.

## Caveats

The AI reviewers are models, not independent human experts, and they should be described that way in the paper. They share training data and possibly similar visual biases, which fits their high mutual agreement. Each panel is a 384 × 384 JPEG as shown on the page, and the models could not zoom the way a person can on a desktop. The models gave more unsure answers on pipeline v2 (Claude 2, Codex 5) than Guido did (0), and unsure answers are excluded from precision, so the denominators differ between reviewers. Part 2 (recall) was not given to the models. Recall therefore remains unmeasured by this exercise.

## Files

Scripts: `Imaging/benchmark/review/export_blind_items.py` and `Imaging/benchmark/review/reviewer_agreement.py`. Aggregate tables are in `Imaging/benchmark/review/results_ai_reviewers/`. The exports (`ai_blind_v2_claude.json`, `ai_blind_v2_codex.json`), the item-level tables, the key, the page and the images stay local.
