# Two ways of checking the segmentation: Guido's blind verdicts and the phone outline review

Guido asked how his earlier blind review compares with the yes/no page we built for the AI consensus masks, and said that our approach left a lot to improve, while his "was also quite good". This note compares the two protocols and describes the combined protocol now prepared in `Imaging/benchmark/review/`.

## What each protocol did

Guido's review (`Imaging/Validation/verdict_session.py`, built by `Imaging/pipeline_v2/build_verdicts*.py`) showed one crop at a time with one outlined object and one question: is this exactly one whole cell, is this a gap, or are the marked nuclei separate. The reviewer answered yes, no or unsure, and the page did not say which method had drawn the outline or which condition the field came from. The items were sampled by design. In the cell block, each method's interior cells were split into those that the other method also found (IoU at least 0.5) and those it did not, and the same number was drawn from each method, condition and stratum. The final precision was then weighted back by the share of cells in each stratum. Three rounds gave 327 items, and the stratum-weighted whole-cell precision was 97 % [89–99] in round 1 and 96 % [85–99] in round 2.

Our phone page (`cell_review.html`) showed each of ten central 512 × 512 crops with every outline of one reference drawn and numbered. The reviewer tapped an outline to mark it wrong or merged/split, and tapped an empty spot where a cell was missing. For F01–F08 the reference was the AI consensus; for F09 it was pipeline v2 and for F10 Cellpose-SAM, because the consensus fails on flow5. The export gives a corrected reference for each crop, against which every method can be scored for precision and recall.

## Where they differ

**Blinding.** Guido's items hid the method, so the reviewer could not favour the pipeline he had written. Our page named the source of the outlines on every field ("AI consensus", "pipeline v2", "Cellpose-SAM"), and the outlines themselves can hint at the method. This is the clearest weakness of our page.

**The unsure option.** Guido's page allowed "unsure", and those answers were counted separately instead of being forced into yes or no. Our page had no such option: an outline was left as it was, marked wrong, or marked merged/split.

**Unit of judgement.** Guido judged one object per screen, with the plain crop beside the outlined one, so attention stayed on a single decision. Our page asked the reviewer to scan 30 to 130 numbered outlines at once on a phone screen. That is faster, but it is easy to pass over errors, and an untouched field cannot be told apart from a field that was checked and found correct. Guido's export shows the problem: he never pressed "All reviewed", and F01, F02, F07 and F08 carry no marks. F10 carries no marks either, although its note says the quality is not adequate in many samples.

**Recall.** Guido's review measured precision only, because it judged only objects that a method had produced. Our page measured missed cells through the missed-cell markers, which is its main advantage. The markers depend on the reference that is drawn, though. A reviewer looking at outlines tends to notice gaps between outlines, and on F03 six markers lie within 2 to 6 px of a consensus outline. On F09 the reference was pipeline v2 itself, so v2 cannot miss a displayed cell and its F09 precision is 1 by construction.

**Reference bias.** Correcting a pre-segmentation is quicker than drawing from scratch, but it pulls the reference towards the outlines shown, as the Tier 3 plan in `Imaging/Validation/README.md` already warns. The consensus is built from the two micro-SAM annotators, so scoring those annotators, or the consensus itself, against it is favourable to them. Guido's design avoids this for precision, because each object is judged on its own against the image.

**Reviewer independence.** Both reviews have the same limit: one reviewer, who is the author of the pipeline, and no item judged twice. Neither is an independent validation.

**Sampling.** Guido's items were stratified by method, condition and agreement, with recorded population shares, so a small sample still estimated the precision of all cells. Our page covered every outline of ten crops, which is a census of those crops but only ten fields, and it did not balance methods.

**Record of answers.** Guido's per-item answers were lost, and only totals survive. Both of our pages keep every answer in the export, so the per-item record can be stored with the paper.

**Link to the paper.** Guido's verdicts support a statement about precision: of the cells a method outputs, a given share are single whole cells. Our page supports a statement about the AI consensus as a reference and gives recall, but only for the fields that were marked, and with the biases above.

## What Guido's marks say so far

On F01–F08 he marked 2 consensus cells wrong (both on F05), 3 as merged/split (F03, F06) and 13 cells as missed (6 on F03, 5 on F04, 2 on F06). If the four unmarked fields are read as accepted, the consensus has a precision of 640/645 = 99.2 % and a recall of 640/653 = 98.0 % as a detector of cells. If only the fields with marks are read as reviewed (F03–F06), the figures are 236/241 = 97.9 % and 236/249 = 94.8 %. Merged/split outlines are counted as errors here. F09, judged on pipeline v2 outlines, has 3 missed cells and no rejected outline. F10 cannot be treated as validated.

## The combined protocol

The new page, `blind_review_v2.html`, keeps Guido's design for precision and adds the recall measurement from our page.

Part 1 shows one outlined object per screen, with the same crop without the outline, and asks "Is the outlined region exactly one whole cell?". The answers are yes, no and unsure, and the method, field and condition are not shown. The hidden key is kept in a separate file rather than inside the page. There are 108 items: 3 for each combination of six methods (pipeline v2, v2.1, Cellpose-SAM with junctions and nuclei, Cellpose-SAM with junctions only, watershed from Cellpose nuclei, and the AI consensus), three series (A1, U flow3, U flow5) and two agreement strata. An object is "supported" when at least half of the other methods have a one-to-one partner for it at IoU 0.5. Only interior objects are used, as in his rounds, and the order is randomised.

Part 2 shows eight central crops with no outlines, taken from the benchmark fields that were not in the earlier outline review, including two flow5 fields. The reviewer taps the centre of every cell. Because no outline is shown, the tap set does not favour any method, and it gives recall for every method.

Items cannot be passed without an answer, and a recall crop cannot be left without pressing "Done with this crop". The export lists any unanswered items and unfinished crops and states whether the review is complete.

A second, independent reviewer can use the same page and send a separate export. `score_blind_review_v2.py` scores each export on its own. It reports the raw yes-rate with a Wilson interval and the stratum-weighted precision with a 95 % interval, overall and per series. It reports recall from the dots, and the agreement between reviewers on items that both answered.

The combined protocol still depends on who reviews. If Guido is the only reviewer, it remains a check by the pipeline's author, and the paper should say so. A second reviewer who did not build the pipeline would remove that limit.
