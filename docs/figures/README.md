# Supplementary RQ1 figures

These additional figures accompany the paper's compact RQ1 section. They cover
all **32 model–dataset pairs**, including Yelp MaskGR and Yambda TIGER. They are
saved result figures, not new training runs. PNG previews are embedded below;
PDF links provide vector versions for closer inspection.

The selected runs use the highest warm-test NDCG@10 among eligible comparable
completed runs; Recall comes from the same checkpoint. This is posthoc test
selection, not validation-only selection. These figures compare complete systems;
they do not isolate the effect of a decoding strategy.

## 1. Accuracy across datasets

![Warm-test NDCG and Recall for eight models across four datasets](rq1-main-results.png)

[Vector PDF](rq1-main-results.pdf) · [Values and checkpoint hashes](accuracy.json)

The left panel shows NDCG@10; the right shows Recall@10. Lines connect the same
model across the four categorical datasets; they do not describe a continuous
trend. Compare models within each dataset: dataset differences in target counts
and repeat consumption also affect the absolute scores. The Yambda TIGER result
uses the collision-suffix capacity adaptation described in the paper's table note.
No confidence intervals or statistical-significance claims are attached to these
point estimates.

## 2. Popularity: retrieval and recommendation exposure

![Conditional Recall and exposure for High, Mid and Low popularity groups](rq1-popularity.png)

[Vector PDF](rq1-popularity.pdf) · [Full-precision values](diagnostics.json)

Popularity is the number of distinct users who consumed an item in the fitting
history (train plus validation for these final refits). Within each dataset,
items are sorted by popularity and split into **Low, Mid and High** groups with
approximately equal sums of these counts, keeping tied counts together. Thus the
groups have similar distinct user–item interaction mass, not equal numbers of
items. All models use the same groups.

- **Panel a:** conditional Recall@10, in percent. For each user with targets in a
  group, divide the number of retrieved relevant items from that group by the
  number of that user's relevant targets in that group; then average those users.
  A value of `1.02` means 1.02% of the group's relevant targets recovered on this
  conditional macro average. The three columns do not sum to overall Recall.
- **Panel b:** the percentage of all top-10 slots assigned to each group, averaged
  over the full warm cohort. Invalid or missing recommendations still count in the
  denominator, so a row's three percentages can sum to less than 100%.

The panels distinguish where a model allocates recommendation slots from where
it recovers relevant items. More exposure to a group does not by itself establish
better retrieval or a causal effect on overall accuracy. Rounded `0.00` values
can represent small nonzero measurements; exact fractions are in the JSON.

## 3. Relevant hits beyond eSASRec

![Recall contributions from relevant hits absent from eSASRec's top-10](rq1-complementarity.png)

[Vector PDF](rq1-complementarity.pdf) · [Full-precision values](diagnostics.json)

For each user, take the relevant items in the row model's top-10 that are **absent
from eSASRec's top-10**, divide by that user's full warm-target count, and average
across the shared warm cohort. Cells show that contribution to Recall@10 in
**percentage points**: `4.0` means a contribution of 0.04 Recall from those
model-specific hits.

This is directional relative to eSASRec. It is neither the model's total Recall
nor a predicted improvement from ensembling. Recovering different relevant items
can motivate a combination experiment, but a combined top-10 list must be
constructed and evaluated separately.

## Data and reproduction

- [accuracy.json](accuracy.json) contains the 32 aggregate measurements and their
  checkpoint SHA256 values. Recall and NDCG were checked against the same diagnostic
  checkpoint records before inclusion.
- [diagnostics.json](diagnostics.json) contains the displayed popularity and
  distinct-hit values as fractions, with public model/dataset labels.
- [manifest.json](manifest.json) records the selection policy and file checksums.
  Internal job names, local paths and scheduler registries are not included.
- [The public diagnostic pipeline](../../benchmark/README.md#rq1-item-diagnostics-and-figures)
  computes these statistics from verified local rankings and prepared histories.
  Its plotting CLI currently renders the paper's Yambda repeat/new figure; the
  additional layouts on this page are preserved static figures.

The repeat/new figure retained in the main paper is not duplicated here. History
perturbation figures are not included in this collection.
