# RQ2: joint SID decoding in DiffGRM

This report consolidates the completed measurements for five evaluation setups. Commands and decoder semantics are in the [DiffGRM README](../../reproduced/diffgrm/README.md); fixed checkpoint identities are in the [experiment config](../../configs/experiments/rq2.yaml). No training, preprocessing or model architecture is changed by RQ2.

## Design and interpretation

We compare how many SID positions to reveal per round and how to select them. Global confidence and dependency-aware search consider alternative position groups inside the beam. Confidence preselection, dependency-only and random choose a group first, then search token combinations. This deliberate difference also changes search work. Beam width and candidate budget per parent/group are 256. The authors’ final-singleton completion rule is preserved.

Dependency costs come from validation-only KL changes after revealing one true SID token, symmetrized across position pairs. Both dependency strategies use the same matrix; grouping considers the entire remaining schedule. Lambda is selected by validation NDCG@10 from {0, 0.1, 0.3, 1, 3, 10}. A selected zero means the method is confidence itself, not evidence for a beneficial dependency penalty.

The unified runner includes all five strategies. The shared fully parallel [4] endpoint is measured once. Four-step dependency variants are not separate measurements. Random uses seeds 2024–2028. Recorded Beauty LOO has no four-step random measurement; the unified runner will evaluate it on a future run. Existing LOO has 114 result rows; each GTS setup has 124. Two LOO CPD timing-control rows are retained separately.

LOO uses the native single-target evaluator. GTS reports warm multi-target Recall@10 and NDCG@10 through the shared temporal evaluator. Counts below distinguish all test queries from the users contributing to the primary warm metrics. Metrics across LOO and GTS are not directly comparable.

Decoding timing starts at precomputed encoder states and includes decoding, pruning, deduplication and Top-10 SID selection. End-to-end timing also includes the encoder and item-ID conversion on prepared GPU inputs. Measurements use an H100, 10 warmups and 50 timed repetitions at batch sizes 1 and 32. Batch-32 latency is the whole batch. Loading, offline KL estimation, metrics and logging are excluded.

Tables show means; random quality values are mean ± sample standard deviation across five seeds, not confidence intervals. New runs do not compute user-bootstrap metric intervals. Raw JSON retains historical fields where present. Latency CI versions remain separate figure specifications; timing uncertainty does not represent uncertainty over users or datasets.

## Main findings

- Schedules matter beyond their number of rounds: revealing useful context before a joint prediction can preserve more quality than revealing all positions at once. Beauty LOO favors confidence [1,3]; this is not a universal optimum across GTS datasets.
- Early confidence preselection restricts search and can reduce its cost, but gives up alternatives that global position–token search can retain. Its quality and latency should be evaluated together, not inferred from step count.
- Dependency penalties do not provide a consistent improvement. Six of the thirty grouped schedule/setup selections choose lambda=0. Nonzero penalties must be compared with confidence on the same schedule.
- Random exposes sensitivity to position order; its seed variation is reported separately. No significance claim follows from small differences in point estimates.
- Fewer rounds do not guarantee lower latency: joint token-combination construction and pruning also contribute. Use the measured batch size and timing scope when comparing methods.

## Recorded results and provenance

### Beauty 2014 LOO


Checkpoint SHA256: `dc7948c99732d87132793e35e33ab9685c8453895c5cb9026acafa53b5ad7873`. All test queries: 22,363; primary metric users: 22,363. KL validation examples: 22,363; offline estimation: 15.705 s.

Preselection rows and their CPD timing control were measured in a separate run. These belong to the same strategy comparison and use the same checkpoint and 22,363 users. CPD quality matches exactly. Timing cohorts are not pooled: original CPD means are 13.912 / 275.289 ms (bs1/32), while the control accompanying preselection is 14.821 / 254.516 ms. Preselection speedup uses that control. Small cross-cohort timing differences are not interpreted as method effects.

Schedule · steps | Strategy | Recall@10 | NDCG@10 | NDCG retention | Invalid slots | Decode ms bs1 / bs32 | Speedup bs1 / bs32
---|---|---:|---:|---:|---:|---:|---:
`[1, 1, 1, 1]` · 4 | confidence | 0.083531 | 0.046599 | 1.0000 | 0.000000 | 13.912 / 275.289 | 1.000 / 1.000
`[1, 1, 2]` · 3 | confidence | 0.085677 | 0.047391 | 1.0170 | 0.000000 | 11.369 / 183.386 | 1.224 / 1.501
`[1, 1, 2]` · 3 | dependency_aware | 0.085677 | 0.047391 | 1.0170 | 0.000000 | 12.741 / 184.204 | 1.092 / 1.494
`[1, 1, 2]` · 3 | dependency_only | 0.081787 | 0.045859 | 0.9841 | 0.000000 | 11.604 / 97.945 | 1.199 / 2.811
`[1, 1, 2]` · 3 | random | 0.079936 ± 0.000498 | 0.045071 ± 0.000149 | 0.9672 | 0.000000 | 10.451 / 97.313 | 1.331 / 2.829
`[1, 2, 1]` · 3 | confidence | 0.084604 | 0.047327 | 1.0156 | 0.000000 | 10.631 / 196.525 | 1.309 / 1.401
`[1, 2, 1]` · 3 | dependency_aware | 0.084604 | 0.047328 | 1.0156 | 0.000000 | 11.542 / 196.737 | 1.205 / 1.399
`[1, 2, 1]` · 3 | dependency_only | 0.080580 | 0.045843 | 0.9838 | 0.000000 | 10.517 / 98.051 | 1.323 / 2.808
`[1, 2, 1]` · 3 | random | 0.077011 ± 0.000652 | 0.043903 ± 0.000455 | 0.9421 | 0.000000 | 10.155 / 97.677 | 1.370 / 2.818
`[2, 1, 1]` · 3 | confidence | 0.069669 | 0.039902 | 0.8563 | 0.000000 | 11.885 / 162.879 | 1.171 / 1.690
`[2, 1, 1]` · 3 | dependency_aware | 0.069937 | 0.040031 | 0.8591 | 0.000000 | 11.651 / 161.772 | 1.194 / 1.702
`[2, 1, 1]` · 3 | dependency_only | 0.069579 | 0.039851 | 0.8552 | 0.000045 | 11.391 / 113.362 | 1.221 / 2.428
`[2, 1, 1]` · 3 | random | 0.068247 ± 0.000895 | 0.039065 ± 0.000418 | 0.8383 | 0.000000 | 10.349 / 104.205 | 1.346 / 2.645
`[1, 3]` · 2 | confidence | 0.084604 | 0.047900 | 1.0279 | 0.000000 | 8.202 / 106.391 | 1.696 / 2.588
`[1, 3]` · 2 | dependency_aware | 0.084604 | 0.047900 | 1.0279 | 0.000000 | 8.671 / 106.163 | 1.604 / 2.593
`[1, 3]` · 2 | dependency_only | 0.077718 | 0.044398 | 0.9528 | 0.000000 | 8.662 / 89.103 | 1.606 / 3.090
`[1, 3]` · 2 | random | 0.075831 ± 0.001165 | 0.043534 ± 0.000506 | 0.9342 | 0.000000 | 8.140 / 88.256 | 1.709 / 3.120
`[2, 2]` · 2 | confidence | 0.071144 | 0.040657 | 0.8725 | 0.000000 | 7.964 / 109.887 | 1.747 / 2.505
`[2, 2]` · 2 | dependency_aware | 0.071055 | 0.040607 | 0.8714 | 0.000000 | 8.733 / 109.448 | 1.593 / 2.515
`[2, 2]` · 2 | dependency_only | 0.071815 | 0.040417 | 0.8673 | 0.000000 | 8.951 / 98.954 | 1.554 / 2.782
`[2, 2]` · 2 | random | 0.070116 ± 0.001289 | 0.039962 ± 0.000442 | 0.8576 | 0.000000 | 8.202 / 93.956 | 1.702 / 2.931
`[3, 1]` · 2 | confidence | 0.057550 | 0.035392 | 0.7595 | 0.008720 | 12.530 / 180.091 | 1.110 / 1.529
`[3, 1]` · 2 | dependency_aware | 0.059384 | 0.035958 | 0.7716 | 0.011000 | 12.108 / 180.735 | 1.149 / 1.523
`[3, 1]` · 2 | dependency_only | 0.057819 | 0.035729 | 0.7667 | 0.011090 | 12.009 / 187.320 | 1.158 / 1.470
`[3, 1]` · 2 | random | 0.055699 ± 0.000755 | 0.034764 ± 0.000254 | 0.7460 | 0.012190 | 10.539 / 178.736 | 1.363 / 1.541
`[4]` · 1 | shared endpoint | 0.041542 | 0.028211 | 0.6054 | 0.248714 | 9.128 / 184.188 | 1.524 / 1.495
`[1, 1, 1, 1]` · 4 | confidence_preselect | 0.075214 | 0.042708 | 0.9165 | 0.000000 | 13.888 / 107.165 | 1.067 / 2.375
`[1, 1, 2]` · 3 | confidence_preselect | 0.079864 | 0.044771 | 0.9608 | 0.000000 | 11.299 / 94.632 | 1.312 / 2.690
`[1, 2, 1]` · 3 | confidence_preselect | 0.072486 | 0.041301 | 0.8863 | 0.000000 | 10.861 / 94.490 | 1.365 / 2.694
`[2, 1, 1]` · 3 | confidence_preselect | 0.066091 | 0.037752 | 0.8102 | 0.000000 | 10.897 / 110.452 | 1.360 / 2.304
`[1, 3]` · 2 | confidence_preselect | 0.073022 | 0.041651 | 0.8938 | 0.000045 | 10.198 / 86.874 | 1.453 / 2.930
`[2, 2]` · 2 | confidence_preselect | 0.070161 | 0.039982 | 0.8580 | 0.000045 | 8.395 / 93.710 | 1.765 / 2.716
`[3, 1]` · 2 | confidence_preselect | 0.054063 | 0.033665 | 0.7224 | 0.011090 | 8.975 / 199.580 | 1.651 / 1.275

Invalid slots refer to delivered predictions, not the raw invalid beam-candidate rate. GTS diagnostics include empty predictions for cold histories; their denominator differs from the primary warm metrics. Full per-seed values, raw invalid rates, end-to-end timing, medians and p95 are retained in the original run archive, which is not distributed here.

Schedule | Selected lambda | Dependency-only optimal groups (positions 1–4)
---|---:|---
`[1, 1, 2]` | 0 | [2] → [4] → [1, 3]
`[1, 2, 1]` | 1 | [2] → [1, 3] → [4]
`[2, 1, 1]` | 10 | [1, 3] → [2] → [4]
`[1, 3]` | 0 | [4] → [1, 2, 3]
`[2, 2]` | 10 | [1, 4] → [2, 3]
`[3, 1]` | 10 | [1, 2, 3] → [4]

Symmetric KL dependency matrix (nats):

Position | 1 | 2 | 3 | 4
---|---:|---:|---:|---:
1 | 0.000000 | 2.227181 | 2.152425 | 2.245632
2 | 2.227181 | 0.000000 | 2.233618 | 2.346827
3 | 2.152425 | 2.233618 | 0.000000 | 2.260715
4 | 2.245632 | 2.346827 | 2.260715 | 0.000000

The archive also preserves the directed matrix, validation lambda trials and grouping lookup for partial states.

### Beauty 2014 GTS


Checkpoint SHA256: `bf5d8db9afa8ed77ca9ae1903be36ab19a4fea3751a2ecb06ea35f01b1f99cdc`. All test queries: 6,415; primary metric users: 5,138. KL validation examples: 6,718; offline estimation: 1.613 s.

Schedule · steps | Strategy | Recall@10 | NDCG@10 | NDCG retention | Invalid slots | Decode ms bs1 / bs32 | Speedup bs1 / bs32
---|---|---:|---:|---:|---:|---:|---:
`[1, 1, 1, 1]` · 4 | confidence | 0.019533 | 0.012686 | 1.0000 | 0.000000 | 15.591 / 204.212 | 1.000 / 1.000
`[1, 1, 1, 1]` · 4 | confidence_preselect | 0.008523 | 0.005568 | 0.4389 | 0.000000 | 14.346 / 102.009 | 1.087 / 2.002
`[1, 1, 1, 1]` · 4 | random | 0.013804 ± 0.001103 | 0.008853 ± 0.000602 | 0.6978 | 0.000000 | 14.520 / 93.763 | 1.074 / 2.179
`[1, 1, 2]` · 3 | confidence | 0.019481 | 0.012471 | 0.9830 | 0.000000 | 12.118 / 129.794 | 1.287 / 1.573
`[1, 1, 2]` · 3 | dependency_aware | 0.019481 | 0.012471 | 0.9830 | 0.000000 | 13.472 / 130.934 | 1.157 / 1.560
`[1, 1, 2]` · 3 | dependency_only | 0.010145 | 0.006117 | 0.4822 | 0.000000 | 13.950 / 110.618 | 1.118 / 1.846
`[1, 1, 2]` · 3 | random | 0.012692 ± 0.000668 | 0.008288 ± 0.000533 | 0.6533 | 0.000000 | 11.862 / 93.529 | 1.315 / 2.184
`[1, 1, 2]` · 3 | confidence_preselect | 0.009757 | 0.006410 | 0.5053 | 0.000624 | 11.707 / 107.582 | 1.332 / 1.898
`[1, 2, 1]` · 3 | confidence | 0.018754 | 0.012383 | 0.9761 | 0.000000 | 12.626 / 159.599 | 1.235 / 1.280
`[1, 2, 1]` · 3 | dependency_aware | 0.018754 | 0.012383 | 0.9761 | 0.000000 | 13.615 / 160.718 | 1.145 / 1.271
`[1, 2, 1]` · 3 | dependency_only | 0.012059 | 0.006793 | 0.5354 | 0.000000 | 12.682 / 99.937 | 1.229 / 2.043
`[1, 2, 1]` · 3 | random | 0.012263 ± 0.000927 | 0.007804 ± 0.000425 | 0.6152 | 0.000062 | 11.765 / 99.672 | 1.326 / 2.049
`[1, 2, 1]` · 3 | confidence_preselect | 0.007937 | 0.005266 | 0.4151 | 0.000000 | 11.259 / 116.080 | 1.385 / 1.759
`[2, 1, 1]` · 3 | confidence | 0.016070 | 0.010008 | 0.7889 | 0.000000 | 12.166 / 138.002 | 1.282 / 1.480
`[2, 1, 1]` · 3 | dependency_aware | 0.016973 | 0.010293 | 0.8114 | 0.000000 | 12.536 / 131.662 | 1.244 / 1.551
`[2, 1, 1]` · 3 | dependency_only | 0.016711 | 0.010315 | 0.8131 | 0.000000 | 12.245 / 122.388 | 1.273 / 1.669
`[2, 1, 1]` · 3 | random | 0.011570 ± 0.000939 | 0.007792 ± 0.000406 | 0.6142 | 0.006360 | 12.826 / 157.392 | 1.248 / 1.299
`[2, 1, 1]` · 3 | confidence_preselect | 0.009420 | 0.006321 | 0.4982 | 0.013406 | 11.032 / 183.516 | 1.413 / 1.113
`[1, 3]` · 2 | confidence | 0.017909 | 0.011750 | 0.9262 | 0.000000 | 9.317 / 103.186 | 1.673 / 1.979
`[1, 3]` · 2 | dependency_aware | 0.017948 | 0.011781 | 0.9286 | 0.000000 | 9.921 / 104.260 | 1.572 / 1.959
`[1, 3]` · 2 | dependency_only | 0.009029 | 0.006334 | 0.4993 | 0.000312 | 10.269 / 106.673 | 1.518 / 1.914
`[1, 3]` · 2 | random | 0.011028 ± 0.000579 | 0.007256 ± 0.000322 | 0.5719 | 0.000624 | 9.900 / 111.016 | 1.580 / 1.841
`[1, 3]` · 2 | confidence_preselect | 0.009215 | 0.006525 | 0.5144 | 0.000624 | 9.256 / 121.452 | 1.684 / 1.681
`[2, 2]` · 2 | confidence | 0.015850 | 0.009640 | 0.7599 | 0.000000 | 8.780 / 98.631 | 1.776 / 2.070
`[2, 2]` · 2 | dependency_aware | 0.015850 | 0.009640 | 0.7599 | 0.000000 | 9.563 / 98.746 | 1.630 / 2.068
`[2, 2]` · 2 | dependency_only | 0.013628 | 0.008332 | 0.6567 | 0.000000 | 9.010 / 71.446 | 1.730 / 2.858
`[2, 2]` · 2 | random | 0.012439 ± 0.000161 | 0.008085 ± 0.000241 | 0.6373 | 0.004988 | 10.550 / 155.323 | 1.528 / 1.318
`[2, 2]` · 2 | confidence_preselect | 0.011571 | 0.007291 | 0.5747 | 0.007171 | 8.299 / 170.879 | 1.879 / 1.195
`[3, 1]` · 2 | confidence | 0.012251 | 0.008230 | 0.6487 | 0.048324 | 12.143 / 194.060 | 1.284 / 1.052
`[3, 1]` · 2 | dependency_aware | 0.011876 | 0.007983 | 0.6292 | 0.033983 | 12.417 / 191.660 | 1.256 / 1.065
`[3, 1]` · 2 | dependency_only | 0.010925 | 0.007773 | 0.6127 | 0.031021 | 12.426 / 187.033 | 1.255 / 1.092
`[3, 1]` · 2 | random | 0.008724 ± 0.000653 | 0.006488 ± 0.000523 | 0.5114 | 0.106937 | 12.363 / 196.245 | 1.261 / 1.041
`[3, 1]` · 2 | confidence_preselect | 0.007422 | 0.005616 | 0.4427 | 0.157911 | 12.443 / 192.635 | 1.253 / 1.060
`[4]` · 1 | shared endpoint | 0.005168 | 0.004161 | 0.3280 | 0.361185 | 9.319 / 189.431 | 1.673 / 1.078

Invalid slots refer to delivered predictions, not the raw invalid beam-candidate rate. GTS diagnostics include empty predictions for cold histories; their denominator differs from the primary warm metrics. Full per-seed values, raw invalid rates, end-to-end timing, medians and p95 are retained in the original run archive, which is not distributed here.

Schedule | Selected lambda | Dependency-only optimal groups (positions 1–4)
---|---:|---
`[1, 1, 2]` | 0.1 | [1] → [4] → [2, 3]
`[1, 2, 1]` | 0.1 | [1] → [2, 3] → [4]
`[2, 1, 1]` | 10 | [2, 3] → [1] → [4]
`[1, 3]` | 0.1 | [4] → [1, 2, 3]
`[2, 2]` | 0 | [1, 3] → [2, 4]
`[3, 1]` | 3 | [1, 2, 3] → [4]

Symmetric KL dependency matrix (nats):

Position | 1 | 2 | 3 | 4
---|---:|---:|---:|---:
1 | 0.000000 | 1.699040 | 1.657524 | 2.007322
2 | 1.699040 | 0.000000 | 1.600869 | 1.762090
3 | 1.657524 | 1.600869 | 0.000000 | 1.766246
4 | 2.007322 | 1.762090 | 1.766246 | 0.000000

The archive also preserves the directed matrix, validation lambda trials and grouping lookup for partial states.

### Video Games 2023 GTS


Checkpoint SHA256: `cb72de07874292cb590ebeaee2a0cde2b8bd105a1901a2c729db719e69cf0643`. All test queries: 13,963; primary metric users: 7,647. KL validation examples: 11,403; offline estimation: 2.854 s.

Schedule · steps | Strategy | Recall@10 | NDCG@10 | NDCG retention | Invalid slots | Decode ms bs1 / bs32 | Speedup bs1 / bs32
---|---|---:|---:|---:|---:|---:|---:
`[1, 1, 1, 1]` · 4 | confidence | 0.028308 | 0.016857 | 1.0000 | 0.139440 | 18.650 / 302.453 | 1.000 / 1.000
`[1, 1, 1, 1]` · 4 | confidence_preselect | 0.025369 | 0.014077 | 0.8351 | 0.139368 | 14.286 / 113.806 | 1.305 / 2.658
`[1, 1, 1, 1]` · 4 | random | 0.026190 ± 0.001176 | 0.015285 ± 0.000483 | 0.9068 | 0.139368 | 14.252 / 114.558 | 1.309 / 2.640
`[1, 1, 2]` · 3 | confidence | 0.029959 | 0.017444 | 1.0348 | 0.139368 | 13.764 / 195.648 | 1.355 / 1.546
`[1, 1, 2]` · 3 | dependency_aware | 0.030024 | 0.017467 | 1.0362 | 0.139368 | 15.573 / 198.292 | 1.198 / 1.525
`[1, 1, 2]` · 3 | dependency_only | 0.024708 | 0.014293 | 0.8479 | 0.139368 | 12.906 / 107.437 | 1.445 / 2.815
`[1, 1, 2]` · 3 | random | 0.026005 ± 0.000774 | 0.014988 ± 0.000286 | 0.8891 | 0.139368 | 11.677 / 105.022 | 1.597 / 2.880
`[1, 1, 2]` · 3 | confidence_preselect | 0.024734 | 0.013943 | 0.8271 | 0.139368 | 11.797 / 107.606 | 1.581 / 2.811
`[1, 2, 1]` · 3 | confidence | 0.028197 | 0.016283 | 0.9660 | 0.139368 | 12.748 / 211.981 | 1.463 / 1.427
`[1, 2, 1]` · 3 | dependency_aware | 0.028029 | 0.016293 | 0.9665 | 0.139368 | 13.535 / 206.770 | 1.378 / 1.463
`[1, 2, 1]` · 3 | dependency_only | 0.026768 | 0.015674 | 0.9299 | 0.139368 | 11.889 / 105.890 | 1.569 / 2.856
`[1, 2, 1]` · 3 | random | 0.025493 ± 0.000615 | 0.014452 ± 0.000438 | 0.8574 | 0.139368 | 11.364 / 107.721 | 1.641 / 2.808
`[1, 2, 1]` · 3 | confidence_preselect | 0.024659 | 0.014859 | 0.8815 | 0.139368 | 11.086 / 104.385 | 1.682 / 2.897
`[2, 1, 1]` · 3 | confidence | 0.016327 | 0.009394 | 0.5573 | 0.139368 | 12.236 / 136.703 | 1.524 / 2.212
`[2, 1, 1]` · 3 | dependency_aware | 0.016452 | 0.009463 | 0.5614 | 0.139440 | 12.992 / 141.447 | 1.435 / 2.138
`[2, 1, 1]` · 3 | dependency_only | 0.017499 | 0.009975 | 0.5917 | 0.139368 | 11.925 / 92.493 | 1.564 / 3.270
`[2, 1, 1]` · 3 | random | 0.015565 ± 0.000991 | 0.009258 ± 0.000707 | 0.5492 | 0.139368 | 11.321 / 101.208 | 1.649 / 2.989
`[2, 1, 1]` · 3 | confidence_preselect | 0.013590 | 0.007615 | 0.4518 | 0.139368 | 11.343 / 106.382 | 1.644 / 2.843
`[1, 3]` · 2 | confidence | 0.027017 | 0.015887 | 0.9425 | 0.139368 | 9.031 / 124.631 | 2.065 / 2.427
`[1, 3]` · 2 | dependency_aware | 0.026934 | 0.015829 | 0.9391 | 0.139368 | 9.643 / 124.548 | 1.934 / 2.428
`[1, 3]` · 2 | dependency_only | 0.024414 | 0.014494 | 0.8598 | 0.139368 | 9.830 / 108.265 | 1.897 / 2.794
`[1, 3]` · 2 | random | 0.022520 ± 0.000505 | 0.013149 ± 0.000373 | 0.7801 | 0.139368 | 9.037 / 109.125 | 2.066 / 2.772
`[1, 3]` · 2 | confidence_preselect | 0.023151 | 0.013599 | 0.8068 | 0.139368 | 8.924 / 110.708 | 2.090 / 2.732
`[2, 2]` · 2 | confidence | 0.016417 | 0.009802 | 0.5815 | 0.139368 | 9.247 / 95.519 | 2.017 / 3.166
`[2, 2]` · 2 | dependency_aware | 0.017902 | 0.010448 | 0.6198 | 0.139368 | 10.316 / 100.464 | 1.808 / 3.011
`[2, 2]` · 2 | dependency_only | 0.017382 | 0.010033 | 0.5952 | 0.139368 | 9.611 / 94.666 | 1.940 / 3.195
`[2, 2]` · 2 | random | 0.016521 ± 0.001222 | 0.009733 ± 0.000771 | 0.5774 | 0.139368 | 8.844 / 93.831 | 2.111 / 3.226
`[2, 2]` · 2 | confidence_preselect | 0.014558 | 0.008341 | 0.4948 | 0.139368 | 8.814 / 97.872 | 2.116 / 3.090
`[3, 1]` · 2 | confidence | 0.009880 | 0.006263 | 0.3716 | 0.143236 | 13.083 / 184.606 | 1.426 / 1.638
`[3, 1]` · 2 | dependency_aware | 0.011321 | 0.007034 | 0.4173 | 0.144740 | 11.616 / 202.499 | 1.606 / 1.494
`[3, 1]` · 2 | dependency_only | 0.011321 | 0.007044 | 0.4179 | 0.144740 | 11.537 / 202.806 | 1.617 / 1.491
`[3, 1]` · 2 | random | 0.009751 ± 0.000680 | 0.006499 ± 0.000488 | 0.3855 | 0.145499 | 12.354 / 189.897 | 1.516 / 1.593
`[3, 1]` · 2 | confidence_preselect | 0.010082 | 0.006363 | 0.3775 | 0.144310 | 13.149 / 185.912 | 1.418 / 1.627
`[4]` · 1 | shared endpoint | 0.003898 | 0.003257 | 0.1932 | 0.321134 | 9.604 / 197.220 | 1.942 / 1.534

Invalid slots refer to delivered predictions, not the raw invalid beam-candidate rate. GTS diagnostics include empty predictions for cold histories; their denominator differs from the primary warm metrics. Full per-seed values, raw invalid rates, end-to-end timing, medians and p95 are retained in the original run archive, which is not distributed here.

Schedule | Selected lambda | Dependency-only optimal groups (positions 1–4)
---|---:|---
`[1, 1, 2]` | 0.1 | [1] → [3] → [2, 4]
`[1, 2, 1]` | 3 | [1] → [2, 4] → [3]
`[2, 1, 1]` | 1 | [2, 4] → [1] → [3]
`[1, 3]` | 1 | [1] → [2, 3, 4]
`[2, 2]` | 3 | [1, 2] → [3, 4]
`[3, 1]` | 10 | [2, 3, 4] → [1]

Symmetric KL dependency matrix (nats):

Position | 1 | 2 | 3 | 4
---|---:|---:|---:|---:
1 | 0.000000 | 2.228849 | 2.402338 | 2.640223
2 | 2.228849 | 0.000000 | 2.147251 | 2.057528
3 | 2.402338 | 2.147251 | 0.000000 | 2.212841
4 | 2.640223 | 2.057528 | 2.212841 | 0.000000

The archive also preserves the directed matrix, validation lambda trials and grouping lookup for partial states.

### Yelp GTS


Checkpoint SHA256: `c940ce7f3bd9317bd620a6fa54adabab70635b29b9b73843d1b958c20d937194`. All test queries: 86,667; primary metric users: 77,659. KL validation examples: 100,806; offline estimation: 24.119 s.

Schedule · steps | Strategy | Recall@10 | NDCG@10 | NDCG retention | Invalid slots | Decode ms bs1 / bs32 | Speedup bs1 / bs32
---|---|---:|---:|---:|---:|---:|---:
`[1, 1, 1, 1]` · 4 | confidence | 0.022290 | 0.016534 | 1.0000 | 0.000415 | 14.246 / 151.916 | 1.000 / 1.000
`[1, 1, 1, 1]` · 4 | confidence_preselect | 0.010209 | 0.007615 | 0.4606 | 0.000508 | 14.324 / 163.461 | 0.995 / 0.929
`[1, 1, 1, 1]` · 4 | random | 0.010795 ± 0.000294 | 0.008093 ± 0.000215 | 0.4894 | 0.000048 | 15.085 / 135.471 | 0.959 / 1.123
`[1, 1, 2]` · 3 | confidence | 0.021612 | 0.016152 | 0.9769 | 0.000035 | 11.570 / 114.593 | 1.231 / 1.326
`[1, 1, 2]` · 3 | dependency_aware | 0.021568 | 0.016122 | 0.9751 | 0.000035 | 12.832 / 114.553 | 1.110 / 1.326
`[1, 1, 2]` · 3 | dependency_only | 0.005085 | 0.003676 | 0.2223 | 0.000081 | 17.606 / 212.243 | 0.809 / 0.716
`[1, 1, 2]` · 3 | random | 0.010324 ± 0.000314 | 0.007701 ± 0.000227 | 0.4658 | 0.000032 | 11.866 / 127.973 | 1.204 / 1.188
`[1, 1, 2]` · 3 | confidence_preselect | 0.009847 | 0.007160 | 0.4330 | 0.000346 | 11.686 / 154.007 | 1.219 / 0.986
`[1, 2, 1]` · 3 | confidence | 0.018363 | 0.013569 | 0.8207 | 0.000046 | 11.420 / 145.712 | 1.247 / 1.043
`[1, 2, 1]` · 3 | dependency_aware | 0.018364 | 0.013565 | 0.8204 | 0.000046 | 12.416 / 146.566 | 1.147 / 1.037
`[1, 2, 1]` · 3 | dependency_only | 0.005198 | 0.004020 | 0.2431 | 0.000104 | 16.253 / 221.170 | 0.876 / 0.687
`[1, 2, 1]` · 3 | random | 0.008978 ± 0.000133 | 0.006753 ± 0.000091 | 0.4084 | 0.000847 | 12.209 / 144.828 | 1.191 / 1.052
`[1, 2, 1]` · 3 | confidence_preselect | 0.007513 | 0.005793 | 0.3504 | 0.000912 | 11.322 / 172.773 | 1.258 / 0.879
`[2, 1, 1]` · 3 | confidence | 0.013134 | 0.009090 | 0.5498 | 0.000000 | 11.390 / 106.024 | 1.251 / 1.433
`[2, 1, 1]` · 3 | dependency_aware | 0.013270 | 0.009187 | 0.5556 | 0.000000 | 12.620 / 108.318 | 1.129 / 1.402
`[2, 1, 1]` · 3 | dependency_only | 0.008873 | 0.006243 | 0.3776 | 0.000000 | 12.536 / 131.108 | 1.136 / 1.159
`[2, 1, 1]` · 3 | random | 0.007765 ± 0.000170 | 0.005764 ± 0.000138 | 0.3486 | 0.006007 | 11.486 / 147.922 | 1.241 / 1.032
`[2, 1, 1]` · 3 | confidence_preselect | 0.007835 | 0.005714 | 0.3456 | 0.005100 | 11.089 / 141.155 | 1.285 / 1.076
`[1, 3]` · 2 | confidence | 0.014952 | 0.011072 | 0.6696 | 0.000000 | 8.809 / 106.646 | 1.617 / 1.424
`[1, 3]` · 2 | dependency_aware | 0.014985 | 0.011144 | 0.6740 | 0.000000 | 9.456 / 107.328 | 1.506 / 1.415
`[1, 3]` · 2 | dependency_only | 0.004157 | 0.003039 | 0.1838 | 0.000000 | 10.988 / 164.043 | 1.296 / 0.926
`[1, 3]` · 2 | random | 0.006634 ± 0.000106 | 0.005019 ± 0.000072 | 0.3035 | 0.000443 | 10.243 / 163.882 | 1.399 / 0.927
`[1, 3]` · 2 | confidence_preselect | 0.005249 | 0.004045 | 0.2447 | 0.000831 | 9.194 / 181.998 | 1.549 / 0.835
`[2, 2]` · 2 | confidence | 0.011739 | 0.008171 | 0.4942 | 0.000000 | 8.178 / 83.304 | 1.742 / 1.824
`[2, 2]` · 2 | dependency_aware | 0.011646 | 0.008115 | 0.4908 | 0.000000 | 9.078 / 83.498 | 1.569 / 1.819
`[2, 2]` · 2 | dependency_only | 0.010240 | 0.007216 | 0.4364 | 0.000000 | 10.634 / 128.554 | 1.340 / 1.182
`[2, 2]` · 2 | random | 0.007447 ± 0.000237 | 0.005406 ± 0.000096 | 0.3269 | 0.007108 | 10.915 / 148.191 | 1.329 / 1.029
`[2, 2]` · 2 | confidence_preselect | 0.008143 | 0.005677 | 0.3434 | 0.008469 | 9.749 / 134.328 | 1.461 / 1.131
`[3, 1]` · 2 | confidence | 0.009240 | 0.006741 | 0.4077 | 0.001038 | 8.224 / 111.588 | 1.732 / 1.361
`[3, 1]` · 2 | dependency_aware | 0.009240 | 0.006741 | 0.4077 | 0.001038 | 8.467 / 113.270 | 1.683 / 1.341
`[3, 1]` · 2 | dependency_only | 0.004189 | 0.003449 | 0.2086 | 0.037050 | 12.235 / 209.537 | 1.164 / 0.725
`[3, 1]` · 2 | random | 0.005699 ± 0.000193 | 0.004387 ± 0.000133 | 0.2653 | 0.066960 | 9.780 / 142.607 | 1.517 / 1.071
`[3, 1]` · 2 | confidence_preselect | 0.006359 | 0.004712 | 0.2850 | 0.026261 | 12.189 / 163.482 | 1.169 / 0.929
`[4]` · 1 | shared endpoint | 0.003147 | 0.002901 | 0.1755 | 0.153761 | 9.317 / 187.285 | 1.529 / 0.811

Invalid slots refer to delivered predictions, not the raw invalid beam-candidate rate. GTS diagnostics include empty predictions for cold histories; their denominator differs from the primary warm metrics. Full per-seed values, raw invalid rates, end-to-end timing, medians and p95 are retained in the original run archive, which is not distributed here.

Schedule | Selected lambda | Dependency-only optimal groups (positions 1–4)
---|---:|---
`[1, 1, 2]` | 3 | [1] → [4] → [2, 3]
`[1, 2, 1]` | 0.3 | [1] → [2, 3] → [4]
`[2, 1, 1]` | 3 | [2, 3] → [1] → [4]
`[1, 3]` | 3 | [4] → [1, 2, 3]
`[2, 2]` | 0.1 | [1, 3] → [2, 4]
`[3, 1]` | 0 | [1, 2, 3] → [4]

Symmetric KL dependency matrix (nats):

Position | 1 | 2 | 3 | 4
---|---:|---:|---:|---:
1 | 0.000000 | 0.894952 | 0.857666 | 0.941403
2 | 0.894952 | 0.000000 | 0.830607 | 0.908342
3 | 0.857666 | 0.830607 | 0.000000 | 1.113692
4 | 0.941403 | 0.908342 | 1.113692 | 0.000000

The archive also preserves the directed matrix, validation lambda trials and grouping lookup for partial states.

### Yambda GTS


Checkpoint SHA256: `8f4e619debb61b38a2efef1d38512db9144434b967dc8f820dfc37e1af68d0c3`. All test queries: 4,575; primary metric users: 4,572. KL validation examples: 4,590; offline estimation: 1.246 s.

Schedule · steps | Strategy | Recall@10 | NDCG@10 | NDCG retention | Invalid slots | Decode ms bs1 / bs32 | Speedup bs1 / bs32
---|---|---:|---:|---:|---:|---:|---:
`[1, 1, 1, 1]` · 4 | confidence | 0.045905 | 0.085766 | 1.0000 | 0.064699 | 22.641 / 352.413 | 1.000 / 1.000
`[1, 1, 1, 1]` · 4 | confidence_preselect | 0.045886 | 0.088967 | 1.0373 | 0.000000 | 14.283 / 163.761 | 1.585 / 2.152
`[1, 1, 1, 1]` · 4 | random | 0.047118 ± 0.000282 | 0.089393 ± 0.000239 | 1.0423 | 0.000000 | 14.241 / 166.345 | 1.590 / 2.119
`[1, 1, 2]` · 3 | confidence | 0.048922 | 0.089486 | 1.0434 | 0.013333 | 14.961 / 293.076 | 1.513 / 1.202
`[1, 1, 2]` · 3 | dependency_aware | 0.049347 | 0.091519 | 1.0671 | 0.002842 | 16.393 / 285.496 | 1.381 / 1.234
`[1, 1, 2]` · 3 | dependency_only | 0.047155 | 0.086715 | 1.0111 | 0.000000 | 13.039 / 151.147 | 1.736 / 2.332
`[1, 1, 2]` · 3 | random | 0.046640 ± 0.000608 | 0.087228 ± 0.000281 | 1.0170 | 0.000000 | 11.960 / 149.685 | 1.893 / 2.354
`[1, 1, 2]` · 3 | confidence_preselect | 0.044395 | 0.084871 | 0.9896 | 0.000000 | 12.114 / 151.588 | 1.869 / 2.325
`[1, 2, 1]` · 3 | confidence | 0.045588 | 0.085839 | 1.0009 | 0.000874 | 13.470 / 291.693 | 1.681 / 1.208
`[1, 2, 1]` · 3 | dependency_aware | 0.046500 | 0.086675 | 1.0106 | 0.000000 | 13.948 / 276.002 | 1.623 / 1.277
`[1, 2, 1]` · 3 | dependency_only | 0.043428 | 0.080794 | 0.9420 | 0.000219 | 12.012 / 149.479 | 1.885 / 2.358
`[1, 2, 1]` · 3 | random | 0.042456 ± 0.000853 | 0.079950 ± 0.001333 | 0.9322 | 0.000000 | 11.576 / 149.305 | 1.956 / 2.360
`[1, 2, 1]` · 3 | confidence_preselect | 0.042628 | 0.080356 | 0.9369 | 0.000000 | 11.535 / 145.046 | 1.963 / 2.430
`[2, 1, 1]` · 3 | confidence | 0.026410 | 0.051954 | 0.6058 | 0.004809 | 13.544 / 220.173 | 1.672 / 1.601
`[2, 1, 1]` · 3 | dependency_aware | 0.026410 | 0.051954 | 0.6058 | 0.004809 | 14.522 / 221.184 | 1.559 / 1.593
`[2, 1, 1]` · 3 | dependency_only | 0.023278 | 0.044668 | 0.5208 | 0.001530 | 11.783 / 134.818 | 1.922 / 2.614
`[2, 1, 1]` · 3 | random | 0.023671 ± 0.000575 | 0.046020 ± 0.000430 | 0.5366 | 0.001574 | 11.421 / 137.669 | 1.984 / 2.560
`[2, 1, 1]` · 3 | confidence_preselect | 0.023597 | 0.046522 | 0.5424 | 0.001967 | 11.214 / 136.854 | 2.019 / 2.575
`[1, 3]` · 2 | confidence | 0.042892 | 0.077709 | 0.9061 | 0.000000 | 10.754 / 184.029 | 2.105 / 1.915
`[1, 3]` · 2 | dependency_aware | 0.042892 | 0.077709 | 0.9061 | 0.000000 | 11.264 / 184.821 | 2.010 / 1.907
`[1, 3]` · 2 | dependency_only | 0.034664 | 0.063887 | 0.7449 | 0.000219 | 10.262 / 140.938 | 2.206 / 2.500
`[1, 3]` · 2 | random | 0.036888 ± 0.000422 | 0.067720 ± 0.000731 | 0.7896 | 0.000262 | 9.819 / 139.611 | 2.308 / 2.524
`[1, 3]` · 2 | confidence_preselect | 0.035490 | 0.064140 | 0.7479 | 0.000000 | 9.922 / 138.870 | 2.282 / 2.538
`[2, 2]` · 2 | confidence | 0.027365 | 0.052093 | 0.6074 | 0.003279 | 9.322 / 159.470 | 2.429 / 2.210
`[2, 2]` · 2 | dependency_aware | 0.027398 | 0.052188 | 0.6085 | 0.003279 | 10.029 / 160.111 | 2.258 / 2.201
`[2, 2]` · 2 | dependency_only | 0.023949 | 0.044568 | 0.5196 | 0.002186 | 9.800 / 119.851 | 2.310 / 2.940
`[2, 2]` · 2 | random | 0.023618 ± 0.000599 | 0.045469 ± 0.000557 | 0.5302 | 0.001749 | 8.976 / 119.215 | 2.525 / 2.957
`[2, 2]` · 2 | confidence_preselect | 0.024029 | 0.046382 | 0.5408 | 0.002623 | 9.160 / 119.636 | 2.472 / 2.946
`[3, 1]` · 2 | confidence | 0.015194 | 0.029909 | 0.3487 | 0.011366 | 9.629 / 163.341 | 2.351 / 2.158
`[3, 1]` · 2 | dependency_aware | 0.015155 | 0.029942 | 0.3491 | 0.011366 | 9.784 / 163.631 | 2.314 / 2.154
`[3, 1]` · 2 | dependency_only | 0.013492 | 0.025267 | 0.2946 | 0.008525 | 8.400 / 130.534 | 2.695 / 2.700
`[3, 1]` · 2 | random | 0.013449 ± 0.000393 | 0.025908 ± 0.000840 | 0.3021 | 0.009049 | 8.362 / 135.287 | 2.709 / 2.606
`[3, 1]` · 2 | confidence_preselect | 0.013964 | 0.027334 | 0.3187 | 0.008743 | 8.394 / 131.446 | 2.697 / 2.681
`[4]` · 1 | shared endpoint | 0.008168 | 0.014380 | 0.1677 | 0.038251 | 6.563 / 143.466 | 3.450 / 2.456

Invalid slots refer to delivered predictions, not the raw invalid beam-candidate rate. GTS diagnostics include empty predictions for cold histories; their denominator differs from the primary warm metrics. Full per-seed values, raw invalid rates, end-to-end timing, medians and p95 are retained in the original run archive, which is not distributed here.

Schedule | Selected lambda | Dependency-only optimal groups (positions 1–4)
---|---:|---
`[1, 1, 2]` | 10 | [1] → [2] → [3, 4]
`[1, 2, 1]` | 10 | [1] → [3, 4] → [2]
`[2, 1, 1]` | 0 | [3, 4] → [1] → [2]
`[1, 3]` | 0 | [2] → [1, 3, 4]
`[2, 2]` | 1 | [1, 2] → [3, 4]
`[3, 1]` | 0.3 | [1, 3, 4] → [2]

Symmetric KL dependency matrix (nats):

Position | 1 | 2 | 3 | 4
---|---:|---:|---:|---:
1 | 0.000000 | 2.433316 | 2.395048 | 2.416519
2 | 2.433316 | 0.000000 | 2.348906 | 2.469305
3 | 2.395048 | 2.348906 | 0.000000 | 2.308718
4 | 2.416519 | 2.469305 | 2.308718 | 0.000000

The archive also preserves the directed matrix, validation lambda trials and grouping lookup for partial states.

## Reproduction and artifact policy

Run the named setups from the README with their original prepared data and checkpoints; checkpoint SHA and prepared-data identity are checked before evaluation. Preserve evaluation batch size (32 for native LOO, 64 for GTS), user order, precision and runtime. Seeded random group choices depend on batching. Exact floating-point rankings may also depend on GPU/library versions. Latency is a fresh measurement, not a value guaranteed to repeat.

The current runner emits CSV/JSON, per-user arrays, dependency matrices, grouping tables, lambda trials, timing repetitions and runtime metadata to the local output directory. Local reporting writes Plotly figure specifications and can render a standalone HTML page with `--html`; see the README for the optional plotting dependency. Static publication PDF layouts are not yet exported. Random seed spread stays in numerical summaries, not plot bands. Cross-dataset dependency plots use a common color scale when the five outputs are reported together. ClearML upload is optional and requires an explicitly configured account.

Generated artifacts, checkpoint files, local deployment specifications and image exports are not repository contents. This Markdown report is the consolidated snapshot; checkpoint hashes above identify the measured weights; the original run archives are not distributed with this repository.
