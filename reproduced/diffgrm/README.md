# DiffGRM

RQ2: [five-setup experiment report](../../docs/reproduction/diffgrm_rq2.md).

Beauty 2014. The retained FP32, batch-1024, legacy-OCN run.

[Configuration](../../configs/experiments/reproduction/diffgrm_beauty_fp32_sids.yaml).

| Test metric | This run | Paper | Relative difference |
| --- | ---: | ---: | ---: |
| Recall@10 | 0.08353083 | 0.0876 | −4.65% |
| NDCG@10 | 0.04659907 | 0.0502 | −7.17% |

## Run

Run from the repository root after the [installation instructions](../../README.md).
Keep data, caches, checkpoints and outputs outside the checkout. Reporting is local by default; optional tracking requires explicit opt-in.

The native profile requires the original compressed Amazon 2014 archives:
[reviews_Beauty_5.json.gz](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz)
and [meta_Beauty.json.gz](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz).
Place both unchanged in `$DATA_DIR/beauty/raw`; their expected sizes and SHA256
are recorded in [the input manifest](../../configs/datasets/amazon2014_beauty.json).
The same archive downloader used by RPG can obtain and verify these raw files:

```bash
python -m reproduced.rpg.inputs --raw-dir "$DATA_DIR/beauty/raw" --download
```

This shares only archive delivery, not RPG preprocessing or tokenization. Omit
`--download` to verify existing files. Do not substitute temporal benchmark splits
or another method's prepared SIDs.

Preparation constructs native histories/texts, encodes Sentence-T5-base in FP32,
applies the configured PCA/normalization, and fits DiffGRM's OPQ/PQ tokenizer.
The encoder is pinned to `fc5d4628481afbbaaacd7af6bb07cf9d3865f781` in
[the encoder manifest](../../configs/semantics/beauty_encoders.yaml).
The command below uses an existing local snapshot; omit `--encoder-dir` to let
preparation download that pinned public snapshot. Training and evaluation reuse
the completed cache and do not refit its tokenizer. No precomputed author vectors
are needed. Keep the local encoder directory basename `sentence-t5-base`, because
it is part of cache filenames and the SID identity. For an explicit download:

```bash
hf download sentence-transformers/sentence-t5-base \
  --revision fc5d4628481afbbaaacd7af6bb07cf9d3865f781 \
  --local-dir "$MODEL_DIR/sentence-t5-base" \
  --include "*.json" "*.safetensors" "*.model" "*.txt"
```

Unlike RPG, this DiffGRM profile fits whitened PCA on training items, transforms
all items and normalizes the transformed vectors; OPQ fitting also uses training
items. The two models' caches are not interchangeable.

```bash
python -m reproduced.diffgrm.run prepare \
  --config configs/experiments/reproduction/diffgrm_beauty_fp32_sids.yaml \
  --raw-dir "$DATA_DIR/beauty/raw" --encoder-dir "$MODEL_DIR/sentence-t5-base" \
  --output-dir "$RUN_DIR/diffgrm-inputs" --no-clearml
python -m reproduced.diffgrm.run train \
  --config configs/experiments/reproduction/diffgrm_beauty_fp32_sids.yaml \
  --raw-dir "$DATA_DIR/beauty/raw" --prepared-cache "$RUN_DIR/diffgrm-inputs/cache" \
  --output-dir "$RUN_DIR/diffgrm" --no-clearml
python -m reproduced.diffgrm.run evaluate \
  --config configs/experiments/reproduction/diffgrm_beauty_fp32_sids.yaml \
  --raw-dir "$DATA_DIR/beauty/raw" --prepared-cache "$RUN_DIR/diffgrm-inputs/cache" \
  --checkpoint "$RUN_DIR/diffgrm/best.pt" \
  --output-dir "$RUN_DIR/diffgrm-evaluation" --no-clearml
```

Use fresh output directories. Training saves `best.pt`, its `best.identity.json`
sidecar and test metrics. Keep the sidecar with the weights and the prepared cache:
evaluation checks checkpoint bytes, input identity and research settings before loading.

## Notes

The remaining paper-metric gap is unresolved. This retained variant was selected
after diagnostic test comparisons; the table is not a validation-only model comparison.

[Source](https://github.com/liuzhao09/DiffGRM) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).


## RQ2: joint SID position revealing

One inference-only experiment covers Beauty LOO and Beauty, Video Games, Yelp,
and Yambda GTS. The [experiment config](../../configs/experiments/rq2.yaml)
contains common settings and five named setups with checkpoint SHA256
and evaluation batch size. It does not change training, tokenization or preprocessing.
The [report](../../docs/reproduction/diffgrm_rq2.md) records the measured results,
checkpoint provenance and limits of reproducibility.

### Inputs and commands

Run from the repository root in the existing project runtime. Keep prepared data,
checkpoints and output directories outside the checkout. The historical weights
are not distributed: their hashes identify recorded results, not public downloads.
For a new experiment, train a checkpoint using the documented native or benchmark
pipeline, then make a local copy of the RQ2 config and bind it to those exact bytes:

```bash
python - "$CHECKPOINT_DIR/best.pt" configs/experiments/rq2.yaml \
  videogames_gts "$RUN_DIR/rq2-local.yaml" <<'PYCONFIG'
import hashlib, pathlib, sys, yaml
checkpoint, template, setup, output = sys.argv[1:]
config = yaml.safe_load(pathlib.Path(template).read_text())
with open(checkpoint, "rb") as stream:
    config["setups"][setup]["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
with open(output, "x") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
PYCONFIG
```

Pass that file as `--rq2-config`; keep the selected setup's dataset and protocol.
This reproduces the experimental procedure on new weights, not the recorded
numbers. For native LOO use `beauty_loo` instead of `videogames_gts`.
Each command checks the checkpoint hash and the checkpoint-bound data identity.
Use a fresh output directory for every invocation.

Beauty LOO uses the original prepared SID cache and native SID-hit evaluator:

```bash
python -m reproduced.diffgrm.rq2 \
  --setup beauty_loo \
  --config configs/experiments/reproduction/diffgrm_beauty_fp32_sids.yaml \
  --rq2-config "$RUN_DIR/rq2-local.yaml" \
  --raw-dir "$DATA_DIR/beauty/raw" \
  --prepared-cache "$DATA_DIR/beauty/diffgrm-cache" \
  --checkpoint "$CHECKPOINT_DIR/beauty_loo/best.pt" \
  --output-dir "$RUN_DIR/beauty_loo"
```

The checkpoint's adjacent `best.identity.json` and the prepared-cache manifest
are required. Native validation/test batches contain 32 users.

The four GTS setups use the existing temporal queries and warm multi-target
Recall/NDCG@10. Use the matching prepared split parquet files, item mapping and
manifest together with the train-only `best.pt` (embedded config and SID assets).
The runner verifies their hashes and catalog; it rejects refit checkpoints.

| `--setup` | Prepared dataset | Evaluation batch size |
|---|---|---:|
| `beauty_gts` | `amazon-2014-beauty` | 64 |
| `videogames_gts` | `amazon-2023-video-games` | 64 |
| `yelp_gts` | `yelp` | 64 |
| `yambda_gts` | `yambda-50m` | 64 |

Use this command for each row, substituting its paths:

```bash
python -m reproduced.diffgrm.rq2_temporal \
  --setup videogames_gts \
  --data "$DATA_DIR/amazon-2023-video-games" \
  --checkpoint "$CHECKPOINT_DIR/videogames_gts/best.pt" \
  --rq2-config "$RUN_DIR/rq2-local.yaml" \
  --output-dir "$RUN_DIR/videogames_gts"
```

`--smoke` limits validation/test to 32 queries and timing to one warmup/two
repetitions, saving separately marked smoke results. It still runs the complete
grid. `--skip-latency --device cpu --no-clearml` is available for local checks.
These flags are not the full measured experiment. No launch is automatic.

### Experiment grid and decoder

All five strategies run together; there is no preselection-only experiment:

- `confidence`: global selection across parent beams, position groups and tokens.
- `confidence_preselect`: select top-g positions by individual maximum token
  probability within each parent, then perform token beam search for that group.
- `dependency_aware`: global confidence search penalized by completed group cost,
  current group cost and the exact minimum cost of all remaining groups.
- `dependency_only`: choose the minimum-cost ordered partition for the whole
  schedule (deterministic ties), then perform token beam search.
- `random`: uniformly select a group per parent using a dedicated seeded RNG,
  then perform token beam search; tokens are not sampled.

The six grouped schedules `[1,1,2]`, `[1,2,1]`, `[2,1,1]`, `[1,3]`, `[2,2]`,
`[3,1]` use all five strategies. `[1,1,1,1]` evaluates original-CPD-compatible
confidence, preselection and random. Singleton dependency costs are zero;
dependency-only would impose a fixed tie-broken order and is not a separate
baseline here. `[4]` is evaluated once as a shared endpoint. Five random seeds
(2024–2028) produce **34 conditions / 62 seeded evaluations / 124 rows** for two
latency batch sizes, in every setup. Historical LOO coverage is identified in
the report; missing measurements are not invented.

`rq2_decoding.decode(model, encoder_hidden, tokenizer, schedule=[2, 2],
strategy="confidence", beam_width=256, candidate_budget=256)` also accepts any
positive-integer schedule summing to SID length. All revealed tokens stay fixed.
Joint combinations reuse `combine_remaining_topk` and sum log-probabilities from
one forward pass of the parent's partial SID. Scores accumulate across rounds.
The budget is per parent/group; confidence searches more groups than preselection,
dependency-only or random. This search-space difference is intentional.

The author's final-singleton rule is retained: complete each active parent with
its most likely last token, without a new expansion. Larger final groups use
joint expansion and global pruning. `decode_ablate_confidence` remains unchanged
as a reference with different final expansion semantics. The runner checks exact
Top-10 equality and order against original CPD on the first active test batch.
Native legality/deduplication/padding are shared; final ranking uses accumulated
token scores only, never the dependency penalty. The optional `diagnostics=False`
argument to original decoding disables only logging/statistics during timing.

### Dependencies, metrics and reproducibility

KL is estimated offline on validation using the frozen model, comparing each
position's distribution before/after revealing one true token. The directed and
symmetrized matrices, estimation cost and exact input identity are saved.
GTS uses one first warm validation target per eligible user for KL; lambda tuning
uses all warm targets under the existing evaluator. `--dependency-matrix` reuses
an artifact only if checkpoint, data, validation users and precision match.

Lambda is selected per schedule by validation NDCG@10 from `[0,.1,.3,1,3,10]`,
with smallest-lambda tie-breaking. At zero, dependency-aware equals confidence
for that schedule: matching scores are not evidence that dependencies help.
All tuning finishes before the test grid. Online inputs contain only history;
test labels never enter position/token selection.

LOO uses native SID-hit metrics. GTS preserves existing warm/all-user item metrics,
cold-history handling, duplicate rank slots and train-only catalog. GTS per-user
warm arrays contain only eligible users; all-user arrays and invalid-rate arrays
cover every query. Do not compare these scores directly with RQ1 refit scores.
Quality user-bootstrap intervals are not recomputed. Random mean and sample SD
remain in JSON summaries; figures show mean points without seed-spread bars.

To reproduce random results, preserve user order and evaluation batch sizes,
not just seeds: group selection consumes the generator across batches. Preserve
checkpoint, cache, precision and runtime as well; GPU/library differences may
change tie ordering or numerical results. Latency is a new measurement on each run.

### Latency, ClearML and artifacts

Use an exclusive GPU, FP32, fixed test batches of 1 and 32, ten warmups and fifty
synchronized `time.perf_counter()` measurements under `torch.inference_mode()`.
GTS records the first encodable test users used for timing. Decoding timing starts
after the encoder and ends after Top-10 SID selection; end-to-end additionally
includes the encoder and item mapping from prepared GPU inputs. Loading, KL,
metrics and logging are excluded. Batch-32 times refer to the whole batch.
Original CPD is timed directly. OOM is reported as missing latency, not a smaller
batch; concurrent GPU jobs cause a failure. Speedup uses the same run's CPD.

`results.csv/json`, `per_user.npz`, `users.json`, `runtime.json`, `timing.json`,
`lambda_selection.json`, `groupings.json`, `dependency.json` and seed summaries
are exported. Raw timing samples and 95% bootstrap intervals of mean latency
(2,000 resamples) remain separate from between-seed variation.

Local reporting produces nine Plotly figure specifications: Recall/steps, NDCG/steps,
quality heatmap, latency at batch sizes 1/32 with and without timing CI, and
directed/symmetric KL heatmaps. Timing bars appear only in the CI variants;
random SD bars are not plotted. The publication's static PDF layouts are not yet
exported by this command.

For comparison across setups, regenerate figures from completed run directories
with a common dependency color scale (no inference):

```bash
python -m reproduced.diffgrm.rq2_reporting \
  "$RUN_DIR/beauty_loo" "$RUN_DIR/beauty_gts" "$RUN_DIR/videogames_gts" \
  "$RUN_DIR/yelp_gts" "$RUN_DIR/yambda_gts" \
  --output "$RUN_DIR/rq2-figures"
```

The command writes `figures.json` and numerical summaries locally without an
account. For a standalone offline HTML page, install
`python -m pip install -r requirements/analysis.txt` and add `--html`.
Remote figure upload is optional via `--clearml-project` in this reporting command;
in inference runners use `--clearml` explicitly.

Use local prepared-data and checkpoint directories supplied through the CLI above.
Build temporal inputs from public sources with `python -m sidrec.data prepare`
(see [dataset preparation](../../docs/data/datasets.md)), then train the matching
benchmark profile before running RQ2. Native LOO uses the native preparation and
training commands in this README. Historical checkpoint hashes identify the
reported runs; those weights are not supplied by the public repository.
ClearML reporting requires the optional tracking dependency and your own account.
The historical GTS environment used `polars==1.44.2` and `pyarrow==25.0.1`;
LOO also needs `configs/semantics/`.
