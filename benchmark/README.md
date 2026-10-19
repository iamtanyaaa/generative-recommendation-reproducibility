# Temporal benchmark

Train native recommendation models on the same prepared Beauty 2014, Video Games
2023, Yelp and Yambda-50M datasets. This is a common evaluation protocol; the
measured author-protocol reproductions remain in [`reproduced/`](../reproduced/README.md).

## Code

| Module | Responsibility |
| --- | --- |
| `run.py` | Command-line entry point |
| `profiles.py` | Load dataset profiles, validate geometry and resolve pass/update budgets |
| `search.py`, `cache.py`, `reporting.py` | Five-candidate selection, verified prerequisite reuse and progress reports |
| `trainer.py`, `refit.py` | Native-objective training, checkpoint selection and fresh refit |
| `training_data.py`, `adapters/diffgrm.py` | Native training windows and padding |
| `adapters/` | Explicit model bindings and their training/recommendation interface |
| `native.py`, `preparation.py` | Native config translation and SETRec CF / EPIC backbone preparation |
| `features.py`, `text_features.py`, `tokenizer.py` | Frozen item features and phase-fitted SID construction |
| `data.py`, `adapters/catalog.py`, `evaluator.py` | Prepared queries, item-ID grounding and common ranking metrics |
| `rq1.py` | Frozen-checkpoint target comparison, recommendation export and result tables |
| `candidates.py` | Export independent validation profiles from small grids or explicit candidates |

Model computations come from `reproduced/`, including MaskGR.

`adapters/interface.py` defines a structural `ModelAdapter` protocol, without a
shared model superclass. Each adapter constructs its optimizer, computes normalized
gradients with `backward_batch`, and returns canonical item IDs with `recommend`.
`recommend` accepts raw canonical histories and preserves their event spans;
private `_predict` helpers handle already mapped tensors within each adapter.
Raw histories retain their lengths until model-specific padding. The trainer owns
optimizer steps, clipping, scheduling, validation and checkpoint persistence.
`backward_batch` may return `None` for MaskGR's empty random masks; this consumes
a batch without advancing optimizer time. Additive objectives reuse
`adapters/optimization.py`; eSASRec retains its shared batch dropout graph, while
EPIC, SETRec and random-mask DiffGRM retain full-batch objectives.

Feature/tokenizer fitting and prerequisite model training are explicit preparation
stages, not constructor side effects. Adapters reuse model computations from
`reproduced/`; benchmark profiles specify the shared-protocol adaptations rather
than claiming an unchanged author recipe.

## Data and evaluation

First generate prepared inputs from public source files using the
[dataset preprocessing instructions](../docs/data/datasets.md), for example:

```bash
python -m sidrec.data prepare --dataset amazon-2014-beauty \
  --raw-dir "$DATA_DIR/beauty/raw" --download --output "$RUN_DIR/beauty-prepared"
```

This creates `train.parquet`, `validation.parquet`, `test.parquet`,
`item_mapping.parquet`, `item_metadata.parquet` and `manifest.json`. Historical
notebook layouts can optionally be read by `sidrec.data.notebook_artifacts`. No command below
reprocesses, renumbers, filters or resplits these inputs.

- Selection fits train only and predicts all unique targets in the validation
  time window from the train history. Primary selection: **warm NDCG@10**.
- Each user contributes one ranking. Warm targets belong to the fitting catalog;
  users without usable history or warm targets are excluded from warm metrics.
  Reports also contain broader scopes and their denominators.
- Seen items remain eligible. Rankings contain unique item IDs; invalid generated
  IDs receive no popularity refill. Every method uses the same metric formulas.
- Refit initializes new weights and optimizer, fits train+validation and evaluates
  test once using train+validation history. Test never selects candidates or epochs.
- Each stage replays its validation-selected number of training passes. Its
  warmup/decay schedule is rescaled to the larger fitting dataset without
  compressing the original schedule to the early-stopping point.

The temporal runner defaults to linear warmup followed by linear decay as a common,
budget-relative training schedule. This is an engineering convention, not a
measured advantage over native schedules. RPG's author trainer uses cosine decay
and 10,000 warmup updates; its native reproduction retains those settings.
Explicit RPG supplementary profiles use `runtime.lr_schedule: cosine` and retain
their original warmup duration through `runtime.warmup_passes`.

## Supplementary validation experiments

[`beauty_refinement.yaml`](../configs/experiments/beauty_refinement.yaml) records
five small 2-by-2 grids anchored to completed validation winners, with sources
and rationale. This is additional tuning after the original search; historical
test results have already been observed. Exact new LR/dropout ranges are hypotheses,
not published optima. No supplementary MaskGR grid is defined here;
eSASRec and TIGER remain fixed references.

The grids include previously measured controls, not four necessarily new runs.
DiffGRM retains both hidden widths because their ordering reversed between the
previous learning rates; EPIC retains both measured adapter learning rates and
tests a larger candidate budget. The configuration records control convergence:
the completed Beauty winners did not peak at the final pass. Do not transfer that
conclusion to budget-limited runs on other datasets. Extending an exhausted decay
with near-zero learning rates is not a meaningful longer-training comparison;
declare the new schedule horizon and warmup explicitly as a separate experiment.

[`videogames_refinement.yaml`](../configs/experiments/videogames_refinement.yaml)
contains four justified additions: two RPG optimization candidates, one longer
LLaDA schedule and one EPIC candidate-budget experiment. It does not repeat the
completed DiffGRM width search. EPIC requires a matched selection backbone before
its result can be interpreted as an adapter-only comparison. SETRec mixing weights
are proposed for validation-only evaluation; that selection flow is not implemented
by this exporter.

No supplementary Yelp or Yambda grid is included.

Use `--specification` to choose a dataset's refinement file. Each method may specify
either a Cartesian `grid` or an explicit `candidates` list; counts need not be equal.
Duplicate resolved profiles are rejected. Historical controls are references until
data, configuration and relevant code compatibility are verified. A completed
historical refit is never a replacement for a train-only selection checkpoint.

Export four independent profiles, then run each with the existing `train` command:

```bash
python -m benchmark.candidates --model llada_rec --output "$RUN_DIR/candidates"
python -m benchmark.run train --model llada_rec --data "$RUN_DIR/beauty-prepared" \
  --features "$RUN_DIR/beauty-features" --profile "$RUN_DIR/candidates/candidate-01.yaml" \
  --device cuda --output "$RUN_DIR/candidate-01"
```

Each candidate selects on validation only. After all eligible candidates finish,
compare warm NDCG@10 and run `python -m benchmark.run refit --data "$RUN_DIR/beauty-prepared"
--features "$RUN_DIR/beauty-features" --selection-dir "$WINNER_DIR" --device cuda
--output "$REFIT_DIR"` once for the winner. SETRec additionally needs its
`--base-model` input. Existing controls are reusable only after source, data,
native configuration and stage-budget compatibility checks; otherwise rerun
the control. This exporter does not submit jobs or automatically select/refit.
Keep preparation caches phase-specific, preserve full coupled EPIC/SETRec batches,
and verify durable output/checkpoint checksums before marking a candidate complete.

**History lengths count interactions, not tokens.** Token expansion and padding
remain model-specific: RPG uses its initial dense window followed by sliding
last-target windows; DiffGRM uses native prefix/sliding contexts; MaskGR supervises
all tokens; eSASRec uses dense next-item transitions. Other methods preserve their
native prefix objectives. SETRec pads each batch to its actual longest history.

RPG uses full-catalog scores. Other methods retain their configured native
retrieval/decoding and SID collision handling. Different objectives, batch sizes,
capacities and decoding procedures are intentional whole-method differences;
this comparison does not isolate decoding alone or equalize FLOPs.

## Profiles and search

[Parameters of the reported checkpoints](../docs/reproduction/final_parameters.md).

- [`benchmark/<dataset>/<model>.yaml`](../configs/experiments/benchmark/) contains
  an editable starting recipe, architecture, tokenizer and stage budgets.
- [`benchmark_defaults.yaml`](../configs/experiments/benchmark_defaults.yaml)
  supplies shared runtime defaults and the profile registry.
- [`benchmark_search.yaml`](../configs/experiments/benchmark_search.yaml) is the
  executable search definition: exact ranges for all four datasets, fixed
  settings, source links and rationale. These are proposed ranges, not measured optima.

| Method | Four candidates: two values on each axis | Fifth candidate |
| --- | --- | --- |
| RPG | Learning rate × SID positions | Winner of four with alternate history |
| DiffGRM | Learning rate × decoder width | Same |
| LLaDA-Rec | Backbone depth × history-loss weight | Same |
| EPIC | Adapter learning rate × recent-history count | Same; rebuild backbone for changed context |
| SETRec | Semantic-query count × reconstruction weight | Same; CF retains its separate history |
| MaskGR | Learning rate × batch of training windows | Same |

Text history alternatives are 50→20 for RPG/DiffGRM/SETRec and 20→50 for
LLaDA/EPIC/MaskGR. Yambda uses 100→200 for RPG/DiffGRM and 50→100 for the others.
eSASRec and TIGER retain fixed reference recipes and are not searched.

The optional `--followup rpg_beauty` selects the supplementary Beauty recipe in
the same search YAML: LR {0.001, 0.003} × SID positions {32, 64}, history 20,
with four selection trainings and one fresh winning refit. History stays fixed;
candidate 3 repeats the previous winner.
Temperature 0.03, batch 256, architecture and the temporal schedule remain fixed.
The YAML records source evidence, validation observations and the rationale.
Together with the first search this costs **nine selection trainings and two refits**;
report it separately from the original equal-budget comparison. It is not a
declared Yelp or Yambda search and cannot be selected for those datasets.

The default `search` runs **five selection trainings and one winning refit**,
sequentially, with seed 2024. Four candidates form the declared 2×2 grid; candidate
five starts afresh from the best grid configuration with alternate history.
Selection compares all five, breaking ties by candidate number. A failed candidate
stops the job with a report; zero/nonfinite validation cannot win or trigger refit.

Budgets count complete pipelines, including prerequisite stages. Identical SID,
SETRec CF and EPIC backbone preparations can be reused within selection only after
checking data, feature, recipe, seed and source identities and cached-file hashes.
A changed SID layout/context invalidates the affected preparation. Refit rebuilds
learned preparation on train+validation. Model initialization and training RNG are
reset independently of cache hits. No unrelated update cap shortens a candidate's
pass ceiling; validation cadence and warmup scale with its actual training windows.

## Commands

Use the directory variables from the [root README](../README.md#2-installation).
`DATA_DIR` holds raw downloads; prepared Parquet directories are written under
`RUN_DIR`. The examples below assume Yelp was prepared as `$RUN_DIR/yelp-prepared`
using the dataset guide. Install the runtime dependencies first. Inputs, local encoder snapshots
and outputs must be outside the checkout. Text datasets use the same pinned
Sentence-T5-base encoder; Yelp has a separate business-text builder.

```bash
python -m benchmark.run prepare-features \
  --data "$RUN_DIR/yelp-prepared" --encoder "$MODEL_DIR/sentence-t5-base" \
  --device cuda --output "$RUN_DIR/yelp-features"

python -m benchmark.run search --model rpg \
  --data "$RUN_DIR/yelp-prepared" --features "$RUN_DIR/yelp-features" \
  --device cuda --output "$RUN_DIR/yelp-rpg-search"
```

Use `--plan-only` with a new output to validate all four candidates and every
possible fifth configuration without training. Use `--search-config` for an
explicit alternative search file or `--profile` for an explicit base recipe.
SETRec also needs `--base-model "$MODEL_DIR/t5-small"`.
Yambda reads prepared audio vectors directly, so omit `--features`.

For a fixed eSASRec/TIGER reference (and any explicitly chosen single profile):

```bash
python -m benchmark.run train --model esasrec --refit \
  --data "$RUN_DIR/yelp-prepared" --device cuda --output "$RUN_DIR/yelp-esasrec"
```

A separate `refit --selection-dir /path/to/selection` command is also available.
`score-checkpoint --checkpoint /path/to/refit/final.pt --split test` reloads the
final model; it verifies the prepared input identity. SETRec additionally requires
its original T5 snapshot. Reuse the same feature cache when fitting text refits.

## RQ1: next interaction versus the held-out window

Use the **same final refit checkpoint and top-20 ranking** for both target definitions.
This analysis does not retrain or select a different model. Histories contain only
train+validation events, truncated with the checkpoint's original context length.
The fitting catalog, model-specific decoding, evaluation batch size and RNG stay
unchanged. No semantic encoder, SID fitting or prerequisite training is run.

```bash
python -m benchmark.run score-checkpoint --rq1 --split test \
  --data "$RUN_DIR/yelp-prepared" --checkpoint "$RUN_DIR/yelp-rpg/refit/final.pt" \
  --reference-metrics "$RUN_DIR/yelp-rpg/refit/metrics.json" \
  --device cuda --output "$RUN_DIR/yelp-rpg-rq1"

python -m benchmark.rq1 \
  --reports "$RUN_DIR/yelp-rpg-rq1/metrics.json" "$RUN_DIR/yelp-esasrec-rq1/metrics.json" \
  --output "$RUN_DIR/rq1-summary"
```

SETRec still needs `--base-model` with its original T5 snapshot. A selection
checkpoint or changed prepared artifacts are rejected. Reference metrics identify
the checkpoint by SHA256; the original window metrics and counts must match on
reload (metric tolerance: absolute 1e-6, relative 1e-5). A mismatch retains the
diagnostic report and fails the job instead of silently accepting a different run.

`metrics.json` keeps the original `window` evaluation over all warm-eligible users.
Its separate `comparison` evaluates **both** targets on users with nonempty fitting
history and a first test event in the fitting catalog. Next-item uses that first
event; window uses all unique warm targets. A cold first event excludes the user
from both comparison modes, even if later targets are warm. Do not compare the
original broader window cohort directly against the restricted next-item cohort.

Event order and timestamp precision come from the prepared files. Equal timestamps
retain file order; users with distinct items tied at the first timestamp are
counted explicitly. Repeated/seen items remain eligible. Invalid and duplicate
recommendations retain their rank slots, with no additional refill or reranking.
The history never incorporates held-out events.

`predictions.jsonl.gz` contains canonical item IDs and per-user metrics for offline
analysis. No new weights are written. Summary output is one JSON plus a Markdown
table; it includes separate matched-cohort ranks and differences from eSASRec.
It verifies cohort/data/catalog identities and rejects multiple runs of one method
on a dataset: choose the intended checkpoint explicitly and record its selection policy. Keep extra
searches such as the RPG follow-up in a separate summary. This analysis measures
quality sensitivity, not latency or training-seed uncertainty.

## Search results

- `report.html`: offline validation curves, candidate scores and selected winner.
- `search.json`, `search.yaml`, `winner.yaml`: progress, exact search and winning recipe.
- `trial-01/` … `trial-05/`: resolved configurations and every training/validation
  point in JSONL, including separate CF/backbone reports where applicable.
- `events/`: TensorBoard curves (`tensorboard --logdir /path/to/search/events`).
- `refit/final.pt`, `refit/config.json`, `refit/metrics.json`: final weights, settings
  and test results. Checkpoint SHA256 is recorded in the metrics.

Optional `--clearml-project PROJECT` streams candidate validation curves into one
ClearML task using the environment's existing credentials. No credentials are
created by this code. The local HTML, JSONL and TensorBoard reports work offline.
Only the final refit checkpoint is retained after successful search verification;
failed runs keep their diagnostic outputs. Results are written to the given output,
without an additional object-storage upload.

To continue an interrupted search, pass `--reuse-completed /path/to/previous/results`
with a new output directory. Reuse only a stopped job's exported results. Completed
candidates require matching profiles, data and verified checkpoint hashes. A changed
source revision or evaluation batch triggers a validation recheck. Previously completed
preparation can be reused explicitly when its recipe, inputs, seed and runtime match.

Use `--max-new-candidates 1` to export after each new candidate. Continue from each
partial result; after all five candidates, the next invocation performs the winning
train+validation refit and test evaluation. `--wall-hours 60` saves and pauses before
a platform wall limit. These boundaries do not change the search or training budget.

Training snapshots (`resume.pt`) contain model, optimizer, scheduler, best checkpoint,
random generators and shuffled-loader position. Recovery requires the same training
configuration and runtime. Interrupted validation is repeated from its saved state.
Old weight-only checkpoints cannot resume an optimizer step: unfinished old candidates
restart from initialization, while completed candidates and preparation remain reusable.
ClearML, when enabled, also receives periodic resume snapshots. Reports, original curves
and configs remain in the result directory; source results are never modified.

## Runtime boundaries

Temporal training is currently **FP32, one process on one GPU**; `torchrun` is
rejected. Native reproduction runners have their own DDP implementations.
Microbatch accumulation preserves native loss denominators. SETRec and EPIC use
coupled full-batch objectives: their training memory is determined by the actual
batch, while `micro_batch_cap` controls evaluation.

`runtime.evaluation_batch_size` optionally sets a separate validation/test batch,
also retained for checkpoint scoring. Without it, evaluation uses the smaller of
the global training batch and `micro_batch_cap`. Yambda DiffGRM uses 8 evaluation
users to bound beam-expanded KV memory at width 512 and history 200; training keeps
batch 1024, microbatch 64 and beam 256.

For Yambda only, TIGER and MaskGR use a **16,384-entry collision suffix** (maximum
16,383 colliding items with the native one-based numbering). Semantic codebooks
remain 256-way, SID lengths remain four/five tokens and decoding rounds are unchanged.
Missing audio uses the known fitting-catalog mean; events and item IDs are preserved.
Actual collision groups are checked separately during selection and refit.

CPU tests verify execution and numerical contracts. Full-data GPU memory, elapsed
time for all eight models and resulting recommendation quality require real runs.

### Text encoder identity

Shared text-feature preparation checks local Sentence-T5-base weights, tokenizer,
and module configs against the public file hashes in
`configs/semantics/sentence_t5_base_files.json`. Verification works offline and
rejects missing, modified or unexpected files; Hub `.cache` and Git bookkeeping
are ignored. Use the pinned revision in the root installation instructions.
New feature manifests use version 2 and record verification evidence. Version-1
caches are read without rewriting them, with an explicit warning that their
encoder origin was not verified. This warning does not establish that their
weights were wrong, and does not trigger recomputation or training.


## RQ1 item diagnostics and figures

The target comparison above is supplementary; the paper's item diagnostics use
**all warm users** from the original window evaluation. First export rankings
with `score-checkpoint --rq1` and a matching `--reference-metrics` for each model.
Activate the [analysis environment](../README.md#plotting-dependencies) before
plotting. Then combine the chosen models for one dataset:

```bash
python -m benchmark.recommendation_diagnostics \
  --data "$RUN_DIR/yelp-prepared" \
  --reports "$RUN_DIR/yelp-rpg-rq1/metrics.json" "$RUN_DIR/yelp-esasrec-rq1/metrics.json" \
  --output "$RUN_DIR/yelp-diagnostics"
python -m benchmark.plot_rq1 \
  --report "$RUN_DIR/yambda-diagnostics/metrics.json" \
  --output-dir "$RUN_DIR/rq1-figures"
```

For the figure, first run the same diagnostic command on Yambda rankings and
prepared data, writing `yambda-diagnostics`. The plotting command exports only
`rq1-repeat-novel.pdf` and `.png`, the figure retained in the final RQ1 section.
Popularity and distinct-hit calculations remain in the diagnostic JSON because
the manuscript still discusses them. No training occurs. Bootstrap intervals,
history perturbations and the removed heatmaps are not required by this section.

Popularity counts distinct users over **all train+validation histories**. Low,
Mid and High minimize deviation from cumulative thirds of user–item mass without
splitting equal-popularity items; at least three distinct popularity counts are
required. Conditional group Recall averages users with relevant targets in that
group. Exposure divides valid unique recommendations by all K slots, including
missing/invalid slots in the denominator. Repeat/new NDCG contributions share the
original user's IDCG; their sum equals overall NDCG. Distinct hits use the original
full-window target denominator, not an ensemble score. Input/data/prediction hashes
and reconstructed original metrics are checked before analysis.

Historical orchestration, artifact downloads and history-perturbation suites in
local work directories are not public entrypoints. These commands reproduce the
listed item diagnostics from newly generated, verified local rankings; they do
not retrieve the paper's private experiment archives or compute bootstrap CIs.
