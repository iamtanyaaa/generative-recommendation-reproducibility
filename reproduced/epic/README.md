# EPIC

Beauty 2014. The released backbone-and-adapter pipeline.

[Configuration](../../configs/experiments/reproduction/epic_author_beauty.yaml).

| Test metric | This run | Paper mean (five runs) | Relative difference |
| --- | ---: | ---: | ---: |
| Recall@5 | 0.05817645 | 0.0610 | −4.63% |
| NDCG@5 | 0.04088192 | 0.0426 | −4.03% |
| Recall@10 | 0.08326253 | 0.0866 | −3.85% |
| NDCG@10 | 0.04897965 | 0.0509 | −3.77% |

## Inputs

Use Python 3.11 and the [runtime installation instructions](../../README.md).
Set `DATA_DIR` and `RUN_DIR` to directories outside this checkout. The native
pipeline needs the raw Beauty reviews and the author's fixed semantic IDs:

```bash
python -m reproduced.epic.inputs --data-dir "$DATA_DIR/beauty" --download
```

Run from the repository root. This command downloads only missing files and
checks their compressed size and SHA256 before publishing them. Omit `--download`
to verify an existing copy without network access. The SID file is fetched through
the author's public [raw-file endpoint](https://anonymous.4open.science/api/repo/EPIC/file/semantic_ids/beauty.sem_ids),
not an HTML repository page. URLs and hashes are recorded in the dataset manifests.
If the endpoint rejects requests from a compute server (for example, HTTP 403),
download the file through the same public link on another machine and place it at
`$DATA_DIR/beauty/beauty.sem_ids`. Mount or copy that file into the execution
environment, then rerun the input command: existing files are verified, not
downloaded again. Keep the review archive at
`$DATA_DIR/beauty/raw/reviews_Beauty_5.json.gz`.

Training checks the SID checksum again;
changed upstream files are rejected instead of replacing the pinned inputs.

## Run

Train the backbone before the adapter. These commands report locally by default;
ClearML is optional and requires `--clearml`. They use one CUDA device. Add `--cpu`
to each training/evaluation command for a small local test.

```bash
python -m reproduced.epic.run prepare \
  --config configs/experiments/reproduction/epic_author_beauty.yaml \
  --source "$DATA_DIR/beauty/raw/reviews_Beauty_5.json.gz" \
  --output-dir "$RUN_DIR/epic-data" --cpu --no-clearml
python -m reproduced.epic.run pretrain \
  --config configs/experiments/reproduction/epic_author_beauty.yaml \
  --data-dir "$RUN_DIR/epic-data" --sids "$DATA_DIR/beauty/beauty.sem_ids" \
  --output-dir "$RUN_DIR/epic-backbone" --no-clearml
python -m reproduced.epic.run train \
  --config configs/experiments/reproduction/epic_author_beauty.yaml \
  --data-dir "$RUN_DIR/epic-data" --sids "$DATA_DIR/beauty/beauty.sem_ids" \
  --backbone-checkpoint "$RUN_DIR/epic-backbone/best.pt" --output-dir "$RUN_DIR/epic" --no-clearml
python -m reproduced.epic.run evaluate \
  --config configs/experiments/reproduction/epic_author_beauty.yaml \
  --data-dir "$RUN_DIR/epic-data" --sids "$DATA_DIR/beauty/beauty.sem_ids" \
  --checkpoint "$RUN_DIR/epic/best.pt" --output-dir "$RUN_DIR/epic-evaluation" --no-clearml
```

Use fresh output directories. The author profile uses up to 16,000 backbone and
8,000 adapter updates, with the configured validation early stopping. Adapter
training starts from the selected author-profile backbone and keeps its weights
frozen; it is not a substitute for backbone pretraining.

Preparation writes `catalog.json`, train/validation/test JSONL and a manifest.
Each user contributes the penultimate interaction to validation and the final
interaction to test; earlier prefixes form training examples. Histories are
truncated to 20 items, timestamp ties keep input order, and supplied five-core
reviews are not filtered or deduplicated again. This is the native leave-one-out
experiment, separate from the common temporal benchmark and its refit protocol.

Training writes `best.pt`, `training.json`, `metrics.json`, `selected_metrics.json`,
`predictions.jsonl`, resolved configuration, input hashes, source hashes and runtime
versions. Selection uses validation NDCG@5 with five beams; final reporting uses
50 beams. The standalone `evaluate` command loads the saved adapter and backbone
weights from the same checkpoint and checks its data, SID and architecture
identity. Keep the prepared data and fixed SID file with the checkpoint.

## Notes

One run is compared with the paper's five-run mean. This workflow reproduces
training from the published SID mapping. It does **not** reproduce that mapping's
encoder/quantizer fitting. The upstream release documents a Sentence-T5 +
MultiHeadVQVAE training route, but explicitly treats a newly fitted tokenizer as
a different representation. Our accepted native profile therefore uses its exact
released mapping rather than claiming bitwise regeneration of those SIDs. Its 12,101 items have 12,094
unique four-code tuples; complete collisions are retained, and ambiguous tuples
receive no item credit. Seen items remain eligible and invalid/duplicate result
slots are not refilled.

The author source has no
published immutable commit; individual file hashes are recorded in the source
manifest.

## Local checks

```bash
python -m unittest discover -s tests/integration -p test_epic.py -v
python -m unittest discover -s tests/unit -p test_epic_data.py -v
python -m unittest discover -s tests/unit -p test_epic_inputs.py -v
# Optional: a local copy of the content-pinned author source, not an installed package.
SIDREC_EPIC_SOURCE=/path/to/author/source \
  python -m unittest discover -s tests/regression -p test_epic_reference.py -v
```

The integration tests run tiny CPU prepare → pretrain → adapter → reload flows
for the author profile, including collision handling and incompatible-input rejection.
They establish local pipeline behavior, not reproduction of the full-data scores.

[Source](https://anonymous.4open.science/r/EPIC/) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).
