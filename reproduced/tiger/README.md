# TIGER

Beauty 2014. The Paischer/Meta Preference Discerning TIGER reproduction,
separate from the shared temporal benchmark in `benchmark/`.

[Configuration](../../configs/experiments/reproduction/tiger_preference_discerning.yaml).

| Test metric | This run | Paischer reproduction | Relative difference |
| --- | ---: | ---: | ---: |
| Recall@5 | 0.04397155 | 0.0431 | +2.02% |
| Recall@10 | 0.07187351 | 0.0681 | +5.54% |
| NDCG@5 | 0.02828888 | 0.0275 | +2.87% |
| NDCG@10 | 0.03721151 | 0.0356 | +4.53% |

## Run

Use the [installation/data instructions](../../README.md), raw Beauty reviews/metadata
and the pinned Sentence-T5-XXL encoder. Set `DATA_DIR`, `MODEL_DIR` and `RUN_DIR`
to absolute directories outside the checkout. The commands below use one CUDA
process. ClearML is optional and disabled by default; `--no-clearml` remains accepted.

Obtain and verify the original compressed Beauty archives with:

```bash
python -m reproduced.rpg.inputs --raw-dir "$DATA_DIR/beauty/raw" --download
hf download sentence-transformers/sentence-t5-xxl \
  --revision 97f38f2f69860f732f602829da6df76ee5c4c0f9 \
  --local-dir "$MODEL_DIR/sentence-t5-xxl" \
  --include "*.json" "*.safetensors" "*.model" "*.txt"
```

The first command shares only raw archive delivery with RPG; TIGER performs its
own preprocessing below. Omit `--download` to verify local raw files. The encoder
filter avoids duplicate weight formats (the XXL safetensors backbone alone is
approximately 9.73 GB). TIGER generates its own vectors and RQ-VAE/SIDs; there is
no required author Google Drive embedding archive. Use the pinned
[public encoder snapshot](https://huggingface.co/sentence-transformers/sentence-t5-xxl/tree/97f38f2f69860f732f602829da6df76ee5c4c0f9).

`all` prepares the native split and texts, embeds the catalog, trains the RQ-VAE,
freezes the SIDs, trains the recommender and evaluates its validation-selected weights:

```bash
python -m reproduced.tiger.run all \
  --config configs/experiments/reproduction/tiger_preference_discerning.yaml \
  --dataset beauty --reviews "$DATA_DIR/beauty/raw/reviews_Beauty_5.json.gz" \
  --metadata "$DATA_DIR/beauty/raw/meta_Beauty.json.gz" \
  --encoder "$MODEL_DIR/sentence-t5-xxl" --output-dir "$RUN_DIR/tiger" --no-clearml
python -m reproduced.tiger.run evaluate \
  --config configs/experiments/reproduction/tiger_preference_discerning.yaml \
  --dataset beauty --data-dir "$RUN_DIR/tiger/processed" --sids "$RUN_DIR/tiger/sids.npz" \
  --checkpoint "$RUN_DIR/tiger/best.pt" --output-dir "$RUN_DIR/tiger-evaluation" --no-clearml
```

Use fresh output directories. Training saves `best.pt`, `metrics.json` and
`selected_metrics.json`. Keep the full `processed/` directory and the tokenizer
bundle together: `sids.npz`, its `sids.json` sidecar, and `rqvae.pt` in the same
directory. Evaluation verifies their identities; `sids.npz` alone is insufficient.

If `--encoder` is omitted, the embedding stage downloads the configured pinned
Sentence-T5-XXL revision. Supplying a local directory avoids that download; its
file hashes are recorded in `embeddings.json`. Evaluation requires neither the
text encoder nor the original review archives.

## Reusing intermediate artifacts

The launcher also exposes the stages below. Use the same config and dataset
arguments as above, plus a new `--output-dir` for each invocation.

| Stage | Required inputs | Outputs |
| --- | --- | --- |
| `prepare` | `--reviews`, `--metadata` | `processed/` with catalog, splits and manifest |
| `embed` | `--data-dir`; optional local `--encoder` | `embeddings.npz`, `embeddings.json` |
| `build-sids` | `--embeddings` | `sids.npz`, `sids.json`, `rqvae.pt` |
| `train` | `--data-dir`, `--sids` and its adjacent bundle | `best.pt`, local metrics |
| `evaluate` | `--data-dir`, `--sids` and its adjacent bundle, `--checkpoint` | local test metrics |

Each invocation initializes its random generators. Splitting `all` into separate
processes therefore does not preserve the random-generator progression of the
combined run. Use saved artifacts for checkpoint evaluation, and retain the exact
launch mode when reproducing training. `--device cpu` supports small checks; it
does not reproduce CUDA mixed-precision execution or make the full recipe cheap.

## Notes

The reference is the Paischer reproduction, not original T5X TIGER.
Author preprocessing, text construction and batch-mean metrics are retained.
The measured profile uses three 256-entry codebooks and a one-based collision
suffix. The builder rejects suffixes that would overlap EOS rather than silently
changing tokenizer capacity. The expanded Yambda benchmark setup is a separate
recipe, not this native Beauty reproduction.

Run the native CPU integration checks from the repository root:

```bash
PYTHONPATH=src python -m unittest discover -s tests/integration -p test_tiger_preference.py -v
```

These cover preprocessing, collision handling, beam search, RQ fitting and a tiny
decoder train/reload cycle. Optional author-code comparisons require
`TIGER_PREFERENCE_SOURCE` pointing to the pinned source; a skipped comparison
does not establish numerical source parity.

[Source](https://github.com/facebookresearch/preference_discerning) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).
