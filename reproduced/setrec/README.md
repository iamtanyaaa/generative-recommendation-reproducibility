# SETRec

Native Toys reproduction using the author-supplied splits and features, with the
official four-GPU release profile. This is separate from the common temporal
benchmark used for Beauty, Video Games, Yelp and Yambda.

[Configuration](../../configs/experiments/reproduction/setrec_author_toys_4gpu.yaml).

| Test metric | This run | Paper | Relative difference |
| --- | ---: | ---: | ---: |
| Recall@5 | 0.01021091 | 0.0110 | −7.17% |
| NDCG@5 | 0.00769237 | 0.0089 | −13.57% |
| Recall@10 | 0.01853077 | 0.0189 | −1.95% |
| NDCG@10 | 0.01080412 | 0.0118 | −8.44% |

## Inputs

Use the [installation instructions](../../README.md), including `sentencepiece`.
ClearML is optional; commands report locally unless `--clearml` is supplied.
Keep data, downloaded models and outputs outside this checkout.

The [pinned author release](https://github.com/Linxyhaha/SETRec/tree/2ed9a75ad1ad3784c61bba3c68cbedbe3cfce2d7)
distributes its inputs under `data/toys`. Fetch the five required files directly:

```bash
python -m reproduced.setrec.inputs --output-dir "$DATA_DIR/toys/author"
```

This uses public GitHub and requires Git to be installed. A filtered fetch obtains the pinned commit, then exports only the
three split dictionaries, `SASRec_item_embed.pkl` and `toys.emb-t5-tdcb.npy`.
Git blob identities and SHA256 checksums are recorded in `release.json`; failed
exports remove their partial output. To reuse an author checkout, add
`--source-checkout "$DATA_DIR/setrec-author"`; uncommitted changes are ignored.
These are **Toys inputs**, not the Beauty files listed in
`configs/datasets/beauty_author_releases.json`. Only load the trusted release:
the dictionaries and CF cache use Python pickle serialization. Do not reorder
rows or add a different item mapping: this profile uses the released zero-based
catalog indices.

`prepare` retains the supplied splits and shifts zero-based item IDs by one for
padding. `import-features` attaches the same catalog order and source checksums.
The measured profile checks the hashes of these three converted inputs before
training. A mismatch needs investigation; removing the checks changes what is
being reproduced.

SETRec uses a supplied collaborative vector and jointly learned semantic
autoencoders, not discrete semantic IDs. The native route imports the released
semantic vectors; it does not fit a new encoder or CF model. The exact training
split used for the supplied CF cache is unknown, so regeneration from raw data
is not established. `build-embeddings` can encode complete item texts with a local
SentenceTransformer for other profiles, but does not recreate the released CF
cache or establish equivalence to the Toys semantic cache. The pinned
[upstream extraction script](https://github.com/Linxyhaha/SETRec/blob/2ed9a75ad1ad3784c61bba3c68cbedbe3cfce2d7/data/extract_item_semantic_rep_t5.py)
uses `sentence-transformers/sentence-t5-base` and the insertion order of
`recid2combine.values()`, but pins neither encoder revision nor dependencies.
The released vectors are therefore the reproducible input for the measured
profile; re-encoding text is a separate, unverified replacement.

## Run

Use four CUDA GPUs for the measured profile. `--base-model` points to a complete
local T5-small snapshot, including its tokenizer. Obtain
`google-t5/t5-small` at revision `df1b051c49625cf57a3d0d8d3863ed4d13564fe4`:

```bash
hf download google-t5/t5-small --revision df1b051c49625cf57a3d0d8d3863ed4d13564fe4 \
  --local-dir "$MODEL_DIR/t5-small" \
  --include "*.json" "*.safetensors" "*.model" "*.txt"
```

If `--base-model` is omitted, the runner downloads this same pinned revision.

```bash
python -m reproduced.setrec.run prepare \
  --config configs/experiments/reproduction/setrec_author_toys_4gpu.yaml \
  --source "$DATA_DIR/toys/author" --output-dir "$RUN_DIR/setrec-data" --no-clearml
python -m reproduced.setrec.run import-features \
  --config configs/experiments/reproduction/setrec_author_toys_4gpu.yaml \
  --data "$RUN_DIR/setrec-data/dataset.json" --cf "$DATA_DIR/toys/author/SASRec_item_embed.pkl" \
  --semantics "$DATA_DIR/toys/author/toys.emb-t5-tdcb.npy" --output-dir "$RUN_DIR/setrec-features" --no-clearml
torchrun --standalone --nproc_per_node=4 -m reproduced.setrec.run train \
  --config configs/experiments/reproduction/setrec_author_toys_4gpu.yaml \
  --data "$RUN_DIR/setrec-data/dataset.json" --cf "$RUN_DIR/setrec-features/cf_embeddings.npz" \
  --semantics "$RUN_DIR/setrec-features/semantic_embeddings.npz" \
  --base-model "$MODEL_DIR/t5-small" --output-dir "$RUN_DIR/setrec" --no-clearml
python -m reproduced.setrec.run evaluate \
  --data "$RUN_DIR/setrec-data/dataset.json" --cf "$RUN_DIR/setrec-features/cf_embeddings.npz" \
  --semantics "$RUN_DIR/setrec-features/semantic_embeddings.npz" \
  --base-model "$MODEL_DIR/t5-small" --checkpoint "$RUN_DIR/setrec/best.pt" \
  --output-dir "$RUN_DIR/setrec-evaluation" --no-clearml
```

Use fresh output directories. Training saves `best.pt`, `training.json`,
`beta_selection.json`, `selected_metrics.json` and local provenance reports.
Standalone evaluation reuses the checkpoint's selected beta and verifies the
same data, features and backbone. It does not fit new features or select beta again.

## Notes

The released test-set beta sweep is retained; it must not be used in our temporal benchmark.
The native test-set sweep is part of the released recipe, not a validation-only
model selection procedure. The benchmark uses its own explicit selection policy.

## Local verification

```bash
python -m unittest discover -s tests/integration -p test_setrec_local_pipeline.py -v
python -m unittest discover -s tests/unit -p 'test_setrec_*.py' -v
```

The public fetch/export path is covered with local Git fixtures. Public Toys
download, split preparation and feature conversion also completed in the startup
check. The training input-hash guards remain enabled; successful conversion alone
does not establish successful four-GPU training or reproduction of the metrics.

The offline pipeline fixture imports synthetic dictionaries/features, trains a
small real T5 on CPU, reloads the checkpoint and rejects modified inputs. It does
not verify the four-GPU trajectory or reproduce the table above. Optional
source parity checks are in `tests/regression/test_setrec_reference.py`.

[Source](https://github.com/Linxyhaha/SETRec) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).
