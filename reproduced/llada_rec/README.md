# LLaDA-Rec

Scientific 2023. The eight-head Scientific profile.

[Configuration](../../configs/experiments/reproduction/llada_rec_scientific_h8_w3p5.yaml).

| Test metric | This run | Paper | Relative difference |
| --- | ---: | ---: | ---: |
| Recall@10 | 0.04632735 | 0.0474 | −2.26% |
| NDCG@10 | 0.02456126 | 0.0256 | −4.06% |

## Run

Use the [installation instructions](../../README.md) with Python 3.11. Run from the
repository root. Set `DATA_DIR`, `MODEL_DIR` and `RUN_DIR` to directories outside
this checkout. ClearML is optional and disabled by default; all results are saved
locally.

Fetch the four official Scientific archives (or omit `--download` to verify an
existing download). This command checks compressed sizes and SHA256 values and
writes the `manifest.json` required by preparation. It does not alter the splits.

```bash
python -m reproduced.llada_rec.inputs --raw-dir "$DATA_DIR/scientific/raw" --download
hf download sentence-transformers/sentence-t5-base \
  --revision fc5d4628481afbbaaacd7af6bb07cf9d3865f781 \
  --local-dir "$MODEL_DIR/sentence-t5-base" \
  --include "*.json" "*.safetensors" "*.model" "*.txt"
export ENCODER_DIR="$MODEL_DIR/sentence-t5-base"
```

The commands set `ENCODER_DIR` explicitly. The encoder is
`sentence-transformers/sentence-t5-base` at revision
`fc5d4628481afbbaaacd7af6bb07cf9d3865f781`; preparation loads only local files.
The download command resolves this immutable revision. A manually supplied encoder
directory is an override: preparation records its actual content hash, but does
not certify that it matches the Hub revision. Keep `embeddings.json` with the
exported vectors and IDs. Preparation uses one CUDA process. The measured recommender recipe uses two GPUs
with batch size 1024 **per process** and no mixed precision.

```bash
python -m reproduced.llada_rec.prepare \
  --config configs/experiments/reproduction/llada_rec_scientific_h8_w3p5.yaml \
  --raw-dir "$DATA_DIR/scientific/raw" --cache-dir "$RUN_DIR/llada-cache" \
  --encoder "$ENCODER_DIR" --output-dir "$RUN_DIR/llada-inputs" --no-clearml
python -m reproduced.llada_rec.run build-sids \
  --config configs/experiments/reproduction/llada_rec_scientific_h8_w3p5.yaml \
  --cache-dir "$RUN_DIR/llada-cache" --embeddings "$RUN_DIR/llada-inputs/item_embeddings.npy" \
  --item-ids "$RUN_DIR/llada-inputs/item_ids.npy" --output-dir "$RUN_DIR/llada-sids" --no-clearml
accelerate launch --multi_gpu --num_processes 2 --mixed_precision no \
  -m reproduced.llada_rec.run train \
  --config configs/experiments/reproduction/llada_rec_scientific_h8_w3p5.yaml \
  --cache-dir "$RUN_DIR/llada-cache" --sids "$RUN_DIR/llada-sids/sem_ids/tokenizer.sem_ids" \
  --output-dir "$RUN_DIR/llada-rec" --no-clearml
python -m reproduced.llada_rec.run evaluate \
  --config configs/experiments/reproduction/llada_rec_scientific_h8_w3p5.yaml \
  --cache-dir "$RUN_DIR/llada-cache" --sids "$RUN_DIR/llada-sids/sem_ids/tokenizer.sem_ids" \
  --checkpoint "$RUN_DIR/llada-rec/checkpoints/model.pth" \
  --output-dir "$RUN_DIR/llada-evaluation" --no-clearml
```

Use fresh output directories. Training saves the validation-selected
`checkpoints/model.pth`, its identity sidecar `model.json`, and test metrics.
Keep both checkpoint files, the cache and `tokenizer.sem_ids` for evaluation.
Evaluation reuses the saved SIDs and weights without fitting either model.

## Preparation and tokenizer

The input manifest pins the official Amazon 2023 `5core/last_out_w_his` CSVs and
full category metadata. These four direct UCSD links match the
[pinned upstream README](https://github.com/TengShi-RUC/LLaDA-Rec/blob/83dbcd6061da9266adcd8f68b16d1de7cc2612f3/README.md).
This profile builds its embeddings and SIDs locally; no author Google Drive
embedding archive is required. The native loader reconstructs each user's longest
sequence, then builds leave-one-out training prefixes, validation and test
examples. This native experiment is separate from the common temporal benchmark
and its refit procedure.

Preparation joins title, features, categories and description in native item
mapping order, applies the author's text cleaning, and exports Sentence-T5
embeddings plus explicit item IDs. It checks 50,985 users, 25,848 items and
259,992 training examples. No additional embedding normalization is applied.

`build-sids` aligns embeddings by item ID and fits whitened PCA from 768 to 128
on the entire catalog, as in the author implementation. It then fits the
**four-head MultiHeadVQVAE** only on items appearing in training histories.
The tokenizer checkpoint is selected by collision rate; native Sinkhorn collision
handling is retained. These are four parallel VQ heads, distinct from the
eight attention heads in the recommender. The resulting
`sem_ids/tokenizer.sem_ids` is shared by training and evaluation.

## Local checks and limits

```bash
python -m unittest discover -s tests/unit -p 'test_llada*.py' -v
python -m unittest discover -s tests/integration -p test_llada_rec.py -v
```

The integration fixture exercises actual PCA, VQ fitting, recommender training,
checkpoint reload and evaluation on CPU using tiny synthetic embeddings. It does
not execute the full Sentence-T5 preparation or establish paper metrics. Full
Scientific preparation requires CUDA, and reproducing the measured training run
requires the two-GPU setup above. `--cpu` is available for the runner's small
checks, not as a claim of numerical equivalence to the measured GPU run.

## Notes

Uses the paper's eight heads and the released history-loss weight of 3.5.
The winning paper history weight is undisclosed.

[Source](https://github.com/TengShi-RUC/LLaDA-Rec) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).
