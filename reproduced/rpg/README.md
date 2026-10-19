# RPG

Beauty 2014. The Sentence-T5 recipe from the author README.

[Training config](../../configs/experiments/reproduction/rpg_beauty.yaml) · [Evaluation config](../../configs/experiments/reproduction/rpg_author_beauty.yaml).

| Test metric | This run | Published target | Relative difference |
| --- | ---: | ---: | ---: |
| Recall@10 | 0.072352 | not reported | — |
| NDCG@10 | 0.042503 | 0.0429 | −0.93% |

## Run

Follow the [installation instructions](../../README.md#2-installation) with Python
3.11 and the project dependencies. Reporting is local by default. For GPU
training, use a compatible CUDA PyTorch build at the project version and record
CUDA/device information alongside results.

Set `DATA_DIR`, `MODEL_DIR` and `RUN_DIR` to absolute directories outside the
checkout. Training defaults to CUDA; `--device cpu` is available for small checks.
Input download/verification uses only the Python standard library.

### 1. Obtain and verify the raw archives

```bash
python -m reproduced.rpg.inputs --raw-dir "$DATA_DIR/beauty/raw" --download
```

This downloads the original compressed reviews and metadata from public URLs,
checks their pinned byte sizes and SHA256, and publishes only verified files.
Existing files are checked, never overwritten. Omit `--download` to verify files
you obtained separately, without network access. The accepted Beauty runner also
checks these identities before preparation, training and evaluation.

The input tool uses only the archive URLs from the shared dataset recipe; it does
not apply its temporal split or preprocessing. RPG retains its native LOO protocol.

The archive reader uses literal parsing instead of executing input as Python code.
It retains the pinned author's `true`/`false` to `True`/`False` replacement, including
occurrences inside text, to preserve the reproduced preprocessing recipe.

### 2. Obtain the semantic encoder

```bash
hf download sentence-transformers/sentence-t5-base \
  --revision fc5d4628481afbbaaacd7af6bb07cf9d3865f781 \
  --local-dir "$MODEL_DIR/sentence-t5-base" \
  --include "*.json" "*.safetensors" "*.model" "*.txt"
```

The include filter avoids downloading duplicate weight formats. RPG generates
its own text vectors and OPQ codes; no author-hosted vector archive is required.

Keep the directory basename `sentence-t5-base`: native cache filenames currently
use it. Use the same path in all commands below. The runner records the local
encoder checksum; an arbitrary local snapshot is not certified as the pinned Hub
revision merely because its directory has this name.

### 3. Prepare native data and fit the tokenizer

```bash
python -m reproduced.rpg.run prepare \
  --config configs/experiments/reproduction/rpg_beauty.yaml \
  --raw-dir "$DATA_DIR/beauty/raw" --encoder-dir "$MODEL_DIR/sentence-t5-base" \
  --output-dir "$RUN_DIR/rpg-inputs" --no-clearml
```

Preparation preserves native item/text order and leave-one-out splits. It encodes
item text, fits whitened PCA to 128 dimensions, and builds
`OPQ32,IVF1,PQ32x8`. PCA uses all item embeddings; OPQ fitting uses the native
training-item mask. These different fitting scopes are intentional.

Keep the entire `rpg-inputs/cache` directory, including `manifest.json`. Training
and evaluation verify its contents and SID settings and prohibit fresh SID fitting.

### 4. Train and select the checkpoint

```bash
python -m reproduced.rpg.run train \
  --config configs/experiments/reproduction/rpg_beauty.yaml \
  --encoder-dir "$MODEL_DIR/sentence-t5-base" \
  --raw-dir "$DATA_DIR/beauty/raw" --prepared-cache "$RUN_DIR/rpg-inputs/cache" \
  --output-dir "$RUN_DIR/rpg" --no-clearml
```

The profile and native defaults specify seed 2024, 150 maximum epochs,
validation patience 20, batch size 256, learning rate 0.01, temperature 0.03,
cosine scheduling with 10,000 warmup steps, and embedding/attention dropout 0.5.
Selection uses validation NDCG@10. Keep `best.pt` together with
`best.identity.json`; evaluation verifies both checkpoint and input identities.

### 5. Evaluate the author README retrieval recipe

```bash
python -m reproduced.rpg.run evaluate \
  --config configs/experiments/reproduction/rpg_author_beauty.yaml \
  --encoder-dir "$MODEL_DIR/sentence-t5-base" \
  --raw-dir "$DATA_DIR/beauty/raw" --prepared-cache "$RUN_DIR/rpg-inputs/cache" \
  --checkpoint "$RUN_DIR/rpg/best.pt" \
  --output-dir "$RUN_DIR/rpg-evaluation" --no-clearml
```

Use fresh output directories. Reporting is local by default; `--no-clearml` is
retained for compatibility. Add `--clearml` instead only for optional tracking.

Validation selects weights using dense catalog retrieval. The training command's
subsequent graph-based test uses beam 10 and 100 edges; the separate final evaluation
uses the author README's beam 20 and 200 edges, with three rounds in both.
The result above refers to this final evaluation. Do not replace it with the
training command's test report or refit the tokenizer between stages.

## Notes

This result uses the author README retrieval settings rather than the paper search settings.
Training and final evaluation use the two linked configurations.

[Source](https://github.com/facebookresearch/RPG_KDD2025) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).


## Local checks

```bash
python -m unittest discover -s tests/unit -p test_rpg_inputs.py -v
python -m unittest discover -s tests/integration -p test_rpg_local_pipeline.py -v
python -m unittest discover -s tests/integration -p test_rpg_diffgrm.py -v
```

The local pipeline test uses synthetic raw records and fixed test embeddings/SIDs,
then runs real training, checkpoint selection and evaluation without network
access. It verifies the execution path, not full-scale tokenizer fitting or the
reported Beauty score. Author parity checks additionally require the pinned source
checkout described in [tests/README.md](../../tests/README.md).
