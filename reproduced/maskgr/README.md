# MaskGR

Beauty 2014. Author-release four-GPU profile. Final results for this profile are
not included here.

[Configuration](../../configs/experiments/reproduction/maskgr_author_beauty_4gpu.yaml).

## 1. Preparation environment (outside Docker)

Prepare the author data once in a separate Python 3.11 environment on a Linux
machine. The training image stays unchanged: TensorFlow is used only to read
TFRecords, and `gdown` is an optional downloader. From the repository root:

```bash
python3.11 -m venv /path/to/maskgr-prep-venv
source /path/to/maskgr-prep-venv/bin/activate
python -m pip install . tensorflow-cpu gdown
python -m pip check
python -c "import tensorflow, torch; print(tensorflow.__version__, torch.__version__)"

export DATA_DIR=/path/to/datasets
export MODEL_DIR=/path/to/pretrained-encoders
export RUN_DIR=/path/to/experiment-outputs
export GRID_DIR="$RUN_DIR/maskgr-grid"
export ENCODER_DIR="$MODEL_DIR/flan-t5-xxl"
mkdir -p "$DATA_DIR" "$MODEL_DIR" "$RUN_DIR"
```

Replace the paths with absolute directories outside the checkout. Install the
project and TensorFlow together so pip checks their dependency constraints; do not
force installation with `--no-deps` if resolution fails. This optional preparation
environment has not been validated end to end. The CUDA commands below also need
a compatible NVIDIA driver and sufficient memory for the XXL encoder.

Download a complete `google/flan-t5-xxl` Hugging Face snapshot into `ENCODER_DIR`,
selecting and recording its revision. This is the encoder used by our GRID
reconstruction; it does not establish the identity of the authors' encoder.

## 2. Download data and build semantic IDs

Run commands from the repository root with the package and runtime dependencies
installed. Keep all data, encoder weights and outputs outside the checkout.
Reporting is local by default, including GRID preparation. `--clearml` explicitly
enables optional remote reporting; no ClearML installation is needed otherwise.

The source uses prepared P5 Amazon splits from the
[author archive](https://drive.google.com/file/d/1B5_q_MT3GYxmHLrMK0-lAqgpbAuikKEz/view),
linked by the [pinned MaskGR README](https://github.com/snap-research/MaskGR/blob/b2d44f211dfc1931f957596a7721e2ffd9e3529b/README.md).
The same Drive file is linked by the
[pinned GRID instructions](https://github.com/snap-research/GRID/blob/2fe3475b2d369580234093f35d52b1a2f54d0472/README.md).
Download through that public link, or use the optional
[gdown CLI](https://github.com/wkentaro/gdown) in the preparation environment:

```bash
mkdir -p "$DATA_DIR/maskgr-author"
gdown 1B5_q_MT3GYxmHLrMK0-lAqgpbAuikKEz \
  --no-cookies --output "$DATA_DIR/maskgr-author/"
```

The trailing slash keeps the archive's supplied filename. This step is explicit:
training never downloads the archive or reads browser credentials. Drive quota or
access errors must be resolved before proceeding; a confirmation HTML page is not
a dataset. The archive has no pinned whole-file checksum in this repository, so
this link establishes its source, not byte-for-byte equality to an earlier download.
The conversion stage records hashes of the actual split files it consumes.

Extract the archive outside the repository. Point `AUTHOR_ITEMS_DIR`,
`AUTHOR_TRAIN_DIR`, `AUTHOR_VAL_DIR` and `AUTHOR_TEST_DIR` to the selected Beauty
`items`, `train`, validation and `test` directories. The release may call the
validation directory `evaluation`; use that held-out split, never the test directory.
Preserve its native integer item
indices, joined item texts, split membership and training shard boundaries.
This workflow imports those inputs; it does not reconstruct P5 preprocessing
from raw Amazon reviews.

MaskGR uses GRID residual k-means codes, not the RPG or TIGER tokenizer.
The available archive does not supply the matching SID tensor. The explicit
[GRID reconstruction profile](../../configs/experiments/reproduction/maskgr_grid_sids.yaml)
uses FLAN-T5-XXL, four residual codebooks and a collision digit. Supply a local
encoder snapshot and record its revision; the original encoder revision and
XL-versus-XXL identity remain unresolved. Generated SIDs are a reconstruction,
not a verified copy of the author's SIDs.

```bash
python -m reproduced.maskgr.build_sids all \
  --config configs/experiments/reproduction/maskgr_grid_sids.yaml \
  --item-files "$AUTHOR_ITEMS_DIR"/*.tfrecord.gz \
  --encoder-dir "$ENCODER_DIR" --output-dir "$GRID_DIR" --device cuda

python -m reproduced.maskgr.prepare \
  --config configs/experiments/reproduction/maskgr_author_beauty_4gpu.yaml \
  --sids "$GRID_DIR/sids/sids.pt" \
  --train-files "$AUTHOR_TRAIN_DIR"/*.tfrecord.gz \
  --validation-files "$AUTHOR_VAL_DIR"/*.tfrecord.gz \
  --test-files "$AUTHOR_TEST_DIR"/*.tfrecord.gz \
  --output-dir "$DATA_DIR/maskgr"
```

Run both preparation commands in the environment from step 1. The public archive
contains TFRecords, not the JSONL/NPZ inputs expected by our training command.
GRID also accepts JSONL item records with native `id` and `text` fields.
The `all` command releases the encoder before quantization by running stages in
separate processes. Outputs include embeddings, codebooks, SIDs and input/output
hashes. Conversion writes JSONL splits, `sids.npz`, `train_shards.json` and a
manifest. Use only a completed conversion with matching SIDs and split files.

## 3. Train and evaluate in Docker

After conversion, keep the complete `$DATA_DIR/maskgr` directory. Open the
container using the mounts in the [root Docker guide](../../README.md#docker):
the host data directory becomes `/data` and the output directory becomes `/work`.
Inside that shell, `DATA_DIR=/data` and `RUN_DIR=/work`; run the commands below.
Training reads the converted files and does not need TensorFlow, the original
TFRecords or the text encoder. Four GPUs are required for this profile.

```bash
torchrun --standalone --nproc_per_node=4 -m reproduced.maskgr.run train \
  --config configs/experiments/reproduction/maskgr_author_beauty_4gpu.yaml \
  --sids "$DATA_DIR/maskgr/sids.npz" --train-data "$DATA_DIR/maskgr/train.jsonl" \
  --train-shards "$DATA_DIR/maskgr/train_shards.json" \
  --validation-data "$DATA_DIR/maskgr/validation.jsonl" --test-data "$DATA_DIR/maskgr/test.jsonl" \
  --output-dir "$RUN_DIR/maskgr" --device cuda
python -m reproduced.maskgr.run evaluate \
  --config configs/experiments/reproduction/maskgr_author_beauty_4gpu.yaml \
  --sids "$DATA_DIR/maskgr/sids.npz" --test-data "$DATA_DIR/maskgr/test.jsonl" \
  --checkpoint "$RUN_DIR/maskgr/model.pt" --output-dir "$RUN_DIR/maskgr-evaluation" \
  --device cuda
```

Training selects `model.pt` by the configured validation metric, reloads it, and
writes `metrics.json` and `selected_metrics.json`. Evaluation needs the checkpoint,
matching SID catalog and test split; it does not need the text encoder. Each output
directory must be new or empty. `--checkpoint` is for evaluation, not training resume.
The four-GPU recipe must run with four ranks; a reduced CPU test is not that recipe.

## Local checks

```bash
python -m unittest discover -s tests/integration -p test_maskgr.py -v
python -m unittest discover -s tests/integration -p test_maskgr_grid.py -v
```

These cover small model training/reload, native metrics, GRID preparation and
artifact mismatch rejection. Optional numerical source comparisons require the
pinned checkouts through `MASKGR_UPSTREAM` and `GRID_UPSTREAM`. Small tests do not
establish full GPU or paper-metric reproduction.

## Notes

The profile retains released loss, reveal and duplicate-normalized metric semantics.
The source XL/XXL ambiguity, regenerated SID identity and exact shuffle trajectory
remain unresolved; this is not a claim of complete paper-metric recovery.

The earlier measured paper-style profile is separate from the author-release
profile used above: it used `example_mean` loss, LR .005, greedy probability-margin
reveal and Recall@10 selection. The author-release profile uses `weight_mean`,
LR .003, sampled top-probability reveal and Recall@5 selection. Do not attribute
the earlier result to this profile.

[Author code](https://github.com/snap-research/MaskGR) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).
