# Non-hierarchical SID decoding

Implementations and experiment pipelines for recommendation under a shared temporal
protocol (RQ1) and controlled decoding comparisons on DiffGRM checkpoints (RQ2).

## 1. Contents

| Task | Guide |
| --- | --- |
| Reproduce an individual model with its native protocol | [Native model pipelines](reproduced/README.md) |
| Train and evaluate under the shared temporal protocol | [Temporal benchmark](benchmark/README.md) |
| Inspect the parameters used for the reported checkpoints | [Final model parameters](docs/reproduction/final_parameters.md) |
| Analyze recommendations (RQ1) | [Item diagnostics](benchmark/README.md#rq1-item-diagnostics-and-figures) |
| Compare decoding strategies (RQ2) | [DiffGRM experiment commands](reproduced/diffgrm/README.md#inputs-and-commands) |
| View additional results | [Supplementary figures](docs/figures/README.md) |

Native reproduction and the shared benchmark have different preparation protocols.
Use the corresponding model or benchmark guide throughout an experiment.

## 2. Installation

### Docker

The image includes Python 3.11 and dependencies from `poetry.lock`. Its base is the
[official Python image](https://hub.docker.com/_/python), `3.11-slim-bookworm`
(Debian 12), pinned by digest. PyTorch and its CUDA runtime dependencies are installed
from public Python packages. The build stage installs dependencies; the runtime
stage runs as a non-root user and excludes Poetry's installation environment.
The runtime includes a C/C++ compiler for Triton's GPU kernels. Datasets,
pretrained weights and trained checkpoints are supplied separately.

Build locally for Linux amd64; `sidrec:review` is the local image name:

```bash
docker build --platform linux/amd64 -t sidrec:review .
```

GPU execution requires an NVIDIA GPU, a compatible host driver and NVIDIA Container
Toolkit. The shared benchmark uses one GPU per process; native LLaDA-Rec and SETRec
profiles use two and four GPUs respectively; native MaskGR also requires four GPUs.

Choose absolute host directories outside the repository:

```bash
export DATA_DIR=/path/to/datasets
export MODEL_DIR=/path/to/pretrained-encoders
export RUN_DIR=/path/to/experiment-outputs
mkdir -p "$DATA_DIR" "$MODEL_DIR" "$RUN_DIR/cache"
```

Open a shell in the container:

```bash
docker run --rm -it --gpus all --user "$(id -u):$(id -g)" \
  -v "$DATA_DIR:/data" -v "$MODEL_DIR:/models" -v "$RUN_DIR:/work" \
  -v "$RUN_DIR/cache:/cache" \
  -e DATA_DIR=/data -e MODEL_DIR=/models -e RUN_DIR=/work \
  sidrec:review
```

Run model and benchmark commands in this shell; Docker commands run on the host.
Mounted directories must be writable by your
user. For CPU checks, omit `--gpus all` and use `--device cpu` where supported.
To execute a single command, append it after `sidrec:review` instead of opening a shell.

The installation check is explicit and does not download inputs:

```bash
docker run --rm --network none sidrec:review python docker/smoke.py
docker run --rm --gpus all --network none sidrec:review \
  python docker/smoke.py --require-gpu
```

### Local environment

Alternatively, from the repository root with Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://pypi.org/simple poetry==1.8.3
poetry install --only main
python -m pip check
```

Use the same `DATA_DIR`, `MODEL_DIR` and `RUN_DIR` variables as above.

### Plotting dependencies

For a local installation, activate its environment and run
`python -m pip install -r requirements/analysis.txt`.

For Docker, build an optional analysis image **on the host**, then use
`sidrec:analysis` instead of `sidrec:review` in the container command above:

```bash
docker build --platform linux/amd64 -t sidrec:analysis - <<'DOCKER'
FROM sidrec:review
USER root
RUN python -m pip install --no-cache-dir -r requirements/analysis.txt && python -m pip check
USER researcher
DOCKER
```

This installs plotting packages at build time, before running as a non-root user.
No experiment-tracking account is required.
Local GPU installations also require a C/C++ compiler (for example,
`build-essential` on Debian/Ubuntu).

## 3. Data and model inputs

Dataset sources, filenames and preprocessing rules are documented in the
[data guide](docs/data/datasets.md) and [dataset recipes](configs/datasets).

| Dataset | Source |
| --- | --- |
| Beauty | Amazon 2014 reviews and metadata |
| Video Games | Amazon 2023 reviews and metadata |
| Yelp | Yelp Open Dataset; supply the files locally under the provider's access conditions |
| Yambda-50M | Public events and audio embeddings on Hugging Face |

The text-based shared benchmark uses frozen Sentence-T5-base features; Yambda uses
released audio vectors. eSASRec does not require semantic features. Download the
pinned text encoder when needed:

```bash
hf download sentence-transformers/sentence-t5-base \
  --revision fc5d4628481afbbaaacd7af6bb07cf9d3865f781 \
  --local-dir "$MODEL_DIR/sentence-t5-base" \
  --include "*.json" "*.safetensors" "*.model" "*.txt"
```

Native pipelines retain their own representations and input sources:

| Model | Native preparation guide |
| --- | --- |
| [RPG](reproduced/rpg/README.md) | Sentence-T5-base, PCA and OPQ/PQ |
| [DiffGRM](reproduced/diffgrm/README.md) | Sentence-T5-base and native SID fitting |
| [TIGER](reproduced/tiger/README.md) | Preference Discerning implementation: Sentence-T5-XXL and RQ-VAE |
| [eSASRec](reproduced/esasrec/README.md) | Released sequences and learned item embeddings |
| [LLaDA-Rec](reproduced/llada_rec/README.md) | Scientific release and MultiHeadVQVAE |
| [SETRec](reproduced/setrec/README.md) | Released splits, CF/semantic vectors and T5-small |
| [EPIC](reproduced/epic/README.md) | Released semantic IDs, backbone and adapter training |
| [MaskGR](reproduced/maskgr/README.md) | P5 inputs and GRID tokenization |

Each guide covers input acquisition, training and evaluation. Shared encoder
revisions are pinned in [configs/semantics](configs/semantics); native profiles
record their own encoder settings. MaskGR GRID reconstruction requires an explicit
local encoder and a separate TensorFlow preparation environment; its original
encoder identity remains unresolved. Download only the inputs for your pipeline.

## 4. Shared temporal training and evaluation

Example: prepare Beauty and train eSASRec with a fresh refit:

```bash
python -m sidrec.data prepare --dataset amazon-2014-beauty \
  --raw-dir "$DATA_DIR/beauty/raw" --download \
  --output "$RUN_DIR/beauty-prepared"
python -m sidrec.data validate "$RUN_DIR/beauty-prepared"

python -m benchmark.run train --model esasrec --refit \
  --data "$RUN_DIR/beauty-prepared" --device cuda \
  --output "$RUN_DIR/beauty-esasrec"
```

For models requiring text features, prepare them once and pass `--features`:

```bash
python -m benchmark.run prepare-features \
  --data "$RUN_DIR/beauty-prepared" --encoder "$MODEL_DIR/sentence-t5-base" \
  --device cuda --output "$RUN_DIR/beauty-features"
python -m benchmark.run train --model rpg --refit \
  --data "$RUN_DIR/beauty-prepared" --features "$RUN_DIR/beauty-features" \
  --device cuda --output "$RUN_DIR/beauty-rpg"
```

These commands use the supplied model profiles. Use `--profile` for an explicit
configuration; [reported parameter summaries](docs/reproduction/final_parameters.md)
identify the selected checkpoints but are not executable profiles.
SETRec also requires `--base-model`; Yambda does not use `--features`.

Validation selects the training duration. Refit trains fresh weights on
train+validation, then evaluates test users. Results include `refit/final.pt` and
`refit/metrics.json`. Use a new output directory for each run, and retain the saved
configuration and matching prepared inputs with the checkpoint. See the
[benchmark guide](benchmark/README.md) for profile options, resume and evaluation.

## 5. RQ1: recommendation diagnostics

Export rankings from a final checkpoint, then analyze them against the original
prepared histories and targets:

```bash
python -m benchmark.run score-checkpoint --rq1 --split test \
  --data "$RUN_DIR/beauty-prepared" \
  --checkpoint "$RUN_DIR/beauty-esasrec/refit/final.pt" \
  --reference-metrics "$RUN_DIR/beauty-esasrec/refit/metrics.json" \
  --device cuda --output "$RUN_DIR/beauty-esasrec-rq1"
python -m benchmark.recommendation_diagnostics \
  --data "$RUN_DIR/beauty-prepared" \
  --reports "$RUN_DIR/beauty-esasrec-rq1/metrics.json" \
  --output "$RUN_DIR/beauty-diagnostics"
```

Pass reports for multiple models on the same dataset to compare distinct relevant
hits. Diagnostics also measure popularity-group retrieval and repeat/new NDCG
contributions. Checkpoint identities and reference metrics are checked before analysis.

After producing a combined Yambda report, render the repeat/new figure:

```bash
python -m benchmark.plot_rq1 \
  --report "$RUN_DIR/yambda-diagnostics/metrics.json" \
  --output-dir "$RUN_DIR/rq1-figures"
```

This writes PNG, PDF and a plot manifest. Install the analysis dependencies first.
Additional saved figures and numerical values are in the [gallery](docs/figures/README.md).

## 6. RQ2: fixed-checkpoint decoding

The temporal experiment requires a **train-only DiffGRM `best.pt`** and matching
prepared data. Train it with `benchmark.run train --model diffgrm` without `--refit`.
Validation is used for dependency estimation and penalty selection; a final refit
checkpoint is not suitable for this experiment.

Copy [rq2.yaml](configs/experiments/rq2.yaml) outside the repository and bind the
chosen setup to your checkpoint with the [binding command](reproduced/diffgrm/README.md#inputs-and-commands).
For example, after binding `beauty_gts`:

```bash
python -m reproduced.diffgrm.rq2_temporal --setup beauty_gts \
  --data "$RUN_DIR/beauty-prepared" \
  --checkpoint "$RUN_DIR/beauty-diffgrm/best.pt" \
  --rq2-config "$RUN_DIR/rq2-local.yaml" \
  --output-dir "$RUN_DIR/beauty-rq2"
python -m reproduced.diffgrm.rq2_reporting "$RUN_DIR/beauty-rq2" \
  --output "$RUN_DIR/rq2-figures" --html
```

The report command requires analysis dependencies. It produces local figures and
optional HTML; the paper's static PDF layouts are not exported. Native Beauty LOO
uses a separate entry point described in the [RQ2 guide](docs/reproduction/diffgrm_rq2.md).

## 7. Repository structure and tests

```text
reproduced/       Native model implementations and per-model guides
benchmark/        Shared training, evaluation, adapters and RQ1 diagnostics
src/sidrec/       Data preparation, metrics and shared utilities
configs/         Dataset recipes, encoder identities and experiment profiles
docs/            Protocols, reported parameters and supplementary figures
tests/           Unit, integration and upstream comparison tests
docker/          Offline installation check
```

Run tests from a source checkout with the local environment; the runtime Docker
image does not contain `tests/` or Poetry.

```bash
poetry install --only main,lint
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v
python -m unittest discover -s tests/regression -v
ruff check .
ruff format --check .
```

Tests use small local fixtures; upstream comparisons require optional source
checkouts. [Test instructions](tests/README.md) describe the environment and skips.

## 8. Reproduction scope and licenses

Trained checkpoints are not bundled. Model guides describe required public inputs
and differences from the original releases. Small pipeline tests check execution
and numerical behavior; they do not reproduce full-training accuracy.

Upstream sources are recorded in [reproduced/sources.json](reproduced/sources.json).
[LICENSES.md](LICENSES.md) preserves their licenses and notices, including applicable
non-commercial restrictions. Dataset and pretrained-weight terms apply separately.
