# Tests

Use Python 3.11 and the project dependencies from `pyproject.toml` / `poetry.lock`.
Run from a source checkout with the local package installed, or `PYTHONPATH=src`.
The runtime Docker image omits tests and Poetry; use a checkout and the local
installation instructions for the commands on this page.

| Suite | Purpose |
| --- | --- |
| `unit/` | Metric formulas, ranking slots, data boundaries, artifact identity, seeds and starting-recipe planning |
| `integration/` | Small CPU training, decoding, checkpoint reload and local CLI flows; MaskGR also has a four-process Gloo check |
| `fixtures/configs/` | Test-only configurations, excluded from the installed runtime |
| `regression/` | Pinned author-code comparisons and source/license/import integrity |

```bash
PYTHONPATH=src python -m unittest discover -s tests/unit -v
PYTHONPATH=src python -m unittest discover -s tests/integration -v
PYTHONPATH=src python -m unittest discover -s tests/regression -v
```

Run one model by filename, for example:

```bash
PYTHONPATH=src python -m unittest discover -s tests/integration -p test_epic.py -v
```

Tests use synthetic data, temporary directories and local tiny encoder artifacts.
They do not download datasets or pretrained weights, submit training jobs or
publish experiment results. CPU distributed checks require local loopback sockets.
A CLI subprocess timeout is a failed check, not a successful skip.

## Public preprocessing without model dependencies

The four dataset round trips require only the pinned Polars, PyArrow, NumPy and
PyYAML packages. They generate synthetic raw files, preserve each dataset's
configured policy, verify metadata/ID alignment and reject corrupted exports:

```bash
PYTHONPATH=src POLARS_MAX_THREADS=2 python -m unittest discover \
  -s tests/integration -p test_public_preprocessing.py -v
```

This suite and the boundary/download/encoder-identity unit tests run without
installing PyTorch or downloading public datasets.

## End-to-end release verification

Use three separate checks; a successful import alone is not a pipeline check.

1. **Public image:** build the root Dockerfile on Linux amd64, then run
   `docker run --rm --gpus all sidrec:review python docker/smoke.py --require-gpu`.
   This checks dependency installation, runtime imports and a CUDA operation.
2. **Small pipelines:** run all three suites above from the repository root.
   Integration tests execute short native and temporal training, checkpoint reload
   and evaluation for all eight models. Raw-data fixtures cover all four datasets.
   Some representation stages use tiny local encoders or supplied synthetic SIDs;
   this does not verify public pretrained downloads.
3. **Real public inputs:** follow each model README from an empty external data
   directory, using its pinned public inputs and encoder. Run preparation and SID
   fitting, then a short training/evaluation run using a separate smoke config.
   Preserve native losses and input conventions. Check that weights change,
   losses/metrics are finite, and evaluation reloads the saved checkpoint.
   Exercise the documented multi-GPU launch for profiles that require it.

For RQ1, generate rankings from those checkpoints, run diagnostics and render the
figure. For RQ2, use a matching train-only DiffGRM checkpoint, estimate dependencies
on validation, and run decoding plus report generation. Install
`requirements/analysis.txt` for figures. Keep command logs, input/checkpoint hashes
and metrics outside the checkout. Record failed and skipped stages explicitly.

Short runs establish executability. Reproducing reported accuracy additionally
requires the full dataset, training duration and evaluation configuration.

## GPU training check

To run the eight shared adapters' training/reload check on a CUDA device:

```bash
PYTHONPATH=src:tests/integration SIDREC_TEST_DEVICE=cuda python -m unittest \
  test_temporal_training.TemporalTrainingTests.test_all_eight_native_models_train_select_reload_and_score -v
```

This requires the runtime dependencies and a C/C++ compiler for Triton. It checks
two training updates per model, checkpoint reload, scoring and fixed-budget training;
it does not run full-size native multi-GPU recipes.

## Optional author comparisons

These checks require clean external source snapshots at their pinned revisions.
They never fetch reference code; absent sources are reported as skipped.

| Method | Source/runtime environment variables |
| --- | --- |
| RPG | `SIDREC_RPG_SOURCE` |
| DiffGRM | `SIDREC_DIFFGRM_SOURCE` |
| LLaDA-Rec | `SIDREC_LLADA_SOURCE` |
| EPIC | `SIDREC_EPIC_SOURCE` |
| SETRec | `SETREC_REFERENCE`, `SETREC_AUTHOR_PYTHON`, optional `SETREC_AUTHOR_PYTHONPATH` |
| eSASRec | Native RecTools/Lightning dependencies and the source location specified in `test_esasrec_reference.py` |
| MaskGR | `MASKGR_UPSTREAM` |
| GRID quantizer | `GRID_UPSTREAM` |
| Shared SETRec data preparation | `SID_REPRO_REFERENCE` |

Source pins are in [sources.json](../reproduced/sources.json). Assertions check source identities before
comparing computations. A skipped comparison does not establish source parity.

Small fixtures check implementation behavior and regression safety. They do not
establish paper-metric reproduction, CUDA mixed-precision equivalence or full-size
training quality. Published reproduction results are recorded in model READMEs.

## What the checks establish

| Area | Main checks |
| --- | --- |
| Data preparation | Exact split membership, timestamp ties, repeated events, filtering and metadata alignment on four raw-file fixtures |
| Evaluation | Hand-calculated ranks and denominators, duplicate/invalid slots, warm/cold users and targets |
| Training and refit | Real small-model updates, checkpoint reload, validation-only selection, train+validation refit and interrupted-run equivalence |
| RQ1 | Real Parquet/history joins, hand-calculated NDCG contributions, manifest/split/prediction integrity and cohort mismatch rejection |
| RQ2 | Exhaustive tiny partition/token references, all schedule/strategy combinations, dependency penalties, random reproducibility and validation-only KL direction/weighting |
| Packaging | Wheel installation outside the checkout, runtime imports and packaged resources |

External-source comparisons are optional and report skips; the installed-wheel check runs
separately with the newly built package. Synthetic encoders/logits isolate input
handling and decoder logic; they do not validate pretrained representations or
full-dataset quality. CUDA/NCCL, GPU timing and plot rendering require separate
checks in the corresponding environment.

## Installed-package check

With the runtime dependencies already installed, build a wheel and test it without
downloads:

```bash
poetry build -f wheel
SIDREC_TEST_WHEEL="$PWD/dist/nonhierarchical_sid_decoding-0.1.0-py3-none-any.whl" \
  poetry run python -m unittest discover -s tests/integration -p test_installed_package.py -v
```

The test installs the wheel into a temporary directory with `--no-deps --no-index`,
then imports every model runner and loads bundled profiles outside the checkout.
It also compares the benchmark source fingerprint between installed and editable
layouts. Without `SIDREC_TEST_WHEEL`, this test is explicitly skipped.
