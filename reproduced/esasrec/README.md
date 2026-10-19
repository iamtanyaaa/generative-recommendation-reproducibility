# eSASRec

Beauty 2014. The d64 author recipe, also independently reproduced by Spotify.

[Configuration](../../configs/experiments/reproduction/esasrec_author_beauty_d64.yaml).

| Test metric | This run | Paper | Relative difference |
| --- | ---: | ---: | ---: |
| Recall@10 | 0.0909865089 | 0.0928 | −1.95% |
| NDCG@10 | 0.0510836943 | 0.0523 | −2.33% |

## Run

Use Python 3.11 and the [installation instructions](../../README.md), then run from
the repository root. Set `DATA_DIR` and `RUN_DIR` to absolute directories outside
the checkout. Local reporting is the default; no ClearML account is needed.

Download the [S3Rec Beauty sequences](https://raw.githubusercontent.com/RUCAIBox/CIKM2020-S3Rec/master/data/Beauty.txt)
used by the author/Spotify protocol:

```bash
mkdir -p "$DATA_DIR/beauty"
curl --fail --location \
  https://raw.githubusercontent.com/RUCAIBox/CIKM2020-S3Rec/master/data/Beauty.txt \
  --output "$DATA_DIR/beauty/Beauty.txt"
python - "$DATA_DIR/beauty/Beauty.txt" <<'PY'
import hashlib
import sys
from pathlib import Path

expected = "226cce9c3105299ca0db9615d7d3fb32b3175e90da43100ae352599f0f0107b8"
actual = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit(f"Beauty.txt checksum mismatch: {actual}")
print("Beauty.txt checksum verified")
PY
```

The URL follows an upstream branch; the checksum pins the required bytes, and
`prepare` checks it again. Do not replace it with raw Amazon reviews or another
model's prepared split.

```bash
python -m reproduced.esasrec.run prepare \
  --config configs/experiments/reproduction/esasrec_author_beauty_d64.yaml \
  --source "$DATA_DIR/beauty/Beauty.txt" --output-dir "$RUN_DIR/esasrec-data" --no-clearml
python -m reproduced.esasrec.run train \
  --config configs/experiments/reproduction/esasrec_author_beauty_d64.yaml \
  --data "$RUN_DIR/esasrec-data/dataset.json.gz" --output-dir "$RUN_DIR/esasrec" --no-clearml
python -m reproduced.esasrec.run evaluate \
  --data "$RUN_DIR/esasrec-data/dataset.json.gz" --checkpoint "$RUN_DIR/esasrec/best.pt" \
  --output-dir "$RUN_DIR/esasrec-evaluation" --no-clearml
```

Use fresh output directories. The default device is `cuda:0`; preparation can use
`--device cpu`, and adding it to train/evaluate enables CPU smoke checks. The
published profile retains FP32, 200 maximum epochs and patience 50.

Preparation writes `dataset.json.gz` and `manifest.json`. Training selects
`best.pt` by validation Recall@10 and writes `metrics.json`,
`selected_metrics.json`, `training.json` and local scalar logs. Evaluation takes
the configuration from the checkpoint and checks the prepared-data hash and item
mapping before loading its weights. Keep the checkpoint and prepared data together.

This native leave-one-out profile preserves source order and repeated items: the
penultimate item is validation and the final item is test. Test filtering removes
cold and previously consumed targets according to the author protocol. It is
separate from the common temporal RQ1 benchmark and does not perform its refit.

For a small offline check of preparation, real training and checkpoint reload:

```bash
python -m unittest discover -s tests/integration -p test_esasrec_local_pipeline.py -v
```

The smoke fixture validates local execution, not the table's full-data metric values.

## Notes

The d64 setting follows the author README and Spotify reproduction.
Training orchestration is ported to plain PyTorch.

[Source](https://github.com/blondered/transformer_benchmark) · [Source pins](../sources.json) · [Licenses](../../LICENSES.md).
