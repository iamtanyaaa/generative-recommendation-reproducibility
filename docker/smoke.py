"""Check the public runtime without fetching data or pretrained weights."""

import argparse
import importlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    import torch

    from sidrec.experiments import local

    root = Path(__file__).resolve().parents[1]
    assert Path(local.__file__).resolve().parents[3] == root
    for module in ("faiss", "sentencepiece", "sentence_transformers", "polars", "pyarrow"):
        importlib.import_module(module)
    for model in ("rpg", "diffgrm", "tiger", "esasrec", "epic", "setrec", "llada_rec"):
        importlib.import_module(f"reproduced.{model}.run")
    importlib.import_module("reproduced.maskgr.run")
    importlib.import_module("benchmark.run")
    assert (root / "poetry.lock").is_file()
    assert (root / "reproduced/sources.json").is_file()
    assert (root / "configs/experiments/benchmark.yaml").is_file()
    assert importlib.util.find_spec("clearml") is None
    assert shutil.which("cc"), "Triton GPU execution requires a C compiler"
    assert torch.version.cuda is not None
    if args.require_gpu:
        assert torch.cuda.is_available(), "No CUDA device is available to the container"
        assert torch.arange(4, device="cuda").sum().item() == 6
    print(
        json.dumps(
            {
                "status": "ok",
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu_available": torch.cuda.is_available(),
            }
        )
    )


if __name__ == "__main__":
    main()
