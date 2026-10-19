"""Pinned model delivery for preparation jobs; downloaded weights stay outside the repo."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import yaml

from sidrec.paths import ROOT


def model_spec(name: str) -> dict[str, str]:
    """Look up a model name or repository in the shared, versioned input manifest."""
    manifest = ROOT / "configs/semantics/beauty_encoders.yaml"
    specs = yaml.safe_load(manifest.read_text())
    for key, spec in specs.items():
        if name in (key, spec["repository"]):
            return {field: spec[field] for field in ("repository", "revision")}
    raise ValueError(f"No pinned model revision configured for {name}")


def download_model(repository: str, revision: str) -> Path:
    """Fetch exactly one revision, including tokenizer and SentenceTransformer modules.

    Keep the model basename for native SID cache naming. Download only the
    safetensors distribution, avoiding duplicate PyTorch/TF/Flax/ONNX weights.
    A local override remains available in each runner for networks without Hub access.
    """
    from huggingface_hub import snapshot_download

    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Use a full model commit SHA, not a moving branch or tag")
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    destination = cache / "sidrec-models" / revision / repository
    print(f"Loading {repository}@{revision} into {destination}", flush=True)
    return Path(
        snapshot_download(
            repo_id=repository,
            revision=revision,
            local_dir=destination,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
            max_workers=4,
        )
    )


def main() -> None:
    """Download real weights and check tokenization/forward execution in the job image."""
    import numpy as np
    import torch

    from .local import checksum, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", default=["sentence-t5-base", "t5-small", "sentence-t5-xxl"]
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--model-root", type=Path, help="Mounted model directories; do not contact the Hub"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected job image/flavor")
    results = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": args.device,
        "models": {},
    }
    try:
        for name in args.models:
            spec = model_spec(name)
            path = args.model_root / name if args.model_root else download_model(**spec)
            if not path.is_dir():
                raise FileNotFoundError(f"Model input directory is missing: {path}")
            if spec["repository"].startswith("sentence-transformers/"):
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(str(path), device=args.device, local_files_only=True)
                vectors = model.encode(["A face cream", "A beauty product"], convert_to_numpy=True)
                if vectors.shape != (2, 768) or not np.isfinite(vectors).all():
                    raise ValueError(f"Unexpected encoder output: {vectors.shape}")
                shape = list(vectors.shape)
            else:
                from transformers import T5ForConditionalGeneration, T5Tokenizer

                tokenizer = T5Tokenizer.from_pretrained(str(path), local_files_only=True)
                model = T5ForConditionalGeneration.from_pretrained(
                    str(path), local_files_only=True
                ).to(args.device)
                batch = tokenizer("A beauty product", return_tensors="pt").to(args.device)
                with torch.inference_mode():
                    logits = model(
                        **batch,
                        decoder_input_ids=torch.zeros((1, 1), dtype=torch.long, device=args.device),
                    ).logits
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite T5 output")
                shape = list(logits.shape)
                del logits, batch
            results["models"][name] = {**spec, "sha256": checksum(path), "output_shape": shape}
            print(json.dumps(results["models"][name]), flush=True)
            del model
            if args.device == "cuda":
                torch.cuda.empty_cache()
    finally:
        write_json(args.output, results)


if __name__ == "__main__":
    main()
