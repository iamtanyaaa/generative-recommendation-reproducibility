"""Offline GRID preparation checks, including a real tiny T5 encoder and k-means."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Keep optional developer DeepSpeed from probing MPS in this CPU-only fixture.
os.environ.setdefault("DS_ACCELERATOR", "cpu")

import numpy as np
import torch
import yaml

from reproduced.maskgr.grid import assign_sids, create_quantizer, read_items
from reproduced.maskgr.prepare import convert_sids
from reproduced.maskgr.quantization.collision import deduplicate_rows_in_tensor

ROOT = Path(__file__).resolve().parents[2]


class MaskGRGridTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("GRID_UPSTREAM"), "Set GRID_UPSTREAM to the pinned clean GRID checkout"
    )
    def test_quantization_matches_author_definitions(self) -> None:
        import ast
        import functools
        import io
        from abc import ABC, abstractmethod
        from types import SimpleNamespace
        from unittest.mock import patch

        from reproduced.maskgr.grid import fit_quantizer
        from reproduced.maskgr.quantization.residual_quantization import ResidualQuantization

        root = Path(os.environ["GRID_UPSTREAM"])
        self.assertEqual(
            subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip(),
            "2fe3475b2d369580234093f35d52b1a2f54d0472",
        )
        self.assertEqual(
            subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True),
            "",
        )

        class Lifecycle(torch.nn.Module):
            @property
            def device(self):
                return next(self.parameters()).device

        namespace = dict(
            torch=torch,
            nn=torch.nn,
            functools=functools,
            ABC=ABC,
            abstractmethod=abstractmethod,
            LightningModule=Lifecycle,
            MeanMetric=lambda: SimpleNamespace(reset=lambda: None),
            rank_zero_only=lambda fn: fn,
            TrainerFn=SimpleNamespace(FITTING="fit"),
            open_local_or_remote=lambda path, mode: io.BytesIO(Path(path).read_bytes()),
        )
        selections = {
            "src/components/distance_functions.py": {
                "DistanceFunction",
                "SquaredEuclideanDistance",
            },
            "src/components/clustering_initializers.py": {
                "ClusteringInitializer",
                "KMeansPlusPlusInitInitializer",
            },
            "src/components/loss_functions.py": {"WeightedSquaredError"},
            "src/models/modules/clustering/base_clustering_module.py": {"BaseClusteringModule"},
            "src/models/modules/clustering/mini_batch_kmeans.py": {"MiniBatchKMeans"},
            "src/utils/tensor_utils.py": {"deduplicate_rows_in_tensor"},
        }
        for path, names in selections.items():
            tree = ast.parse((root / path).read_text())
            body = [node for node in tree.body if getattr(node, "name", None) in names]
            self.assertEqual({node.name for node in body}, names)
            body.insert(
                0,
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            )
            exec(
                compile(
                    ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), path, "exec"
                ),
                namespace,
            )
        path = "src/modules/clustering/residual_quantization.py"
        cls = next(
            node
            for node in ast.parse((root / path).read_text()).body
            if getattr(node, "name", "") == "ResidualQuantization"
        )
        forward = next(node for node in cls.body if getattr(node, "name", "") == "forward")
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(
                        body=[
                            ast.ImportFrom(
                                module="__future__", names=[ast.alias(name="annotations")], level=0
                            ),
                            forward,
                        ],
                        type_ignores=[],
                    )
                ),
                path,
                "exec",
            ),
            namespace,
        )
        ReferenceRQ = type(
            "ReferenceRQ", (ResidualQuantization,), {"forward": namespace["forward"]}
        )
        settings = {
            "num_codebooks": 2,
            "codebook_size": 3,
            "init_buffer_size": 8,
            "normalize_residuals": True,
            "max_steps": 6,
            "max_epochs": 10,
            "learning_rate": 0.5,
            "batch_size": 8,
            "precision": "float32",
        }

        def create_reference(settings, dimensions, device):
            distance = namespace["SquaredEuclideanDistance"]()
            layers = torch.nn.ModuleList(
                [
                    namespace["MiniBatchKMeans"](
                        3,
                        dimensions,
                        distance,
                        namespace["KMeansPlusPlusInitInitializer"](
                            3, distance, initialize_on_cpu=False
                        ),
                        init_buffer_size=8,
                        optimizer=None,
                    )
                    for _ in range(2)
                ]
            )
            model = ReferenceRQ(layers).to(device)
            model.trainer = SimpleNamespace(state=SimpleNamespace(fn="fit"))
            for layer in layers:
                layer.on_train_start()
            return model

        torch.manual_seed(5)
        embeddings = torch.randn(16, 8)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        for precision in ("float32", "bf16-mixed"):
            settings["precision"] = precision
            torch.manual_seed(43)
            ours = fit_quantizer(embeddings, settings, torch.device("cpu"), lambda *_: None)
            torch.manual_seed(43)
            with patch("reproduced.maskgr.grid.create_quantizer", create_reference):
                reference = fit_quantizer(
                    embeddings, settings, torch.device("cpu"), lambda *_: None
                )
            for actual, expected in zip(ours.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            reference.trainer.state.fn = "predict"
            with torch.no_grad():
                native_codes = reference(embeddings)[0]
            with tempfile.TemporaryDirectory() as directory:
                file = str(Path(directory) / "codes.pt")
                torch.save(native_codes, file)
                expected = namespace["deduplicate_rows_in_tensor"](file, return_tensor=True).t()
            actual, _ = assign_sids(ours, embeddings, 16, 256)
            torch.testing.assert_close(actual, expected)

    def test_native_collision_numbering_and_vocabulary_limit(self) -> None:
        codes = torch.tensor([[2, 1], [0, 0], [2, 1], [1, 0], [0, 0]])
        expected = [[2, 1, 1], [0, 0, 1], [2, 1, 2], [1, 0, 0], [0, 0, 2]]
        self.assertEqual(deduplicate_rows_in_tensor(codes).tolist(), expected)
        settings = {
            "num_codebooks": 1,
            "codebook_size": 1,
            "init_buffer_size": 2,
            "normalize_residuals": True,
        }
        model = create_quantizer(settings, 2, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "collision digit exceeds"):
            assign_sids(model, torch.ones(3, 2), batch_size=2, vocab_size=3)

    def test_item_mapping_rejects_duplicate_and_missing_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "items.jsonl"
            for rows in (
                [{"id": 1, "text": "a"}],
                [{"id": 0, "text": "a"}, {"id": 0, "text": "b"}],
            ):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaises(ValueError):
                    read_items([path])

    def test_embeddings_sids_cli_and_native_maskgr_artifact(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import PreTrainedTokenizerFast, T5Config, T5EncoderModel

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            encoder_dir = folder / "encoder"
            encoder_dir.mkdir()
            vocab = {
                "<pad>": 0,
                "</s>": 1,
                "<unk>": 2,
                "item": 3,
                **{f"w{i}": i + 4 for i in range(16)},
            }
            backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
            backend.pre_tokenizer = Whitespace()
            backend.post_processor = TemplateProcessing(
                single="$A </s>", special_tokens=[("</s>", 1)]
            )
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
            )
            tokenizer.save_pretrained(encoder_dir)
            torch.manual_seed(7)
            T5EncoderModel(
                T5Config(
                    vocab_size=len(vocab),
                    d_model=8,
                    d_kv=4,
                    d_ff=16,
                    num_layers=1,
                    num_heads=2,
                    dropout_rate=0.0,
                )
            ).save_pretrained(encoder_dir)
            config = yaml.safe_load(
                (ROOT / "configs/experiments/reproduction/maskgr_grid_sids.yaml").read_text()
            )
            # Keep a configured project: reporting must still be opt-in.
            config.update(clearml_project="unused-test-project", reproduction_profile="test_grid")
            config["encoder"].update(
                name="tiny-local-t5", embedding_dim=8, batch_size=4, max_length=8
            )
            config["quantization"].update(
                num_codebooks=2,
                codebook_size=3,
                init_buffer_size=8,
                batch_size=8,
                inference_batch_size=4,
                max_steps=6,
                precision="float32",
            )
            config_path = folder / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))
            items = folder / "items.jsonl"
            items.write_text(
                "".join(
                    json.dumps({"id": i, "text": f"item w{i}"}) + "\n" for i in reversed(range(16))
                )
            )
            env = {
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1",
            }

            def run(stage: str, output: str, *extra: str | Path, success: bool = True):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "reproduced.maskgr.build_sids",
                        stage,
                        "--config",
                        str(config_path),
                        "--device",
                        "cpu",
                        "--output-dir",
                        str(folder / output),
                        *map(str, extra),
                    ],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    # Cold HF/optional framework imports can exceed 45s on macOS.
                    timeout=360 if stage == "all" else 180,
                )
                self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
                return result

            run("embeddings", "embeddings", "--item-files", items, "--encoder-dir", encoder_dir)
            embeddings = np.load(folder / "embeddings/item_embeddings.npy")
            self.assertEqual(embeddings.shape, (16, 8))
            np.testing.assert_array_equal(
                np.load(folder / "embeddings/item_ids.npy"), np.arange(16)
            )
            # Independent masked mean reference including EOS, without normalization.
            encoder = T5EncoderModel.from_pretrained(encoder_dir).eval()
            tokens = tokenizer(
                ["item w0"],
                max_length=8,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                states = encoder(
                    input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]
                ).last_hidden_state
                expected = states[0, : int(tokens["attention_mask"].sum())].mean(0)
            torch.testing.assert_close(
                torch.from_numpy(embeddings[0]), expected, rtol=1e-5, atol=1e-6
            )
            run("sids", "sids", "--embeddings-dir", folder / "embeddings")
            run("sids", "sids-again", "--embeddings-dir", folder / "embeddings")
            codes = torch.load(folder / "sids/sids.pt", weights_only=True)
            self.assertEqual(codes.shape, (3, 16))
            self.assertEqual(torch.unique(codes.t(), dim=0).shape[0], 16)
            torch.testing.assert_close(
                codes, torch.load(folder / "sids-again/sids.pt", weights_only=True)
            )
            run("all", "complete", "--item-files", items, "--encoder-dir", encoder_dir)
            np.testing.assert_array_equal(
                embeddings, np.load(folder / "complete/embeddings/item_embeddings.npy")
            )
            torch.testing.assert_close(
                codes,
                torch.load(folder / "complete/sids/sids.pt", weights_only=True),
                rtol=0,
                atol=0,
            )
            convert_sids(folder / "sids/sids.pt", folder / "converted.npz", 3, 256)
            with (
                np.load(folder / "converted.npz") as converted,
                np.load(folder / "sids/sids.npz") as direct,
            ):
                np.testing.assert_array_equal(converted["sids"], direct["sids"])
                np.testing.assert_array_equal(converted["item_ids"], direct["item_ids"])
            metadata = json.loads((folder / "sids/metadata.json").read_text())
            self.assertEqual(metadata["stats"]["unique_final_sids"], 16)
            np.save(folder / "embeddings/item_embeddings.npy", embeddings + 1)
            failure = run(
                "sids", "mismatch", "--embeddings-dir", folder / "embeddings", success=False
            )
            self.assertIn("checksum mismatch", failure.stderr)
            self.assertFalse((folder / "mismatch").exists())


if __name__ == "__main__":
    unittest.main()
