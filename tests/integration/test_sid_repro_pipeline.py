"""Offline preparation/training/feature/evaluation flows for SETRec."""

import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("DS_ACCELERATOR", "cpu")

import numpy as np
import sentencepiece as spm
import torch
import yaml
from sentence_transformers import SentenceTransformer, models
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from reproduced.setrec.data import TrainingExamples as SETRecExamples
from reproduced.setrec.model import create_model
from reproduced.setrec.semantics import item_texts, load_embeddings
from sidrec.data.sid_repro import evaluation_rows, import_splits, prepare_amazon
from sidrec.evaluation.catalog import evaluate_catalog
from sidrec.evaluation.metrics import multi_target_metrics

ROOT = Path(__file__).resolve().parents[2]


def make_tiny_t5(folder: Path) -> None:
    folder.mkdir()
    corpus = folder / "corpus.txt"
    corpus.write_text("What would user be likely to purchase next after buying items ?;\n" * 20)
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(folder / "spiece"),
        vocab_size=40,
        hard_vocab_limit=False,
        pad_id=0,
        unk_id=2,
        bos_id=-1,
        eos_id=1,
        minloglevel=2,
    )
    tokenizer = T5Tokenizer.from_pretrained(folder, local_files_only=True, extra_ids=0)
    if len(tokenizer) <= 4:
        raise AssertionError("Expected the actual SentencePiece vocabulary, not default tokens")
    tokenizer.save_pretrained(folder)
    T5ForConditionalGeneration(
        T5Config(
            vocab_size=len(tokenizer),
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=2,
            num_decoder_layers=2,
            num_heads=2,
            dropout_rate=0.0,
        )
    ).save_pretrained(folder)


class SIDReproPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        np.random.seed(7)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.native = self.folder / "native"
        self.native.mkdir()
        rows = {
            "training_dict": [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 2, 4, 5]],
            "validation_dict": [[4], [5], [6], [1]],
            "testing_dict": [[5, 6], [6, 7], [0, 7], [3, 7]],
        }
        for name, split in rows.items():
            np.save(self.native / f"{name}.npy", dict(enumerate(split)))
        self.data = import_splits(self.native)

    def command(
        self, method: str, *args: str | Path, success: bool = True
    ) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "DS_ACCELERATOR": "cpu",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")]
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                f"reproduced.{method}.run",
                *map(str, args),
                "--device",
                "cpu",
                "--no-clearml",
            ],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=90,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def profile(self) -> tuple[dict, Path]:
        config = yaml.safe_load(
            (ROOT / "configs/experiments/reproduction/setrec_author_toys_4gpu.yaml").read_text()
        )
        # Synthetic CPU fixtures exercise the public stages, not the measured Toys inputs.
        config.pop("author_provenance")
        config["data"].update(
            user_key="user_id",
            item_key="parent_asin",
            item_fallback_key="asin",
            time_key="timestamp",
            min_train_length=2,
            item_shuffle_seed=2023,
        )
        config["runtime"]["cpu_threads"] = 1
        config["evaluation"].update(
            topk=[1, 3],
            batch_size=2,
            selection_metric="recall@1",
            beta_selection_split="validation",
        )
        config["model"].update(n_sem=2, n_query=3, layers=[8])
        config["max_history"] = 3
        config["training"].update(
            trainer="local",
            world_size=1,
            batch_size=4,
            micro_batch_size=2,
            num_epochs=1,
            precision="float32",
            val_set_size=4,
            validation_batch_size=2,
            eval_steps=2,
            logging_steps=1,
            warmup_steps=0,
        )
        config["evaluation"]["beta_candidates"] = [0.2, 0.8]
        config["semantics"] = dict(
            encoder="local-tiny-t5",
            text_format="jsonl",
            batch_size=4,
            max_length=16,
            normalize_embeddings=False,
        )
        path = self.folder / "setrec.yaml"
        path.write_text(yaml.safe_dump(config))
        return config, path

    def test_native_prefixes_targets_and_no_heldout_training(self) -> None:
        setrec = SETRecExamples([[1, 2, 3, 4, 5]], 3)
        self.assertEqual(
            [setrec[index] for index in range(len(setrec))], [([], 2), ([3], 3), ([3, 4], 4)]
        )
        histories, targets = evaluation_rows(self.data, "test")
        self.assertEqual(histories[0], [1, 2, 3, 4, 5])
        self.assertEqual(targets[0], [6, 7])
        self.assertTrue(
            all(target not in history for history, row in zip(histories, targets) for target in row)
        )

    def test_amazon_preparation_native_cutoffs_dedup_and_determinism(self) -> None:
        source = self.folder / "reviews.jsonl"
        records = [
            {"user_id": str(user), "parent_asin": str(item), "timestamp": item * 10 + user}
            for user in range(3)
            for item in range(8)
        ]
        records.append({"user_id": "0", "parent_asin": "0", "timestamp": -1})
        source.write_text("\n".join(map(json.dumps, records)))
        config, _ = self.profile()
        config["data"].update(k_core=2, split_ratio=0.17, val_multiplier=1.8)
        actual = prepare_amazon(source, config["data"])
        self.assertEqual(actual, prepare_amazon(source, config["data"]))
        self.assertEqual(actual["thresholds"], {"validation": 51, "test": 62})
        self.assertEqual(sum(map(len, actual["train"])), 16)
        self.assertEqual(sum(map(len, actual["validation"])), 4)
        self.assertEqual(sum(map(len, actual["test"])), 4)

    def test_multi_target_catalog_metrics_warm_cold_and_small_catalog(self) -> None:
        metrics = multi_target_metrics([[2, 1, 1, -1], [3, 2]], [[1, 2], []], [1, 4])
        self.assertEqual(metrics["recall@1"], 0.5)
        self.assertEqual(metrics["ndcg@4"], 1.0)
        self.assertEqual(metrics["fill@4"], 0.5)
        scores = torch.tensor([[0.8, 0.9, 0.1]])
        actual, _ = evaluate_catalog(
            lambda rows: scores.expand(len(rows), -1),
            [[1]],
            [[2, 3]],
            topk=[1, 5],
            batch_size=2,
            groups={"warm": [1, 2], "cold": [3]},
        )
        self.assertEqual(actual["recall@1"], 0.5)
        self.assertEqual(actual["cold/recall@1"], 1.0)
        self.assertEqual(actual["fill@5"], 3 / 5)

    def test_complete_runners_features_checkpoint_and_input_identity(self) -> None:
        _, set_config = self.profile()
        prepared, set_out = [self.folder / name for name in ("prepared", "set")]
        self.command(
            "setrec",
            "prepare",
            "--config",
            set_config,
            "--source",
            self.native,
            "--output-dir",
            prepared,
        )
        data_path = prepared / "dataset.json"
        # Test feature plumbing with a local fixture, not another trained model.
        cf_path = self.folder / "cf_embeddings.npz"
        np.savez_compressed(
            cf_path,
            item_ids=np.asarray(self.data["item_ids"]),
            embeddings=np.random.default_rng(7).normal(size=(8, 4)).astype(np.float32),
            metadata=json.dumps(
                {
                    "kind": "test_fixture",
                    "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                }
            ),
        )
        base_model = self.folder / "t5"
        make_tiny_t5(base_model)
        encoder = self.folder / "encoder"
        SentenceTransformer(
            modules=[models.Transformer(str(base_model), max_seq_length=16), models.Pooling(8)]
        ).save(str(encoder))
        texts = self.folder / "texts.jsonl"
        texts.write_text(
            "\n".join(
                json.dumps({"item_id": item, "text": f"user buying items {item}"})
                for item in self.data["item_ids"]
            )
        )
        features = self.folder / "semantics"
        self.command(
            "setrec",
            "build-embeddings",
            "--config",
            set_config,
            "--data",
            data_path,
            "--source",
            texts,
            "--encoder",
            encoder,
            "--output-dir",
            features,
        )
        semantics_path = features / "semantic_embeddings.npz"
        inputs = (
            "--data",
            data_path,
            "--cf",
            cf_path,
            "--semantics",
            semantics_path,
            "--base-model",
            base_model,
        )
        self.command("setrec", "train", "--config", set_config, *inputs, "--output-dir", set_out)
        set_eval = self.folder / "set_eval"
        self.command(
            "setrec",
            "evaluate",
            "--checkpoint",
            set_out / "best.pt",
            *inputs,
            "--output-dir",
            set_eval,
        )
        self.assertEqual(
            json.loads((set_out / "metrics.json").read_text()),
            json.loads((set_eval / "metrics.json").read_text()),
        )
        selection = json.loads((set_out / "beta_selection.json").read_text())
        self.assertEqual(selection["split"], "validation")
        checkpoint = torch.load(set_out / "best.pt", weights_only=True)
        self.assertEqual(checkpoint["beta"], selection["beta"])
        self.assertGreater(checkpoint["step"], 0)
        original = load_embeddings(cf_path, self.data["item_ids"])
        torch.testing.assert_close(original, checkpoint["model_state"]["input_embeds.0.weight"][1:])
        # Swapped semantic bytes must be rejected, even with the same item IDs.
        with np.load(semantics_path) as values:
            altered = dict(values)
        altered["embeddings"] = altered["embeddings"] + 0.1
        np.savez_compressed(semantics_path, **altered)
        failed = self.command(
            "setrec",
            "evaluate",
            "--checkpoint",
            set_out / "best.pt",
            *inputs,
            "--output-dir",
            self.folder / "invalid",
            success=False,
        )
        self.assertIn("inputs differ", failed.stderr)

    def test_native_feature_import_and_empty_history_loss(self) -> None:
        config, config_path = self.profile()
        data_path = self.folder / "dataset.json"
        data_path.write_text(json.dumps(self.data))
        cf_path, sem_path = self.folder / "cf.pkl", self.folder / "sem.npy"
        with cf_path.open("wb") as stream:
            pickle.dump(np.ones((8, 4), dtype=np.float32), stream)
        np.save(sem_path, np.ones((8, 8), dtype=np.float32))
        output = self.folder / "features"
        self.command(
            "setrec",
            "import-features",
            "--config",
            config_path,
            "--data",
            data_path,
            "--cf",
            cf_path,
            "--semantics",
            sem_path,
            "--output-dir",
            output,
        )
        cf = load_embeddings(output / "cf_embeddings.npz", self.data["item_ids"])
        sem = load_embeddings(output / "semantic_embeddings.npz", self.data["item_ids"])
        base_model = self.folder / "t5"
        make_tiny_t5(base_model)
        model = create_model(config["model"], cf, sem, base_model)
        loss = model(
            torch.zeros(2, 2, dtype=torch.long),
            torch.zeros(2, 6, dtype=torch.long),
            torch.tensor([1, 2]),
        ).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.t5_model.decoder.query_emb.weight.grad)

    def test_text_catalog_alignment(self) -> None:
        texts = self.folder / "texts.jsonl"
        texts.write_text(
            "\n".join(
                json.dumps({"item_id": item, "text": item})
                for item in reversed(self.data["item_ids"])
            )
        )
        self.assertEqual(item_texts(texts, self.data["item_ids"], "jsonl"), self.data["item_ids"])
        with self.assertRaisesRegex(ValueError, "Missing item texts"):
            item_texts(texts, [*self.data["item_ids"], "missing"], "jsonl")
        texts.write_text(
            json.dumps(
                {
                    "parent_asin": "a",
                    "title": " Book ",
                    "description": [" Useful ", None],
                    "categories": ["Reading", None],
                    "store": "Shop",
                }
            )
        )
        self.assertEqual(
            item_texts(texts, ["a"], "amazon23_metadata"),
            [
                "The item title is Book. Useful. It has the categories of Reading. The brand of this item is Shop."
            ],
        )

    @unittest.skipUnless(
        os.environ.get("SID_REPRO_REFERENCE"), "Pinned SID-Repro checkout not supplied"
    )
    def test_pinned_source_preparation_examples_and_metrics(self) -> None:
        reference = Path(os.environ["SID_REPRO_REFERENCE"])

        def load(relative: str):
            path = reference / relative
            # Compare only the declared revision, not an arbitrary later checkout.
            original = subprocess.run(
                ["git", "show", f"26a0cc7a2ab174621e3252b9a0c4d33c6978bc88:{relative}"],
                cwd=reference,
                capture_output=True,
                check=True,
            ).stdout
            self.assertEqual(path.read_bytes(), original)
            spec = importlib.util.spec_from_file_location("sid_repro_reference", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        native_data = load("baselines/reference/code/utils/data_utils.py")
        dataset = native_data.SequentialDataset(str(self.native) + "/", 3, 3, 2)
        ours = SETRecExamples(self.data["train"], 3)
        self.assertEqual(
            [ours[index] for index in range(len(ours))],
            [(dataset[index][0], dataset[index][1]) for index in range(len(dataset))],
        )
        native_metrics = load("baselines/reference/code/utils/eval_utils.py")
        gold, ranked = [[1, 2], [3]], [[2, 0, 1], [0, 3, 2]]
        reference_metrics = native_metrics.computeTopNAccuracy(gold, ranked, [1, 3])
        actual = multi_target_metrics(ranked, gold, [1, 3])
        for index, name in enumerate(("precision", "recall", "ndcg", "mrr")):
            self.assertEqual(
                [round(actual[f"{name}@{k}"], 4) for k in (1, 3)], reference_metrics[index]
            )
        native_prep = load("pipeline/data/make_setrec_splits.py")
        source = self.folder / "reviews.jsonl"
        records = [
            {"user_id": str(user), "parent_asin": str(item), "timestamp": item * 10 + user}
            for user in range(3)
            for item in range(8)
        ]
        source.write_text("\n".join(map(json.dumps, records)))
        config, _ = self.profile()
        config["data"].update(k_core=2, split_ratio=0.17, val_multiplier=1.8)
        actual = prepare_amazon(source, config["data"])
        interactions = {
            str(user): {str(item): item * 10 + user for item in range(8)} for user in range(3)
        }
        interactions = native_prep.select_kcore(interactions, k=2, verbose=False)
        _, _, train, validation, test = native_prep.split_by_global_time(interactions)
        train, validation, test, _ = native_prep.drop_short_train_users(train, validation, test)
        users, items = native_prep.make_maps(train, validation, test)
        expected = native_prep.remap_splits(train, validation, test, users, items)
        self.assertEqual(actual["item_ids"], sorted(items, key=items.get))
        for ours_name, source_name in (
            ("train", "training_dict"),
            ("validation", "validation_dict"),
            ("test", "testing_dict"),
        ):
            self.assertEqual(
                actual[ours_name],
                [[item + 1 for item in row] for row in expected[source_name].values()],
            )


if __name__ == "__main__":
    unittest.main()
