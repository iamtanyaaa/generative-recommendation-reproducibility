"""Exercise native RPG staging, selection and reload without remote services.

Tiny deterministic embeddings/SIDs replace the expensive representation fitting;
model training, native data handling, checkpoint identities and evaluation are real.
"""

import gzip
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from reproduced.rpg.data import AmazonReviews2014
from reproduced.rpg.model import RPG
from reproduced.rpg.tokenizer import RPGTokenizer
from reproduced.rpg.trainer import Trainer
from reproduced.rpg.utils import get_config
from sidrec.experiments.local import checksum
from sidrec.experiments.native_amazon import run

ROOT = Path(__file__).resolve().parents[2]


class RPGLocalPipelineTests(unittest.TestCase):
    def test_prepare_train_evaluate_preserve_artifacts_without_network(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        config = get_config(
            "RPG",
            "AmazonReviews2014",
            str(ROOT / "configs/experiments/reproduction/rpg_beauty.yaml"),
            None,
        )
        config.update(
            n_embd=12,
            n_head=3,
            n_inner=24,
            n_layer=1,
            n_codebook=2,
            codebook_size=4,
            sent_emb_dim=8,
            sent_emb_pca=4,
            num_beams=2,
            n_edges=4,
            propagation_steps=2,
            chunk_size=8,
            max_item_seq_len=8,
            train_batch_size=4,
            eval_batch_size=4,
            epochs=1,
            warmup_steps=0,
            num_workers=0,
            topk=[1, 2],
            val_metric="ndcg@2",
            clearml_project=None,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            reviews = [
                {"reviewerID": f"u{user}", "asin": f"i{(user + step) % 12}", "unixReviewTime": step}
                for user in range(12)
                for step in range(7)
            ]
            metadata = [{"asin": f"i{i}", "title": f"Item {i}"} for i in range(12)]
            for name, rows in (
                ("reviews_Beauty_5.json.gz", reviews),
                ("meta_Beauty.json.gz", metadata),
            ):
                with gzip.open(raw / name, "wt") as stream:
                    stream.write("\n".join(json.dumps(row) for row in rows))
            encoder = root / "sentence-t5-base"
            encoder.mkdir()
            (encoder / "fixture.txt").write_text("local encoder fixture")

            def embeddings(tokenizer, dataset, output):
                vectors = (
                    np.random.RandomState(7)
                    .normal(size=(dataset.n_items - 1, 8))
                    .astype(np.float32)
                )
                vectors.tofile(output)
                return vectors

            def codes(tokenizer, vectors, output, train_mask):
                self.assertEqual(vectors.shape, (12, 4))
                self.assertTrue(train_mask.all())
                Path(output).write_text(
                    json.dumps(
                        {item: [i % 4, i // 4] for i, item in enumerate(tokenizer.id2item[1:])}
                    )
                )

            def stage(name, destination, prepared=None, checkpoint=None):
                args = SimpleNamespace(
                    stage=name,
                    output_dir=destination,
                    device="cpu",
                    no_clearml=True,
                    raw_dir=raw,
                    encoder_dir=encoder,
                    prepared_cache=prepared,
                    checkpoint=checkpoint,
                )
                run(
                    args,
                    deepcopy(config),
                    dataset_type=AmazonReviews2014,
                    tokenizer_type=RPGTokenizer,
                    model_type=RPG,
                    trainer_type=Trainer,
                )

            evaluate = Trainer.evaluate

            def seeded_evaluate(trainer, dataloader, split="test"):
                # Graph retrieval starts from random nodes. Compare reloads using
                # the same evaluation RNG, independent of prior training steps.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(17)
                    return evaluate(trainer, dataloader, split)

            with (
                patch.object(Trainer, "evaluate", seeded_evaluate),
                patch(
                    "sidrec.experiments.native_amazon.download_model",
                    side_effect=AssertionError("Unexpected encoder download"),
                ),
                patch(
                    "reproduced.rpg.data.download_file",
                    side_effect=AssertionError("Unexpected data download"),
                ),
                patch.object(RPGTokenizer, "_encode_sent_emb", embeddings),
                patch.object(RPGTokenizer, "_generate_semantic_id_opq", codes),
            ):
                stage("prepare", root / "prepared")
                cache = root / "prepared/cache"
                cache_sha = checksum(cache)
                with patch.object(
                    RPGTokenizer,
                    "_generate_semantic_id_opq",
                    side_effect=AssertionError("Unexpected SID fitting"),
                ):
                    stage("train", root / "trained", cache)
                    checkpoint = root / "trained/best.pt"
                    self.assertTrue(checkpoint.with_suffix(".identity.json").is_file())
                    weights_sha = checksum(checkpoint)
                    stage("evaluate", root / "evaluated", cache, checkpoint)
                self.assertEqual(checksum(checkpoint), weights_sha)
                self.assertEqual(checksum(cache), cache_sha)
                trained = json.loads((root / "trained/metrics.json").read_text())
                evaluated = json.loads((root / "evaluated/metrics.json").read_text())
                self.assertEqual(trained, evaluated)
                self.assertTrue(all(np.isfinite(value) for value in evaluated.values()))
                self.assertTrue((root / "evaluated/selected_metrics.json").is_file())
