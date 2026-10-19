"""Exercise retained RPG/DiffGRM losses and decoding with small synthetic SIDs."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from reproduced.diffgrm.model import DIFF_GRM
from reproduced.diffgrm.utils import get_config as diffgrm_config
from reproduced.rpg.model import RPG
from reproduced.rpg.utils import get_config as rpg_config

ROOT = Path(__file__).resolve().parents[2]


def configuration(method):
    loader = rpg_config if method == "rpg" else diffgrm_config
    config = loader(
        "RPG" if method == "rpg" else "DIFF_GRM",
        "AmazonReviews2014",
        str(
            ROOT
            / ("configs/experiments/reproduction" if method == "rpg" else "tests/fixtures/configs")
            / f"{method}_beauty.yaml"
        ),
        None,
    )
    config.update(
        device="cpu",
        n_embd=12,
        n_head=3,
        n_inner=24,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
    )
    return config


class NativeModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2024)
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_rpg_training_catalog_and_graph_retrieval(self):
        config = configuration("rpg")
        config.update(
            n_layer=1, codebook_size=4, num_beams=2, n_edges=4, propagation_steps=2, chunk_size=8
        )
        dataset = SimpleNamespace(n_items=5, item2id={f"i{i}": i for i in range(1, 5)})
        tokenizer = SimpleNamespace(
            n_digit=2,
            codebook_size=4,
            vocab_size=10,
            max_token_seq_len=3,
            eos_token=9,
            ignored_label=-100,
            item2tokens={f"i{i}": (i, i + 4) for i in range(1, 5)},
            log=lambda message: None,
        )
        model = RPG(config, dataset, tokenizer)
        batch = dict(
            input_ids=torch.tensor([[1, 2, 3], [2, 3, 0]]),
            attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]),
            seq_lens=torch.tensor([3, 2]),
            labels=torch.tensor([[-100, -100, 4], [-100, 4, -100]]),
        )
        before = model.gpt2.wte.weight.detach().clone()
        loss = model(batch).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        torch.optim.AdamW(model.parameters(), lr=0.001).step()
        self.assertFalse(torch.equal(before, model.gpt2.wte.weight))
        model.eval()
        with torch.no_grad():
            exact = model.generate(batch, 2)
            model.generate_w_decoding_graph = True
            graph, visits = model.generate(batch, 2)
        # All real items are neighbors in this tiny catalog: graph and exact agree.
        torch.testing.assert_close(graph, exact)
        self.assertTrue(((exact > 0) & (exact < dataset.n_items)).all())
        self.assertEqual(tuple(visits.shape), (2, 1))

    def test_diffgrm_guided_training_and_confidence_beam(self):
        config = configuration("diffgrm")
        config.update(
            codebook_size=4,
            encoder_n_layer=1,
            decoder_n_layer=1,
            dropout=0.0,
            max_history_len=3,
            vectorized_beam_search=dict(
                top_k_final=2,
                beam_act=2,
                beam_max=2,
                dedup_strategy="simple",
                neg_inf_fp32=-1e9,
                neg_inf_fp16=-65504.0,
            ),
        )
        tokenizer = SimpleNamespace(
            vocab_size=18,
            sid_offset=2,
            mask_token=1,
            codebooks_to_item_id=lambda codes: tuple(codes),
        )
        model = DIFF_GRM(config, SimpleNamespace(), tokenizer)
        labels = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        batch = dict(
            history_sid=torch.tensor(
                [[[0, 1, 2, 3], [1, 2, 3, 0], [-1] * 4], [[3, 2, 1, 0], [-1] * 4, [-1] * 4]]
            ),
            history_mask=torch.tensor([[True, True, False], [True, False, False]]),
            decoder_input_ids=labels,
            decoder_labels=labels,
        )
        before = model.embedding.weight.detach().clone()
        loss = model(batch).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        torch.optim.AdamW(model.parameters(), lr=0.001).step()
        self.assertFalse(torch.equal(before, model.embedding.weight))
        model.eval()
        with torch.no_grad():
            codes = model.generate(batch, 2)
        self.assertEqual(tuple(codes.shape), (2, 2, 4))
        self.assertTrue(((codes >= 0) & (codes < 4)).all())


if __name__ == "__main__":
    unittest.main()
