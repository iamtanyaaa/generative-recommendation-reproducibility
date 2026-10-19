"""Compare temporal SID bindings against their native data and ranking boundaries."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_temporal_training import fixture, tiny_profile

from benchmark.adapters.factory import create_sid_adapter
from benchmark.adapters.maskgr import MaskAdapter
from benchmark.adapters.tiger import TIGERAdapter
from benchmark.training_data import TrainingData


class TemporalSIDLayoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_tiger_compacts_full_native_beam_before_topk_without_dedup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            data = TrainingData(root, 3, dense=False)
            codes = torch.arange(len(data.catalog))[:, None].repeat(1, 4)
            adapter = create_sid_adapter(
                tiny_profile("tiger", "amazon-2014-beauty"),
                data,
                "cpu",
                codes,
                codebooks=torch.randn(3, 256, 8),
            )
            tokens = codes + torch.tensor([1, 257, 513, 769])
            beams = torch.stack([torch.zeros(4, dtype=torch.long), tokens[1], tokens[1], tokens[2]])
            with patch(
                "reproduced.tiger.decoding.preference_beam_search", return_value=beams[None]
            ):
                actual = adapter._predict(torch.tensor([[0, 1, 2]]), 2)
            self.assertEqual(actual, [[int(data.catalog[1]), int(data.catalog[1])]])

    def test_tiger_eos_preserves_cold_history_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            data = TrainingData(root, 3, dense=False)
            codes = torch.arange(len(data.catalog))[:, None].repeat(1, 4)
            adapter = TIGERAdapter(
                tiny_profile("tiger", "amazon-2014-beauty"),
                data,
                "cpu",
                codes,
                codebooks=torch.randn(3, 256, 8),
            )
            history = data.histories([(999, int(data.catalog[0]), 999)], "cpu")
            tokens, _ = adapter.tiger_inputs(history, lengths=[3])
            self.assertEqual(tokens[0, :4].tolist(), [0] * 4)
            self.assertEqual(tokens[0, 4:8].tolist(), [1, 257, 513, 769])
            self.assertEqual(tokens[0, 8:].tolist(), [0, 0, 0, 0, 1025])
            empty, _ = adapter.tiger_inputs(torch.zeros(1, 3, dtype=torch.long))
            self.assertEqual(empty[0, 0].item(), 1025)
            self.assertTrue(empty[0, 1:].eq(0).all())

    def test_expanded_yambda_suffix_trains_reloads_and_decodes_high_codes(self):
        from transformers import LogitsProcessor, LogitsProcessorList

        from reproduced.maskgr.data import move_batch

        class ForceSID(LogitsProcessor):
            def __init__(self, tokens):
                self.tokens = tokens

            def __call__(self, inputs, scores):
                scores = torch.full_like(scores, -torch.inf)
                scores[:, self.tokens[inputs.shape[1] - 1]] = 0
                return scores

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root / "data")
            data = TrainingData(root / "data", 3, dense=False)
            for name, positions, adapter_type in (
                ("tiger", 4, TIGERAdapter),
                ("maskgr", 5, MaskAdapter),
            ):
                with self.subTest(model=name):
                    profile = tiny_profile(name)
                    codes = torch.zeros(len(data.catalog), positions, dtype=torch.long)
                    codes[:, -1] = torch.arange(1, len(codes) + 1)
                    codes[:3, -1] = torch.tensor([256, 11462, 16383])
                    kwargs = {"codebooks": torch.randn(3, 256, 8)} if name == "tiger" else {}
                    adapter = adapter_type(profile, data, "cpu", codes, **kwargs)
                    rows = torch.tensor([[0, 1, 2, 3], [0, 2, 3, 1]])
                    if name == "tiger":
                        self.assertEqual(adapter.model.config.vocab_size, 17154)
                        self.assertEqual(adapter.eos_token_id, 17153)
                        inputs, _ = adapter.tiger_inputs(rows[:, :-1])
                        self.assertTrue(inputs.eq(17153).any())
                        self.assertTrue(inputs.eq(769 + 11462).any())
                        numerator, denominator = adapter.objective(rows, 0, 1)
                        loss = numerator / denominator
                        loss.backward()
                        table = adapter.model.shared.weight
                        target_token = 769 + 16383
                    else:
                        model = adapter.model
                        self.assertEqual(
                            model.item_sid_embedding_table_encoder.num_embeddings, 17414
                        )
                        self.assertEqual(model.input_masking_token_id, 16384)
                        self.assertEqual(model.masking_token_id, 256)
                        raw = torch.cat([codes[:1], torch.full((1, 5), 16384)], 1)
                        raw = torch.cat([raw, torch.full((1, 5), -1)], 1)
                        transformed, _ = model.transform_input_and_labels(raw, None, None)
                        self.assertEqual(transformed[0, 4].item(), 1028 + 256)
                        self.assertTrue(transformed[0, 5:10].eq(256).all())
                        self.assertTrue(transformed[0, 10:].eq(17413).all())
                        # Mask target suffix 16383 explicitly and verify the true full-softmax loss.
                        sequences = [codes[[0, 2]].flatten(), codes[[1, 0]].flatten()]
                        from reproduced.maskgr.data import collate as mask_collate

                        batch = move_batch(mask_collate(sequences, 5, 16384, evaluate=True), "cpu")
                        _, loss = model.model_step(*batch, torch.ones(2))
                        loss.backward()
                        table = model.item_sid_embedding_table_encoder.weight
                        target_token = 1028 + 16383
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(torch.isfinite(table.grad).all())
                    self.assertGreater(table.grad[target_token].abs().sum().item(), 0)
                    adapter.configure_optimizer().step()
                    path = root / f"{name}.pt"
                    torch.save(
                        {
                            "profile": profile,
                            "assets": adapter.assets,
                            "state": adapter.model.state_dict(),
                        },
                        path,
                    )
                    saved = torch.load(path, weights_only=True)
                    args = {"codebooks": saved["assets"]["codebooks"]} if name == "tiger" else {}
                    reloaded = adapter_type(
                        saved["profile"], data, "cpu", saved["assets"]["codes"], **args
                    )
                    reloaded.model.load_state_dict(saved["state"])
                    adapter.model.eval()
                    reloaded.model.eval()
                    if name == "tiger":
                        torch.testing.assert_close(
                            adapter.objective(rows, 0, 1)[0],
                            reloaded.objective(rows, 0, 1)[0],
                            rtol=0,
                            atol=0,
                        )
                        forced = (codes[2] + reloaded.offsets).tolist()
                        generate = reloaded.model.generate
                        with patch.object(
                            reloaded.model,
                            "generate",
                            side_effect=lambda **kw: generate(
                                **kw, logits_processor=LogitsProcessorList([ForceSID(forced)])
                            ),
                        ):
                            ranked = reloaded._predict(rows[:1, :-1], 1)
                    else:
                        batch = reloaded.batch(rows[:1, :-1], evaluate=True)
                        raw = batch[0].transformed_sequences["sequence_data"]
                        tokens, _ = reloaded.model.transform_input_and_labels(raw, None, None)
                        torch.testing.assert_close(
                            adapter.model(tokens), reloaded.model(tokens), rtol=0, atol=0
                        )
                        forced = codes[2] + reloaded.model.position_offsets

                        def probabilities(hidden):
                            output = hidden.new_zeros((*hidden.shape[:2], 17414))
                            positions = torch.arange(hidden.shape[1]) % 5
                            output[:, torch.arange(hidden.shape[1]), forced[positions]] = 1
                            return output

                        with patch.object(
                            reloaded.model,
                            "encoder_output_to_probabilities",
                            side_effect=probabilities,
                        ):
                            ranked = reloaded._predict(rows[:1, :-1], 1)
                    self.assertEqual(ranked, [[int(data.catalog[2])]])
                    overflow = codes.clone()
                    overflow[0, -1] = 16384
                    with self.assertRaisesRegex(ValueError, "position's vocabulary"):
                        adapter_type(profile, data, "cpu", overflow, **kwargs)


if __name__ == "__main__":
    unittest.main()
