"""Independent tiny numerical checks of the RQ2 planner and actual beam decoder."""

import itertools
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from reproduced.diffgrm.rq2_decoding import (
    SCHEDULES,
    STRATEGIES,
    DependencyPlanner,
    decode,
    post_select,
)


class TinyDecoder:
    n_digit = 4
    codebook_size = 4
    training = False
    config = {"dedup_strategy": "simple"}

    def __init__(self):
        self.logits = torch.tensor(
            [
                [4.0, 1.2, -0.7, -2.0],
                [2.1, 1.0, 0.2, -1.7],
                [1.6, 0.7, -0.3, -1.2],
                [3.2, 1.4, 0.1, -0.9],
            ]
        )
        self.calls = 0

    def forward_decoder_only(self, inputs, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            logits=self.logits.expand(inputs["decoder_input_ids"].shape[0], -1, -1),
            past_key_values=None,
        )


class RQ2DecodingTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyDecoder()
        self.tokenizer = SimpleNamespace(mask_token=4, codebooks_to_item_id=lambda sid: 1)
        self.hidden = torch.zeros(2, 1, 1)
        self.matrix = np.array([[0, 9, 1, 4], [9, 0, 5, 2], [1, 5, 0, 8], [4, 2, 8, 0]])
        self.planner = DependencyPlanner(self.matrix)

    def run_decode(self, **kwargs):
        return decode(
            self.model,
            self.hidden,
            self.tokenizer,
            beam_width=2,
            candidate_budget=4,
            topk=2,
            return_details=True,
            **kwargs,
        )

    def test_planner_matches_exhaustive_permutations(self):
        for schedule in SCHEDULES:
            with self.subTest(schedule=schedule):
                candidates = []
                for order in itertools.permutations(range(4)):
                    groups, offset = [], 0
                    for size in schedule:
                        groups.append(tuple(sorted(order[offset : offset + size])))
                        offset += size
                    cost = sum(
                        self.matrix[a, b] for g in groups for a, b in itertools.combinations(g, 2)
                    )
                    candidates.append((cost, tuple(groups)))
                self.assertEqual(self.planner.solve(tuple(range(4)), schedule), min(candidates))
        zero = DependencyPlanner(np.zeros((4, 4)))
        self.assertEqual(zero.solve((0, 1, 2, 3), (2, 2)), (0.0, ((0, 1), (2, 3))))

    def test_one_shot_matches_exhaustive_token_probabilities(self):
        logp = self.model.logits.log_softmax(-1)
        ranked = sorted(
            itertools.product(range(4), repeat=4),
            key=lambda sid: sum(float(logp[i, t]) for i, t in enumerate(sid)),
            reverse=True,
        )
        result = self.run_decode(schedule=(4,))
        expected = torch.tensor(ranked[:2]).expand(2, -1, -1)
        torch.testing.assert_close(result.sids, expected)
        self.assertEqual(self.model.calls, 1)

    def test_every_strategy_schedule_reveals_exactly_requested_positions(self):
        for strategy, schedule in itertools.product(STRATEGIES, SCHEDULES):
            with self.subTest(strategy=strategy, schedule=schedule):
                self.model.calls = 0
                result = self.run_decode(
                    schedule=schedule, strategy=strategy, dependency=self.planner
                )
                self.assertEqual(self.model.calls, len(schedule))
                for size, step in zip(schedule, result.trace):
                    parent = step["before"].gather(1, step["parents"][..., None].expand(-1, -1, 4))
                    changed = parent.ne(step["after"])
                    self.assertTrue(torch.all(changed.sum(-1) == size))
                    self.assertTrue(torch.all(parent[changed] == 4))
                self.assertFalse(result.candidates.eq(4).any())
                torch.testing.assert_close(
                    result.sids,
                    post_select(result.candidates, result.probability_scores, self.tokenizer, 2),
                )

    def test_zero_penalty_matches_confidence_and_random_is_reproducible(self):
        for schedule in SCHEDULES:
            with self.subTest(schedule=schedule):
                a = self.run_decode(schedule=schedule)
                b = self.run_decode(
                    schedule=schedule, strategy="dependency_aware", dependency=self.planner
                )
                torch.testing.assert_close(a.candidates, b.candidates)
                torch.testing.assert_close(a.probability_scores, b.probability_scores)
        rng = torch.get_rng_state().clone()
        a = self.run_decode(strategy="random", seed=12)
        b = self.run_decode(strategy="random", seed=12)
        torch.testing.assert_close(a.candidates, b.candidates)
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_post_selection_filters_illegal_and_duplicate_sids(self):
        seqs = torch.tensor([[[0, 0], [0, 0], [1, 1], [2, 2]]])
        tokenizer = SimpleNamespace(codebooks_to_item_id=lambda sid: None if sid == [1, 1] else 1)
        selected = post_select(seqs, torch.tensor([[1.0, 3.0, 4.0, 2.0]]), tokenizer, 3)
        torch.testing.assert_close(selected, torch.tensor([[[0, 0], [2, 2], [2, 2]]]))

    def test_nonzero_penalty_selects_low_dependency_partition(self):
        result = self.run_decode(
            schedule=(2, 2),
            strategy="dependency_aware",
            dependency=self.planner,
            dependency_lambda=10.0,
        )
        # The three possible unordered partitions cost 17, 3 and 9.
        # A penalty of 10 dominates the small differences in token log-probability.
        for batch in result.trace[0]["after"]:
            for candidate in batch:
                revealed = tuple(candidate.ne(4).nonzero().flatten().tolist())
                self.assertIn(revealed, ((0, 2), (1, 3)))
        torch.testing.assert_close(result.completed_dependency, torch.full((2, 2), 3.0))
        torch.testing.assert_close(result.selection_scores, result.probability_scores - 30)

    def test_final_singleton_uses_one_argmax_per_parent(self):
        result = self.run_decode(schedule=(3, 1))
        last = result.trace[-1]
        self.assertEqual(last["before"].shape, last["after"].shape)
        torch.testing.assert_close(last["parents"], torch.tensor([[0, 1], [0, 1]]))
        self.assertTrue(torch.all(last["after"][last["before"].eq(4)] == 0))

    def test_invalid_schedule_and_training_mode_are_rejected(self):
        for schedule in [(), (0, 4), (2, 1), (True, 3)]:
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                self.run_decode(schedule=schedule)
        self.model.training = True
        with self.assertRaisesRegex(ValueError, "eval"):
            self.run_decode()
