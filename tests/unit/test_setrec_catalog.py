"""Full-vector candidate masking, ties and source metric denominators.

SETREC_REFERENCE optionally selects the pinned official checkout for direct
execution of its warm-ranking block and metric function. No downloads or GPU.
"""

import ast
import copy
import importlib.util
import os
import unittest
from pathlib import Path

import torch

from reproduced.setrec.evaluator import evaluate_native_catalog
from sidrec.evaluation.metrics import multi_target_metrics


class SETRecCatalogTests(unittest.TestCase):
    def test_full_vector_tied_warm_ranking_and_native_metrics(self) -> None:
        scores = torch.ones(12)
        warm = [1, 3, 5, 7, 9, 11, 12]
        cold = [2, 4, 6, 8, 10]
        namespace = {
            "ratings": scores,
            "cold_tensor": torch.tensor(cold) - 1,
            "topk": [5],
            "torch": torch,
            "copy": copy,
        }
        reference = os.environ.get("SETREC_REFERENCE")
        if reference:
            path = Path(reference) / "code/finetune_t5.py"
            source = ast.parse(path.read_text())
            # Execute precisely the native mask/topk/cpu-transfer statements.
            for parent in ast.walk(source):
                body = getattr(parent, "body", None)
                if not isinstance(body, list):
                    continue
                for index, node in enumerate(body):
                    if (
                        isinstance(node, ast.Assign)
                        and isinstance(node.targets[0], ast.Name)
                        and node.targets[0].id == "warm_ratings"
                    ):
                        block = ast.Module(body=body[index : index + 4], type_ignores=[])
                        exec(compile(block, str(path), "exec"), namespace)
                        break
                if "pred" in namespace:
                    break
            self.assertIn("pred", namespace)
            spec = importlib.util.spec_from_file_location(
                "native_setrec_metrics", path.parent / "utils/eval_utils.py"
            )
            native = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(native)
            metric = native.computeTopNAccuracy
        else:
            masked = scores.clone()
            masked[torch.tensor(cold) - 1] = -1e16
            namespace["pred"] = masked.topk(5).indices.tolist()
            metric = None
        ranked = [[item + 1 for item in namespace["pred"]]]
        # Gold at native rank1 makes NDCG sensitive to a changed tie order.
        targets = [[ranked[0][0]]]
        result, timing = evaluate_native_catalog(
            lambda rows: scores[None].expand(len(rows), -1),
            [[1]],
            targets,
            topk=[5],
            batch_size=1,
            groups={"warm": warm, "cold": cold},
        )
        expected = multi_target_metrics(ranked, targets, [5])
        for name, value in expected.items():
            self.assertEqual(result[f"warm/{name}"], value)
        self.assertEqual(result["warm/users"], 1)
        self.assertEqual(result["cold/users"], 0)
        self.assertEqual(timing["num_model_calls"], 1)
        if metric:
            reference_values = metric(targets, ranked, [5])
            for name, values in zip(["precision", "recall", "ndcg", "mrr"], reference_values):
                self.assertEqual(round(result[f"warm/{name}@5"], 4), values[0])

    def test_group_targets_and_empty_groups_have_native_denominators(self) -> None:
        result, _ = evaluate_native_catalog(
            lambda rows: torch.tensor([[5.0, 4.0, 3.0, 2.0] for _ in rows]),
            [[1], [2]],
            [[1, 2], [3]],
            topk=[2],
            batch_size=2,
            groups={"warm": [1, 2], "cold": [3, 4]},
        )
        self.assertEqual(result["warm/users"], 1)
        self.assertEqual(result["cold/users"], 1)
        self.assertEqual(result["warm/recall@2"], 1.0)
        self.assertEqual(result["cold/recall@2"], 1.0)
        self.assertEqual(result["recall@2"], 0.5)
