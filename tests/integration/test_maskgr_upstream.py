"""Compare with pinned author computations; set MASKGR_UPSTREAM to a clean checkout.

AST selection executes original definitions without importing their infrastructure.
Only the unused CUDA timestep allocation is removed for this CPU comparison.
The nn.Module lifecycle shell is shared; Lightning/DDP behavior is not tested.
"""

import ast
import copy
import math
import os
import subprocess
import unittest
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from reproduced.maskgr.data import SequenceDataset, collate
from reproduced.maskgr.model import create_model
from reproduced.maskgr.retrieval import recommend

ROOT = Path(__file__).resolve().parents[2]


class BaseModule(torch.nn.Module):
    def __init__(
        self, model, optimizer, scheduler, loss_function, evaluator, training_loop_function=None
    ):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_function = loss_function
        self.evaluator = evaluator
        self.training_loop_function = training_loop_function

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


def load_definitions(root: Path) -> dict:
    """Load exact scientific definitions from the checkout, excluding imports/framework hooks."""
    namespace = dict(
        torch=torch,
        math=math,
        copy=copy,
        defaultdict=defaultdict,
        dataclass=dataclass,
        field=field,
        product=product,
        ABC=ABC,
        abstractmethod=abstractmethod,
        BaseModule=BaseModule,
        nn=torch.nn,
        F=torch.nn.functional,
        pad_sequence=torch.nn.utils.rnn.pad_sequence,
    )
    selections = {
        "src/data/loading/components/interfaces.py": {
            "LabelFunctionOutput",
            "SequentialModelInputData",
            "SequentialModuleLabelData",
        },
        "src/data/loading/utils.py": {"pad_or_trim_sequence", "combine_list_of_tensor_dicts"},
        "src/data/loading/components/label_function.py": {
            "LabelFunction",
            "Identity",
            "NextKTokenMasking",
        },
        "src/data/loading/components/pre_processing.py": {
            "is_feature_in_features_to_apply",
            "map_sparse_id_to_semantic_id",
        },
        "src/data/loading/components/collate_functions.py": {"collate_fn_train"},
        "src/components/loss_functions.py": {"FullBatchCrossEntropyLoss"},
        "src/experimental/modules/rotary_position_encoding.py": {
            "RotaryPositionEncoding",
            "RotaryMultiheadAttention",
            "RotaryTransformerEncoderLayer",
            "RotaryTransformerEncoder",
        },
        "src/experimental/modules/discrete_diffusion_module.py": {"DiscreteDiffusionModule"},
    }
    for relative, names in selections.items():
        tree = ast.parse((root / relative).read_text())
        definitions = [node for node in tree.body if getattr(node, "name", None) in names]
        if {node.name for node in definitions} != names:
            raise AssertionError(f"Missing upstream definitions: {relative}")
        for node in definitions:
            if node.name == "DiscreteDiffusionModule":
                method = next(
                    m for m in node.body if getattr(m, "name", "") == "beam_search_generation"
                )
                method.body = [
                    statement
                    for statement in method.body
                    if not (
                        isinstance(statement, ast.Assign)
                        and any(
                            isinstance(target, ast.Name) and target.id == "timesteps"
                            for target in statement.targets
                        )
                    )
                ]
        module = ast.Module(
            body=[
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                *definitions,
            ],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(root / relative), "exec"), namespace)
    return namespace


@unittest.skipUnless(
    os.environ.get("MASKGR_UPSTREAM"), "Set MASKGR_UPSTREAM to the pinned clean author checkout"
)
class MaskGRUpstreamParityTests(unittest.TestCase):
    def test_native_batches_masking_loss_logits_gradients_and_beams(self) -> None:
        import json
        import tempfile

        root = Path(os.environ["MASKGR_UPSTREAM"])
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        self.assertEqual(commit, "b2d44f211dfc1931f957596a7721e2ffd9e3529b")
        self.assertEqual(
            subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True),
            "",
        )
        native = load_definitions(root)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        config = yaml.safe_load((ROOT / "tests/fixtures/configs/maskgr_amazon_p5.yaml").read_text())
        self.assertEqual(config["decoding"]["beam_score_dtype"], "float16")
        self.assertTrue(config["training"]["drop_last"])
        # Source parity is a separate target from the default paper recipe.
        config["loss"]["reduction"] = "weight_mean"
        config["model"].update(
            num_positions=2,
            vocab_size=4,
            embedding_dim=8,
            n_heads=2,
            feedforward_dim=16,
            n_layers=1,
            dropout=0.0,
        )
        config["decoding"].update(num_steps=2, num_candidates=2)
        sids = torch.tensor([[0, 0], [1, 1], [2, 2], [2, 2]])
        sequences = [
            [0, 1, 0, 2, 1],
            [2, 0],
        ]  # Truncation, unequal lengths, repeat and SID collision.
        rows = [
            native["map_sparse_id_to_semantic_id"](
                {"sequence_data": torch.tensor(sequence)},
                SimpleNamespace(semantic_id_map={"sequence_data": sids.t()}),
                features_to_apply=["sequence_data"],
                num_hierarchies=2,
            )
            for sequence in sequences
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "examples.jsonl"
            path.write_text(
                "".join(
                    json.dumps(
                        {"history_item_ids": list(map(str, s[:-1])), "target_item_id": str(s[-1])}
                    )
                    + "\n"
                    for s in sequences
                )
            )
            dataset = SequenceDataset(path, list(map(str, range(4))), sids, max_tokens=6)
            batches = [dataset[index] for index in range(len(dataset))]
        torch.manual_seed(7)
        model = create_model(config, sids)
        reference = native["DiscreteDiffusionModule"](
            model=native["RotaryTransformerEncoder"](
                native["RotaryTransformerEncoderLayer"](
                    d_model=8,
                    nhead=2,
                    dim_feedforward=16,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=1,
            ),
            optimizer=None,
            scheduler=None,
            evaluator=None,
            loss_function=native["FullBatchCrossEntropyLoss"](
                **{key: value for key, value in config["loss"].items() if key != "reduction"}
            ),
            num_hierarchies=2,
            vocab_size=4,
            embedding_dim=8,
            padding_token_id=-1,
            codebooks=sids.t(),
            diffusion_config=copy.deepcopy(config["decoding"]),
            projection=True,
            use_rotary_position_encoding=True,
        )
        reference.load_state_dict(model.state_dict())
        train = native["collate_fn_train"](
            copy.deepcopy(rows),
            labels={"sequence_data": SimpleNamespace(transform=native["Identity"]())},
            sequence_length=6,
            padding_token=-1,
            masking_token=4,
        )
        ours = collate(batches, 2, 4)
        torch.testing.assert_close(
            train[0].transformed_sequences["sequence_data"],
            ours[0].transformed_sequences["sequence_data"],
        )
        # Native collate caps the requested width at the actual in-batch maximum.
        # Short train/evaluation batches must not be padded to the configured cap.
        for evaluate in (False, True):
            transform = native["NextKTokenMasking"](next_k=2) if evaluate else native["Identity"]()
            fixed_reference = native["collate_fn_train"](
                copy.deepcopy(rows[1:]),
                labels={"sequence_data": SimpleNamespace(transform=transform)},
                sequence_length=12,
                padding_token=-1,
                masking_token=4,
            )
            fixed_local = collate(batches[1:], 2, 4, evaluate=evaluate, max_tokens=12)
            if evaluate:
                inputs, locations = reference.get_modified_eval_inputs(
                    fixed_reference[0].transformed_sequences["sequence_data"],
                    fixed_reference[1].label_location["sequence_data"],
                )
                fixed_reference[0].transformed_sequences["sequence_data"] = inputs
                fixed_reference[1].label_location["sequence_data"] = locations
            torch.testing.assert_close(
                fixed_reference[0].transformed_sequences["sequence_data"],
                fixed_local[0].transformed_sequences["sequence_data"],
            )
            if evaluate:
                torch.testing.assert_close(fixed_reference[1].labels, fixed_local[1].labels)
                torch.testing.assert_close(
                    fixed_reference[1].label_location, fixed_local[1].label_location
                )
        torch.manual_seed(11)
        expected = reference.mask_input_and_labels(*train)
        torch.manual_seed(11)
        actual = model.mask_input_and_labels(*ours)
        for left, right in zip(expected[:2], actual[:2]):
            for attribute in ("transformed_sequences", "labels", "label_location"):
                if hasattr(left, attribute):
                    torch.testing.assert_close(getattr(left, attribute), getattr(right, attribute))
        torch.testing.assert_close(expected[2], actual[2])
        ref_output, ref_loss = reference.model_step(*expected)
        output, loss = model.model_step(*actual)
        torch.testing.assert_close(output, ref_output)
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(
            output @ model.item_sid_embedding_table_encoder.weight.t(),
            ref_output @ reference.item_sid_embedding_table_encoder.weight.t(),
        )
        loss.backward()
        ref_loss.backward()
        for parameter, original in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, original.grad)
        model.eval()
        reference.eval()
        for policy in ("top-prob", "random", "left-to-right"):
            model.diffusion_config["unmasking_type"] = policy
            reference.diffusion_config["unmasking_type"] = policy
            ref_batch = native["collate_fn_train"](
                copy.deepcopy(rows),
                labels={"sequence_data": SimpleNamespace(transform=native["NextKTokenMasking"](2))},
                sequence_length=6,
                padding_token=-1,
                masking_token=4,
            )
            inputs, locations = reference.get_modified_eval_inputs(
                ref_batch[0].transformed_sequences["sequence_data"],
                ref_batch[1].label_location["sequence_data"],
            )
            local_batch = collate(batches, 2, 4, evaluate=True)
            torch.testing.assert_close(
                inputs, local_batch[0].transformed_sequences["sequence_data"]
            )
            torch.testing.assert_close(locations, local_batch[1].label_location["sequence_data"])
            torch.testing.assert_close(
                ref_batch[1].labels["sequence_data"], local_batch[1].labels["sequence_data"]
            )
            ref_batch[0].transformed_sequences["sequence_data"] = inputs
            ref_batch[1].label_location["sequence_data"] = locations
            torch.manual_seed(31)
            with torch.no_grad():
                generated, scores = reference.beam_search_generation(*ref_batch)
                generated = reference.project_generated_ids(generated)
            torch.manual_seed(31)
            actual_ids, actual_scores, _ = recommend(model, local_batch)
            torch.testing.assert_close(actual_ids, generated)
            torch.testing.assert_close(actual_scores, scores, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
