"""Optional numeric SETRec source comparison across native/current T5 APIs.

SETREC_REFERENCE points to the pinned official checkout (commit 2ed9a75…).
SETREC_AUTHOR_PYTHON and SETREC_AUTHOR_PYTHONPATH select Python 3.11 with native
Transformers 4.41. Current test runtime uses Transformers 5.17. CPU only; no downloads.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("DS_ACCELERATOR", "cpu")

import sentencepiece as spm
import torch
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from reproduced.setrec.model import create_model
from reproduced.setrec.trainer import fit

AUTHOR_WORKER = r"""
import json
import sys
import types
from pathlib import Path
import torch
import AE.models
torch.manual_seed(42)
root, source = map(Path, sys.argv[1:])
ae = types.ModuleType('AE.models.ae')
ae.__package__ = 'AE.models'
# Only hard-coded device placement changes; all source math is retained.
exec(compile((source/'AE/models/ae.py').read_text().replace('.cuda()', '.to("cpu")'),
             str(source/'AE/models/ae.py'), 'exec'), ae.__dict__)
sys.modules['AE.models.ae'] = ae
namespace = {'__name__': 'author_setrec_cpu'}
exec(compile((source/'model_t5.py').read_text().replace('.cuda()', '.to("cpu")'),
             str(source/'model_t5.py'), 'exec'), namespace)
fixture = torch.load(root/'fixture.pt', weights_only=True)
prompt = json.loads((source/'templates/template.json').read_text())
model = namespace['T54Rec'](
    **fixture['settings'], base_model=str(root/'t5'), cache_dir=None, device_map=fixture.get("device_map"),
    input_embeds=fixture['cf'], item_feature=fixture['sem'], input_dim=4, in_dim=8,
    m_item=6, instruction_text=[prompt['prompt_input'], prompt['response_split']])
model.eval()
torch.save(model.state_dict(), root/'author-state.pt')
out = model.predict(fixture['ids'], fixture['mask'])
loss = model(fixture['ids'], fixture['mask'], fixture['labels']).loss
loss.backward()
model.beta = torch.tensor([.7, .3, .3])
with torch.no_grad():
    ranking = model.predict(fixture['ids'], fixture['mask'], inference=True)[1]
torch.save({
    'loss': loss.detach(), 'query': out[0].detach(), 'channels': out[2].detach(),
    'reconstruction': out[5].detach(), 'ranking': ranking.detach(),
    'grads': {n: p.grad.detach() for n, p in model.named_parameters() if p.grad is not None}
}, root/'author-result.pt')
# A complete native Trainer update: identical examples eliminate sampler-order
# differences; dropout=0 isolates accumulation, clipping, AdamW and scheduling.
from transformers import Trainer, TrainingArguments
model.load_state_dict(torch.load(root/'author-state.pt', weights_only=True), strict=True)
model.zero_grad(set_to_none=True)
row = {'inputs': fixture['ids'][0], 'inputs_mask': fixture['mask'][0], 'labels': fixture['labels'][0]}
trainer = Trainer(model=model, train_dataset=[row]*4, args=TrainingArguments(
    output_dir=str(root/'native-training'), use_cpu=True, seed=42,
    per_device_train_batch_size=2, gradient_accumulation_steps=2,
    learning_rate=.001, weight_decay=0., num_train_epochs=1,
    warmup_steps=0, lr_scheduler_type='cosine', optim='adamw_torch',
    max_grad_norm=1., report_to='none', save_strategy='no',
    logging_strategy='no', disable_tqdm=True))
trainer.train()
torch.save(model.state_dict(), root/'author-trained.pt')
model.eval()
with torch.no_grad():
    out = model.predict(fixture['ids'], fixture['mask'])
    torch.save({'query': out[0], 'channels': out[2]}, root/'author-trained-result.pt')
"""


@unittest.skipUnless(
    os.environ.get("SETREC_REFERENCE") and os.environ.get("SETREC_AUTHOR_PYTHON"),
    "Requires pinned official SETRec and separate native Transformers 4.41 runtime",
)
class SETRecReferenceTests(unittest.TestCase):
    def test_release_outputs_loss_retrieval_and_gradients(self) -> None:
        self._compare_reference(mapped=False)

    def test_release_mapped_backbone_initialization_and_update(self) -> None:
        self._compare_reference(mapped=True)

    def _compare_reference(self, mapped: bool) -> None:
        source = Path(os.environ["SETREC_REFERENCE"]) / "code"
        revision = subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True
        ).strip()
        self.assertEqual(revision, "2ed9a75ad1ad3784c61bba3c68cbedbe3cfce2d7")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "t5"
            base.mkdir()
            corpus = base / "corpus.txt"
            corpus.write_text(
                "What would user be likely to purchase next after buying items ?;\n" * 20
            )
            spm.SentencePieceTrainer.train(
                input=str(corpus),
                model_prefix=str(base / "spiece"),
                vocab_size=40,
                hard_vocab_limit=False,
                pad_id=0,
                unk_id=2,
                bos_id=-1,
                eos_id=1,
                minloglevel=2,
            )
            tokenizer = T5Tokenizer.from_pretrained(base, local_files_only=True, extra_ids=0)
            self.assertGreater(len(tokenizer), 4)
            tokenizer.save_pretrained(base)
            torch.manual_seed(42)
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
            ).save_pretrained(base)
            settings = dict(
                n_cf=1,
                n_sem=2,
                n_query=3,
                alpha=0.7,
                layers=[8],
                dropout_prob=0.0,
                bn=False,
                loss_type="mse",
            )
            fixture = {
                "device_map": {"": "cpu"} if mapped else None,
                "settings": settings,
                "cf": torch.randn(6, 4),
                "sem": torch.randn(6, 8),
                "ids": torch.tensor([[1, 2], [0, 3]]),
                "mask": torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]]),
                "labels": torch.tensor([2, 3]),
            }
            torch.save(fixture, root / "fixture.pt")
            worker = root / "author.py"
            worker.write_text(AUTHOR_WORKER)
            author_paths = os.environ.get("SETREC_AUTHOR_PYTHONPATH", "")
            result = subprocess.run(
                [os.environ["SETREC_AUTHOR_PYTHON"], str(worker), str(root), str(source)],
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(filter(None, [author_paths, str(source)])),
                },
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            torch.manual_seed(42)
            model = create_model(
                {**settings, "attention_mode": "release"},
                fixture["cf"],
                fixture["sem"],
                base,
                author_device_map=mapped,
            )
            native_state = torch.load(root / "author-state.pt", weights_only=True)
            for name, tensor in model.state_dict().items():
                if name.startswith(("input_proj.", "tokenizer.", "t5_model.decoder.query_emb.")):
                    with self.subTest(initialization=name):
                        torch.testing.assert_close(tensor, native_state[name], rtol=0, atol=0)
            model.load_state_dict(native_state, strict=True)
            model.eval()
            out = model.predict(fixture["ids"], fixture["mask"])
            loss = model(fixture["ids"], fixture["mask"], fixture["labels"]).loss
            loss.backward()
            model.beta = torch.tensor([0.7, 0.3, 0.3])
            with torch.no_grad():
                ranking = model.predict(fixture["ids"], fixture["mask"], inference=True)[1]
            actual = dict(
                loss=loss.detach(),
                query=out[0],
                channels=out[2],
                reconstruction=out[5],
                ranking=ranking,
            )
            expected = torch.load(root / "author-result.pt", weights_only=True)
            for name, tensor in actual.items():
                with self.subTest(output=name):
                    torch.testing.assert_close(tensor, expected[name], rtol=1e-5, atol=1e-6)
            gradients = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
            self.assertEqual(gradients.keys(), expected["grads"].keys())
            for name, gradient in gradients.items():
                with self.subTest(gradient=name):
                    torch.testing.assert_close(
                        gradient, expected["grads"][name], rtol=1e-4, atol=1e-6
                    )

            # Compare our actual training loop with the complete native Trainer step.
            model.load_state_dict(
                torch.load(root / "author-state.pt", weights_only=True), strict=True
            )
            row = (fixture["ids"][0], fixture["mask"][0], fixture["labels"][0])
            loader = torch.utils.data.DataLoader([row] * 4, batch_size=2)
            settings = dict(
                batch_size=4,
                micro_batch_size=2,
                num_epochs=1,
                eval_steps=1,
                logging_steps=1,
                early_stopping_patience=10,
                precision="float32",
                learning_rate=0.001,
                weight_decay=0.0,
                betas=[0.9, 0.999],
                adam_epsilon=1e-8,
                max_grad_norm=1.0,
                warmup_steps=0,
            )
            fit(model, loader, loader, settings, lambda *args: None, lambda *args: None)
            trained = torch.load(root / "author-trained.pt", weights_only=True)
            query_bias = (
                "t5_model.decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
            )
            for name, tensor in model.state_dict().items():
                with self.subTest(native_training_parameter=name):
                    if name == query_bias:
                        # All query positions are zero. This bias adds one constant
                        # per head to every key; softmax is shift-invariant. Roundoff
                        # near zero can be amplified by AdamW eps without changing
                        # the model's function. Check its invariance below instead.
                        torch.testing.assert_close(
                            gradients[name], torch.zeros_like(gradients[name]), rtol=0, atol=1e-6
                        )
                        torch.testing.assert_close(
                            expected["grads"][name],
                            torch.zeros_like(expected["grads"][name]),
                            rtol=0,
                            atol=1e-6,
                        )
                    else:
                        torch.testing.assert_close(tensor, trained[name], rtol=1e-4, atol=1e-6)
            model.eval()
            with torch.no_grad():
                before = model.predict(fixture["ids"], fixture["mask"])
                trained_outputs = torch.load(root / "author-trained-result.pt", weights_only=True)
                torch.testing.assert_close(
                    before[0], trained_outputs["query"], rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    before[2], trained_outputs["channels"], rtol=1e-5, atol=1e-6
                )
                bias = (
                    model.t5_model.decoder.block[0]
                    .layer[0]
                    .SelfAttention.relative_attention_bias.weight
                )
                bias.add_(0.125)
                after = model.predict(fixture["ids"], fixture["mask"])
                torch.testing.assert_close(before[0], after[0], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(before[2], after[2], rtol=1e-5, atol=1e-6)
