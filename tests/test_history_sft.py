"""CPU checks with random tiny Qwen weights; no downloaded model or GPU needed.

Run: python -m unittest discover -s tests -p 'test_history_sft.py' -v
Uses the project's transformers==4.57.1 API.
"""

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from data import SidSFTDataset, SidItemFeatDataset, FusionSeqRecDataset, EvalSidDataset
from sft import HistoryDataCollator, HistoryQwen2ForCausalLM, load_sft_model


ROOT = Path(__file__).resolve().parents[1]


def tiny_tokenizer():
    backend = Tokenizer(models.WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]",
    )
    tokenizer.add_tokens([f"<{level}_{i}>" for level in "abc" for i in range(8)])
    tokenizer.padding_side = "left"
    return tokenizer


def config(tokenizer):
    return Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=24, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096, attention_dropout=0.0,
        tie_word_embeddings=True, pad_token_id=0, eos_token_id=None, bos_token_id=1,
        history_rank=4,
    )


class HistorySFTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.tokenizer = tiny_tokenizer()
        self.model = HistoryQwen2ForCausalLM(config(self.tokenizer)).eval()
        sid = lambda i: self.tokenizer.encode(f"<a_{i}><b_{i}><c_{i}>")
        self.features = [
            {"input_ids": [2] + sid(0) + sid(1) + [2], "attention_mask": [1] * 8,
             "history_item_ids": [sid(0), sid(1)], "history_response_start": 7},
            {"input_ids": [2] + sid(2) + [2], "attention_mask": [1] * 5,
             "history_item_ids": [sid(2)], "history_response_start": 4},
        ]
        self.collator = HistoryDataCollator(self.tokenizer, pad_to_multiple_of=None)
        self.batch = self.collator(self.features)

    def activate(self):
        with torch.no_grad():
            self.model.history_adapter.alpha.fill_(0.25)
            self.model.history_adapter.recency_bias.normal_(std=0.2)
            self.model.history_adapter.level_logits.normal_(std=0.2)

    def test_zero_initialization_matches_original_qwen(self):
        baseline = Qwen2ForCausalLM(config(self.tokenizer)).eval()
        baseline.load_state_dict({k: v for k, v in self.model.state_dict().items()
                                  if not k.startswith("history_adapter.")})
        with torch.no_grad():
            expected = baseline(input_ids=self.batch["input_ids"], attention_mask=self.batch["attention_mask"]).logits
            actual = self.model(**self.batch).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_plain_base_checkpoint_starts_at_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            Qwen2ForCausalLM(config(self.tokenizer)).save_pretrained(directory)
            model = load_sft_model(directory, history_adapter=True, history_rank=4)
        self.assertEqual(model.history_adapter.alpha.count_nonzero().item(), 0)

    def test_new_sid_embeddings_match_between_baseline_and_improved(self):
        with tempfile.TemporaryDirectory() as directory:
            Qwen2ForCausalLM(config(self.tokenizer)).save_pretrained(directory)
            torch.manual_seed(123)
            baseline = load_sft_model(directory, history_adapter=False)
            baseline.resize_token_embeddings(len(self.tokenizer) + 3)
            torch.manual_seed(123)
            improved = load_sft_model(directory, history_adapter=True, history_rank=4)
            improved.resize_token_embeddings(len(self.tokenizer) + 3)
        torch.testing.assert_close(
            improved.get_input_embeddings().weight, baseline.get_input_embeddings().weight,
            rtol=0, atol=0,
        )

    def test_incomplete_history_checkpoint_is_rejected(self):
        from safetensors.torch import load_file, save_file
        with tempfile.TemporaryDirectory() as directory:
            self.model.save_pretrained(directory)
            path = Path(directory) / "model.safetensors"
            state = load_file(str(path))
            state.pop("history_adapter.out.weight")
            save_file(state, str(path), metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "missing trained"):
                load_sft_model(directory)

    def test_bfloat16_forward_is_finite(self):
        self.activate()
        self.model.to(torch.bfloat16)
        with torch.no_grad():
            output = self.model(**self.batch).logits
        self.assertTrue(torch.isfinite(output).all())

    def test_gradient_update_learns_adapter(self):
        batch = copy.deepcopy(self.batch)
        response = torch.tensor([[3, 4, 1], [4, 3, 1]])
        prompt_width = batch["input_ids"].shape[1]
        batch["input_ids"] = torch.cat((batch["input_ids"], response), dim=1)
        batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(response)), dim=1)
        batch["labels"] = torch.full_like(batch["input_ids"], -100)
        batch["labels"][:, prompt_width:] = response
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = self.model(**batch).loss
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, parameter in self.model.history_adapter.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                if step == 1:
                    self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
            self.assertGreater(self.model.history_adapter.alpha.grad.abs().sum().item(), 0)
            optimizer.step()

    def test_empty_history_has_zero_contribution_and_defined_gradients(self):
        self.activate()
        batch = copy.deepcopy(self.batch)
        batch["history_token_mask"].zero_()
        baseline = Qwen2ForCausalLM(config(self.tokenizer)).eval()
        baseline.load_state_dict({k: v for k, v in self.model.state_dict().items()
                                  if not k.startswith("history_adapter.")})
        expected = baseline(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        output = self.model(**batch).logits
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        output.sum().backward()
        for parameter in self.model.history_adapter.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.count_nonzero().item(), 0)

    def test_padding_adjusts_response_position(self):
        self.assertEqual(self.batch["history_response_start"].tolist(), [7, 7])
        self.assertEqual(self.batch["history_token_mask"].sum(dim=(1, 2)).tolist(), [6, 3])

    def test_gold_answer_cannot_change_first_prediction(self):
        self.activate()
        first = copy.deepcopy(self.batch)
        second = copy.deepcopy(self.batch)
        for batch, token in [(first, 3), (second, 4)]:
            batch["input_ids"] = torch.cat((batch["input_ids"], torch.full((2, 2), token)), dim=1)
            batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones(2, 2, dtype=torch.long)), dim=1)
        with torch.no_grad():
            a = self.model(**first).logits[:, :8]
            b = self.model(**second).logits[:, :8]
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_history_and_queries_are_isolated_between_users(self):
        self.activate()
        changed = copy.deepcopy(self.batch)
        changed["history_token_mask"][0, 1].zero_()
        with torch.no_grad():
            expected = self.model(**self.batch).logits
            actual = self.model(**changed).logits
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
        torch.testing.assert_close(actual[0, :7], expected[0, :7], rtol=0, atol=0)
        self.assertFalse(torch.equal(actual[0, 7], expected[0, 7]))

    def test_checkpoint_round_trip_keeps_history_weights(self):
        self.activate()
        with torch.no_grad():
            expected = self.model(**self.batch).logits
        with tempfile.TemporaryDirectory() as directory:
            self.model.save_pretrained(directory)
            restored = load_sft_model(directory).eval()
            self.assertTrue(restored.config.history_adapter_enabled)
            self.assertEqual(restored.config.history_rank, 4)
            with torch.no_grad():
                actual = restored(**self.batch).logits
            with self.assertRaises(ValueError):
                load_sft_model(directory, history_adapter=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cached_logits_match_full_recomputation(self):
        self.activate()
        batch = copy.deepcopy(self.batch)
        with torch.no_grad():
            output = self.model(**batch, use_cache=True)
            past = output.past_key_values
            for token in [3, 4, 5]:
                new_token = torch.full((2, 1), token)
                batch["input_ids"] = torch.cat((batch["input_ids"], new_token), dim=1)
                batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones(2, 1, dtype=torch.long)), dim=1)
                expected = self.model(**batch, use_cache=False).logits[:, -1]
                cached_batch = dict(batch, input_ids=new_token, past_key_values=past)
                cached = self.model(**cached_batch, use_cache=True)
                past = cached.past_key_values
                torch.testing.assert_close(cached.logits[:, -1], expected, rtol=1e-5, atol=1e-6)

    def test_beam_search_matches_without_cache(self):
        self.activate()
        kwargs = dict(max_new_tokens=3, num_beams=3, num_return_sequences=3, do_sample=False)
        with torch.no_grad():
            cached = self.model.generate(**self.batch, use_cache=True, **kwargs)
            uncached = self.model.generate(**self.batch, use_cache=False, **kwargs)
        self.assertTrue(torch.equal(cached, uncached))

    def test_beam_batch_matches_individual_users(self):
        self.activate()
        kwargs = dict(max_new_tokens=3, num_beams=3, num_return_sequences=3, do_sample=False)
        with torch.no_grad():
            together = self.model.generate(**self.batch, **kwargs)[:, -3:]
            separate = torch.cat([
                self.model.generate(**self.collator([feature]), **kwargs)[:, -3:]
                for feature in self.features
            ])
        self.assertTrue(torch.equal(together, separate))

    def test_dataset_tasks_keep_original_tokens_and_mask_only_past_items(self):
        # Use real repository data, but only two examples per task for CPU checks.
        root = ROOT / "data/Amazon"
        category = "Industrial_and_Scientific"
        csv = root / f"train/{category}_5_2016-10-2018-11.csv"
        item = root / f"index/{category}.item.json"
        index = root / f"index/{category}.index.json"
        self.tokenizer.add_tokens(sorted({token for sid in json.loads(index.read_text()).values() for token in sid}))
        for cls, kwargs in [
            (SidSFTDataset, dict(train_file=str(csv))),
            (SidItemFeatDataset, dict(item_file=str(item), index_file=str(index))),
            (FusionSeqRecDataset, dict(train_file=str(csv), item_file=str(item), index_file=str(index))),
            (EvalSidDataset, dict(train_file=str(csv), test=True)),
        ]:
            common = dict(tokenizer=self.tokenizer, sample=2, seed=42, category="industrial and scientific items")
            baseline = cls(**kwargs, **common)
            improved = cls(**kwargs, **common, history_adapter=True)
            for original, feature in zip(baseline, improved):
                for key, value in original.items():
                    self.assertEqual(value, feature[key], (cls.__name__, key))
                if cls is SidItemFeatDataset:
                    self.assertEqual(feature["history_item_ids"], [])
                else:
                    self.assertGreater(len(feature["history_item_ids"]), 0)
                self.assertLess(feature["history_response_start"], len(feature["input_ids"]))

    def test_trainer_mixed_tasks_evaluates_saves_and_reloads(self):
        from datasets import Dataset
        from transformers import Trainer, TrainingArguments
        features = copy.deepcopy(self.features)
        features.append({"input_ids": [2, 3, 4, 2], "attention_mask": [1] * 4,
                         "history_item_ids": [], "history_response_start": 2})
        for feature in features:
            start = feature["history_response_start"] + 1
            feature["input_ids"].extend([3, 4, 1])
            feature["attention_mask"].extend([1, 1, 1])
            feature["labels"] = [-100] * start + feature["input_ids"][start:]
        dataset = Dataset.from_list(features * 2)
        with tempfile.TemporaryDirectory() as directory:
            trainer = Trainer(
                model=self.model,
                args=TrainingArguments(
                    output_dir=directory, use_cpu=True, per_device_train_batch_size=2,
                    per_device_eval_batch_size=2, gradient_accumulation_steps=2,
                    max_steps=2, eval_strategy="steps", eval_steps=1,
                    save_strategy="steps", save_steps=1, load_best_model_at_end=True,
                    save_total_limit=1, report_to="none", remove_unused_columns=False,
                    disable_tqdm=True,
                ),
                train_dataset=dataset, eval_dataset=dataset, data_collator=self.collator,
            )
            trainer.train()
            self.assertTrue(torch.isfinite(torch.tensor(trainer.evaluate()["eval_loss"])))
            self.assertIsNotNone(trainer.state.best_model_checkpoint)
            restored = load_sft_model(trainer.state.best_model_checkpoint)
            self.assertTrue(restored.config.history_adapter_enabled)

    def test_evaluation_entrypoint_generates_legal_recommendations(self):
        import pandas as pd
        import evaluate
        self.activate()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "checkpoint"
            self.model.save_pretrained(checkpoint)
            self.tokenizer.save_pretrained(checkpoint)
            sid = lambda i: f"<a_{i}><b_{i}><c_{i}>"
            test_csv = directory / "test.csv"
            pd.DataFrame([
                {"history_item_sid": repr([sid(0), sid(1)]), "item_sid": sid(2)},
                {"history_item_sid": repr([sid(2)]), "item_sid": sid(3)},
            ]).to_csv(test_csv, index=False)
            info = directory / "info.txt"
            info.write_text("\n".join(f"{sid(i)}\tTitle {i}\t{i}" for i in range(8)))
            result = directory / "predictions.json"
            evaluate.main(
                base_model=str(checkpoint), info_file=str(info),
                category="Industrial_and_Scientific", test_data_path=str(test_csv),
                result_json_data=str(result), batch_size=2, num_beams=3, max_new_tokens=8,
            )
            rows = json.loads(result.read_text())
        self.assertEqual(len(rows), 2)
        legal = {sid(i) for i in range(8)}
        for row in rows:
            self.assertEqual(len(row["predict"]), 3)
            self.assertTrue(all(prediction in legal for prediction in row["predict"]))

    def test_scale_invariant_residual_norm(self):
        self.activate()
        adapter = self.model.history_adapter.eval()
        h = torch.randn(2, 6, 24)
        hist = torch.randn(2, 3, 24)
        hmask = torch.tensor([[True, True, True], [True, False, False]])
        qmask = torch.tensor([[False, False, False, False, True, True], [False, False, False, False, True, True]])
        steps = torch.tensor([[-4, -3, -2, -1, 0, 1], [-4, -3, -2, -1, 0, 1]])
        with torch.no_grad():
            r1 = (adapter(h, hist, hmask, qmask, steps) - h)[:, 4:].norm(dim=-1) / h[:, 4:].norm(dim=-1)
            r2 = (adapter(h * 100.0, hist * 0.1, hmask, qmask, steps) - h * 100.0)[:, 4:].norm(dim=-1) / (h * 100.0)[:, 4:].norm(dim=-1)
        torch.testing.assert_close(r1, r2, rtol=1e-3, atol=1e-3)
        self.assertGreater(r1.mean().item(), 0.05)

    def test_sid_trie_loss_matches_exact_sibling_ce(self):
        import torch.nn.functional as F
        from trie_loss import SIDTrieLoss

        with tempfile.TemporaryDirectory() as directory:
            idx_path = Path(directory) / "mini.index.json"
            idx_data = {
                "0": ["<a_0>", "<b_0>", "<c_0>"],
                "1": ["<a_0>", "<b_0>", "<c_1>"],
                "2": ["<a_0>", "<b_1>", "<c_2>"],
                "3": ["<a_1>", "<b_2>", "<c_3>"],
            }
            idx_path.write_text(json.dumps(idx_data))
            loss_fn = SIDTrieLoss(str(idx_path), self.tokenizer)

            t = lambda tok: self.tokenizer.convert_tokens_to_ids(tok)
            # Sample 0: valid SID <a_0><b_0><c_0>; Sample 1: plain text (no SID)
            labels = torch.tensor([
                [-100, -100, t("<a_0>"), t("<b_0>"), t("<c_0>"), 1],
                [-100, -100, 2, 2, 2, 1],
            ])
            logits = torch.randn(2, 6, len(self.tokenizer), requires_grad=True)
            actual = loss_fn(logits, labels)

            # Manual exact sibling CE for Sample 0:
            # shift positions: logits[0, 1] -> <a_0> among {<a_0>, <a_1>}
            #                  logits[0, 2] -> <b_0> among {<b_0>, <b_1>}
            #                  logits[0, 3] -> <c_0> among {<c_0>, <c_1>}
            l0 = F.cross_entropy(logits[0, 1, [t("<a_0>"), t("<a_1>")]].unsqueeze(0), torch.tensor([0]))
            l1 = F.cross_entropy(logits[0, 2, [t("<b_0>"), t("<b_1>")]].unsqueeze(0), torch.tensor([0]))
            l2 = F.cross_entropy(logits[0, 3, [t("<c_0>"), t("<c_1>")]].unsqueeze(0), torch.tensor([0]))
            expected = (l0 + l1 + l2) / 3.0
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            actual.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            # Unmasked non-SID sample should get zero gradient from TrieLoss
            self.assertEqual(logits.grad[1].abs().sum().item(), 0.0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
