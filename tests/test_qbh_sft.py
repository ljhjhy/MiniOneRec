"""CPU unit tests for QBH-SFT (Quantization-Bridge History-Aware SFT).

Run: python -m unittest discover -s tests -p 'test_qbh_sft.py' -v
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config

from sft import HistoryDataCollator, QBHQwen2ForCausalLM, load_sft_model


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


def make_catalog_files(directory: Path, emb_dim: int = 16):
    # 8 items with nontrivial shared prefixes so L1 and L2 both have multiple siblings.
    index = {
        "0": ["<a_0>", "<b_0>", "<c_0>"],
        "1": ["<a_0>", "<b_0>", "<c_1>"],
        "2": ["<a_0>", "<b_1>", "<c_2>"],
        "3": ["<a_0>", "<b_1>", "<c_3>"],
        "4": ["<a_1>", "<b_2>", "<c_4>"],
        "5": ["<a_1>", "<b_2>", "<c_5>"],
        "6": ["<a_1>", "<b_3>", "<c_6>"],
        "7": ["<a_2>", "<b_4>", "<c_7>"],
    }
    rng = np.random.default_rng(42)
    embs = rng.standard_normal((8, emb_dim)).astype(np.float32)
    idx_path = directory / "mini.index.json"
    emb_path = directory / "mini.emb-qwen-td.npy"
    idx_path.write_text(json.dumps(index))
    np.save(emb_path, embs)
    return idx_path, emb_path, index


def tiny_qbh_config(tokenizer, emb_dim=16):
    return Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=24, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096, attention_dropout=0.0,
        tie_word_embeddings=True, pad_token_id=0, eos_token_id=None, bos_token_id=1,
        qbh_emb_dim=emb_dim, qbh_rank=8, qbh_num_heads=2,
        qbh_input_bridge=True, qbh_output_bridge=True,
        qbh_whitening=True, qbh_center_logits=True,
    )


class QBHSFTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.tokenizer = tiny_tokenizer()
        self.idx_path, self.emb_path, self.index = make_catalog_files(self.tmp, emb_dim=16)
        self.model = QBHQwen2ForCausalLM(tiny_qbh_config(self.tokenizer, emb_dim=16)).eval()
        self.model.load_qbh_catalog(str(self.idx_path), str(self.emb_path), self.tokenizer)

        sid = lambda i: self.tokenizer.encode("".join(self.index[str(i)]))
        self.sid = sid
        self.features = [
            {"input_ids": [2] + sid(0) + sid(1) + [2], "attention_mask": [1] * 8,
             "history_item_ids": [sid(0), sid(1)], "history_response_start": 7},
            {"input_ids": [2] + sid(4) + [2], "attention_mask": [1] * 5,
             "history_item_ids": [sid(4)], "history_response_start": 4},
        ]
        self.collator = HistoryDataCollator(self.tokenizer, pad_to_multiple_of=None)
        self.batch = self.collator(self.features)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_cached_logits_match_full_recomputation_across_all_3_sid_levels(self):
        batch = copy.deepcopy(self.batch)
        # Feed a real valid 3-token SID (<a_0><b_0><c_1>) step by step to test levels 0, 1, 2!
        seq = self.sid(1) + [2]
        with torch.no_grad():
            output = self.model(**batch, use_cache=True)
            past = output.past_key_values
            for token in seq:
                new_token = torch.full((2, 1), token, dtype=torch.long)
                batch["input_ids"] = torch.cat((batch["input_ids"], new_token), dim=1)
                batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones(2, 1, dtype=torch.long)), dim=1)
                expected = self.model(**batch, use_cache=False).logits[:, -1]
                cached_batch = dict(batch, input_ids=new_token, past_key_values=past)
                cached = self.model(**cached_batch, use_cache=True)
                past = cached.past_key_values
                torch.testing.assert_close(cached.logits[:, -1], expected, rtol=1e-4, atol=1e-5)

    def test_beam_search_matches_without_cache(self):
        kwargs = dict(max_new_tokens=4, num_beams=3, num_return_sequences=3, do_sample=False)
        with torch.no_grad():
            cached = self.model.generate(**self.batch, use_cache=True, **kwargs)
            uncached = self.model.generate(**self.batch, use_cache=False, **kwargs)
        self.assertTrue(torch.equal(cached, uncached))

    def test_beam_batch_matches_individual_users(self):
        kwargs = dict(max_new_tokens=4, num_beams=3, num_return_sequences=3, do_sample=False)
        with torch.no_grad():
            together = self.model.generate(**self.batch, **kwargs)[:, -4:]
            separate = torch.cat([
                self.model.generate(**self.collator([feature]), **kwargs)[:, -4:]
                for feature in self.features
            ])
        self.assertTrue(torch.equal(together, separate))

    def test_gold_answer_cannot_change_first_prediction(self):
        first = copy.deepcopy(self.batch)
        second = copy.deepcopy(self.batch)
        for batch, sid_idx in [(first, 1), (second, 5)]:
            ans = torch.tensor([self.sid(sid_idx), self.sid(sid_idx)], dtype=torch.long)
            batch["input_ids"] = torch.cat((batch["input_ids"], ans), dim=1)
            batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(ans)), dim=1)
        with torch.no_grad():
            a = self.model(**first).logits[:, :8]
            b = self.model(**second).logits[:, :8]
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_history_isolated_between_users_and_nontrivial_logit_effect(self):
        changed = copy.deepcopy(self.batch)
        changed["history_token_mask"][0, 1].zero_()
        with torch.no_grad():
            expected = self.model(**self.batch).logits
            actual = self.model(**changed).logits
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
        # User 0's output logits MUST meaningfully change when history changes!
        diff = (actual[0, 7] - expected[0, 7]).abs().max().item()
        self.assertGreater(diff, 0.05)

    def test_gradient_updates_all_qbh_parameters(self):
        self.model.train()
        batch = copy.deepcopy(self.batch)
        ans = torch.tensor([self.sid(2) + [1], self.sid(5) + [1]], dtype=torch.long)
        prompt_width = batch["input_ids"].shape[1]
        batch["input_ids"] = torch.cat((batch["input_ids"], ans), dim=1)
        batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(ans)), dim=1)
        batch["labels"] = torch.full_like(batch["input_ids"], -100)
        batch["labels"][:, prompt_width:] = ans

        out = self.model(**batch)
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()
        for name, param in self.model.qbh_adapter.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero grad for {name}")

    def test_bfloat16_and_empty_history_safe(self):
        self.model.to(torch.bfloat16)
        batch = copy.deepcopy(self.batch)
        batch["history_token_mask"].zero_()
        with torch.no_grad():
            logits = self.model(**batch).logits
        self.assertTrue(torch.isfinite(logits).all())

    def test_checkpoint_round_trip_and_evaluate_entrypoint(self):
        import evaluate
        with torch.no_grad():
            expected = self.model(**self.batch).logits
        ckpt = self.tmp / "ckpt"
        self.model.save_pretrained(ckpt)
        self.tokenizer.save_pretrained(ckpt)

        restored = load_sft_model(str(ckpt)).eval()
        self.assertTrue(restored.config.qbh_adapter_enabled)
        with torch.no_grad():
            actual = restored(**self.batch).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # End-to-end evaluate.main check
        sid_str = lambda i: "".join(self.index[str(i)])
        test_csv = self.tmp / "test.csv"
        pd.DataFrame([
            {"history_item_sid": repr([sid_str(0), sid_str(1)]), "item_sid": sid_str(2)},
            {"history_item_sid": repr([sid_str(4)]), "item_sid": sid_str(5)},
        ]).to_csv(test_csv, index=False)
        info = self.tmp / "info.txt"
        info.write_text("\n".join(f"{sid_str(i)}\tTitle {i}\t{i}" for i in range(8)))
        result = self.tmp / "preds.json"
        evaluate.main(
            base_model=str(ckpt), info_file=str(info),
            category="Industrial_and_Scientific", test_data_path=str(test_csv),
            result_json_data=str(result), batch_size=2, num_beams=3, max_new_tokens=8,
        )
        rows = json.loads(result.read_text())
        legal = {sid_str(i) for i in range(8)}
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(len(row["predict"]), 3)
            self.assertTrue(all(p in legal for p in row["predict"]))

    def test_zero_mean_centered_output_bridge_and_rl_prompt_extraction(self):
        # 1. Verify Output Bridge delta mean equals decoupled b_trie[0] and constrained log_softmax is invariant to b_trie!
        qa = self.model.qbh_adapter
        with torch.no_grad():
            qa.disable_output_bridge = False
            logits_on = self.model(**self.batch).logits[:, -1, :]
            qa.disable_output_bridge = True
            logits_off = self.model(**self.batch).logits[:, -1, :]
            qa.disable_output_bridge = False
            orig_bias = qa.raw_trie_bias.clone()
            qa.raw_trie_bias.zero_()
            logits_zero_bias = self.model(**self.batch).logits[:, -1, :]
            qa.raw_trie_bias.copy_(orig_bias)
        delta_l0 = (logits_on - logits_off)[:, qa.l0_token_ids]
        expected_bias = (10.0 * torch.tanh(qa.raw_trie_bias[0].float())).expand(2)
        torch.testing.assert_close(delta_l0.mean(dim=-1), expected_bias, rtol=1e-4, atol=1e-4)
        # Constrained log_softmax over legal children must be strictly invariant to trie_bias!
        torch.testing.assert_close(
            torch.log_softmax(logits_on[:, qa.l0_token_ids], dim=-1),
            torch.log_softmax(logits_zero_bias[:, qa.l0_token_ids], dim=-1),
            rtol=1e-5, atol=1e-5,
        )

        # 2. Verify extract_history_from_prompt_ids matches HistoryDataCollator & logits_to_keep parity for GRPO!
        extracted = qa.extract_history_from_prompt_ids(self.batch["input_ids"], self.batch["attention_mask"])
        ans = torch.tensor([self.sid(1) + [1], self.sid(5) + [1]], dtype=torch.long)
        full_ids = torch.cat([self.batch["input_ids"], ans], dim=1)
        full_mask = torch.cat([self.batch["attention_mask"], torch.ones_like(ans)], dim=1)
        with torch.no_grad():
            full_logits = self.model(**(self.batch | {"input_ids": full_ids, "attention_mask": full_mask})).logits[:, -5:, :]
            rl_logits = self.model(input_ids=full_ids, attention_mask=full_mask, logits_to_keep=5, **extracted).logits
        torch.testing.assert_close(rl_logits, full_logits, rtol=1e-5, atol=1e-5)

    def test_ssr_reward_std_floor_prevents_miss_group_noise_amplification(self):
        # Simulate one hit group (high std) and one miss group (tiny semantic std)
        rewards = torch.tensor([
            1.35, 0.15, 0.05, 0.0,   # hit group: std ~ 0.63 > floor=0.15
            0.04, 0.02, 0.00, 0.00,  # miss group: std ~ 0.019 << floor=0.15
        ], dtype=torch.float32)
        grouped = rewards.view(2, 4)
        mean = grouped.mean(dim=1, keepdim=True)
        std = grouped.std(dim=1, keepdim=True)
        adv_raw = ((grouped - mean) / (std + 1e-4)).view(-1)
        adv_floored = ((grouped - mean) / (torch.clamp(std, min=0.15) + 1e-4)).view(-1)
        # Hit group must be identical; miss group peak advantage must be dampened cleanly
        torch.testing.assert_close(adv_floored[:4], adv_raw[:4], rtol=1e-5, atol=1e-5)
        self.assertGreater(adv_raw[4].item(), 1.0)
        self.assertLess(adv_floored[4].item(), 0.25)
        self.assertGreater(adv_floored[4].item(), 0.05)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
