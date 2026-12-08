import npu_support
import os
import sys
from typing import List
import numpy as np 
import fire
import torch
import transformers
from datasets import load_dataset, concatenate_datasets
from transformers import EarlyStoppingCallback, AutoConfig
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
from dataclasses import dataclass
import torch.nn as nn
import math
import warnings
from functools import partial
import numpy as np 
import fire
import transformers
from torch.optim.lr_scheduler import LambdaLR
import json
import torch.nn as nn
# 原版训练仍可使用 AutoModelForCausalLM；开启历史适配器时使用下面的 Qwen2 子类。
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2ForCausalLM
# 让自定义 Qwen 的输出格式保持与 Transformers 标准因果语言模型一致。
from transformers.modeling_outputs import CausalLMOutputWithPast
from data import D3Dataset, SFTData, SidSFTDataset, SidItemFeatDataset, FusionSeqRecDataset, PreferenceSFTDataset, UserPreference2sidSFTDataset, TitleHistory2SidSFTDataset
import random
from datasets import Dataset as HFDataset
from torch.utils.data import ConcatDataset
from trie_loss import SIDTrieLoss
from qbh_adapter import QBHAdapter, build_qbh_catalog_tensors, default_emb_path_from_index


class HistoryAdapter(nn.Module):
    """
    CHiHA (Contextual Hierarchical History Adapter, v2).

    Upgrades v1 HistoryAdapter to solve the 4 empirically diagnosed pathologies:
    1. Contextual item-span pooling from Qwen's last_hidden_state (learned level weights
       over each SID's hierarchical tokens <a, b, c>), replacing Layer-0 static embeddings.
    2. Dual RMSNorm alignment on both query and item states (eliminating 250-500x scale
       mismatch, BF16 residual underflow, gate saturation, and 3B gradient spikes).
    3. Multi-head cross-attention with explicit per-head recency bias + recency embeddings
       and coarse-to-fine generation-step embeddings (distinguishing <a> / <b> / <c>).
    4. Scale-invariant non-dead gated residual:
       residual = tanh(alpha) * hidden_rms * RMSNorm(out(gated_context))
       Initialized with alpha=0 so step-0 strictly matches original Qwen while giving
       immediate O(1) gradients to alpha and scale-invariant residual norms across 0.5B-7B.
    """

    def __init__(
        self,
        hidden_size,
        rank=128,
        num_heads=4,
        max_items=32,
        max_steps=8,
        max_sid_tokens=4,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("history_rank must be positive")
        # Ensure num_heads divides rank cleanly (supports tiny ranks in CPU unit tests).
        num_heads = max(1, min(int(num_heads), int(rank)))
        while rank % num_heads != 0:
            num_heads -= 1

        self.hidden_size = hidden_size
        self.rank = rank
        self.num_heads = num_heads
        self.head_dim = rank // num_heads
        self.max_items = max_items
        self.max_steps = max_steps
        self.max_sid_tokens = max_sid_tokens

        # Learned level weights for pooling hierarchical SID tokens [<a>, <b>, <c>, ...].
        self.level_logits = nn.Parameter(torch.zeros(max_sid_tokens))

        # Pre-norm alignment eliminates hidden vs item scale mismatch across all model sizes.
        self.query_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.item_norm = nn.RMSNorm(hidden_size, eps=1e-6)

        self.query = nn.Linear(hidden_size, rank, bias=False)
        self.key = nn.Linear(hidden_size, rank, bias=False)
        self.value = nn.Linear(hidden_size, rank, bias=False)

        # Explicit recency encoding (reverse distance from prediction step: 0 = most recent)
        # and coarse-to-fine generation-step conditioning (0=<a>, 1=<b>, 2=<c>, ...).
        self.recency_emb = nn.Embedding(max_items, rank)
        self.recency_bias = nn.Parameter(torch.zeros(num_heads, max_items))
        self.step_emb = nn.Embedding(max_steps, rank)

        # Per-head dynamic gate on scale-aligned [q_norm, ctx_norm].
        self.q_head_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.ctx_head_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.gate = nn.Linear(2 * rank, num_heads)

        self.out = nn.Linear(rank, hidden_size, bias=False)
        self.out_norm = nn.RMSNorm(hidden_size, eps=1e-6)

        # Per-channel scale-invariant residual strength; alpha=0 guarantees exact identity
        # at initialization while receiving immediate O(1) gradients on step 0.
        self.alpha = nn.Parameter(torch.zeros(hidden_size))
        self._reset_special_parameters()

    def _reset_special_parameters(self):
        nn.init.zeros_(self.level_logits)
        nn.init.zeros_(self.recency_bias)
        nn.init.zeros_(self.alpha)
        nn.init.normal_(self.recency_emb.weight, std=0.02)
        nn.init.normal_(self.step_emb.weight, std=0.02)

    def pool_item_spans(self, hidden_states, item_positions, token_mask):
        """Pool contextualized hidden_states over each historical SID's token span."""
        B, L, D = hidden_states.shape
        _, M, T = item_positions.shape
        pos = item_positions.to(hidden_states.device).clamp(0, L - 1)
        tmask = token_mask.to(hidden_states.device, dtype=torch.bool)
        flat_pos = pos.reshape(B, M * T).unsqueeze(-1).expand(-1, -1, D)
        tok_states = torch.gather(hidden_states, dim=1, index=flat_pos).view(B, M, T, D)

        # Level-weighted pooling across the T tokens of each SID.
        if T <= self.max_sid_tokens:
            logits = self.level_logits[:T]
        else:
            pad = self.level_logits.new_zeros(T - self.max_sid_tokens)
            logits = torch.cat((self.level_logits, pad), dim=0)
        logits = logits.view(1, 1, T).expand(B, M, T).float()
        logits = logits.masked_fill(~tmask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1) * tmask
        item_states = (tok_states.float() * weights.unsqueeze(-1)).sum(dim=-2).to(hidden_states.dtype)
        item_mask = tmask.any(dim=-1)
        return item_states, item_mask

    def forward(self, hidden_states, history_states, history_mask, query_mask, step_offsets):
        # hidden_states: [B, L, D], history_states: [B, M, D]
        # history_mask: [B, M], query_mask: [B, L], step_offsets: [B, L]
        B, L, D = hidden_states.shape
        M = history_states.shape[1]
        H, hd = self.num_heads, self.head_dim

        history_states = history_states.masked_fill(~history_mask.unsqueeze(-1), 0)
        h_norm = self.query_norm(hidden_states)
        item_norm = self.item_norm(history_states).masked_fill(~history_mask.unsqueeze(-1), 0)

        # Compute reverse recency index per item: most recent valid item has recency=0.
        item_counts = history_mask.sum(dim=-1, keepdim=True)  # [B, 1]
        item_idx = torch.arange(M, device=hidden_states.device).unsqueeze(0)  # [1, M]
        recency_idx = (item_counts - 1 - item_idx).clamp(0, self.max_items - 1)  # [B, M]
        rec_e = self.recency_emb(recency_idx).to(h_norm.dtype)

        step_idx = step_offsets.to(hidden_states.device).clamp(0, self.max_steps - 1)  # [B, L]
        step_e = self.step_emb(step_idx).to(h_norm.dtype)

        q = (self.query(h_norm) + step_e).view(B, L, H, hd).transpose(1, 2)        # [B, H, L, hd]
        k = (self.key(item_norm) + rec_e).view(B, M, H, hd).transpose(1, 2)        # [B, H, M, hd]
        v = (self.value(item_norm) + rec_e).view(B, M, H, hd).transpose(1, 2)      # [B, H, M, hd]

        # Multi-head scaled dot-product attention with per-head recency bias.
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(hd)  # [B, H, L, M]
        # rec_bias: [B, H, 1, M]
        rec_b = self.recency_bias[:, recency_idx].permute(1, 0, 2).unsqueeze(2).float()
        scores = scores + rec_b
        scores = scores.masked_fill(~history_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * history_mask[:, None, None, :]
        context = torch.matmul(weights.to(v.dtype), v)  # [B, H, L, hd]

        # Scale-aligned per-head gating prevents sigmoid saturation across all model sizes.
        q_g = self.q_head_norm(q).transpose(1, 2).reshape(B, L, self.rank)
        c_g = self.ctx_head_norm(context).transpose(1, 2).reshape(B, L, self.rank)
        gate = torch.sigmoid(self.gate(torch.cat((q_g, c_g), dim=-1)))  # [B, L, H]

        gated_ctx = (context.transpose(1, 2) * gate.unsqueeze(-1)).reshape(B, L, self.rank)
        out_dir = self.out_norm(self.out(gated_ctx))  # O(1) RMS

        # Scale-invariant residual proportional to current hidden RMS.
        hidden_rms = hidden_states.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().detach()
        residual = (torch.tanh(self.alpha).float() * hidden_rms * out_dir.float()).to(hidden_states.dtype)

        active = query_mask & history_mask.any(dim=-1, keepdim=True)
        return hidden_states + residual.masked_fill(~active.unsqueeze(-1), 0)


def _attach_history_cache(cache, item_states, item_mask):
    """Attach contextual item states to a Transformers Cache and hook beam selection."""
    cache._chiha_item_states = item_states
    cache._chiha_item_mask = item_mask
    if not getattr(cache, "_chiha_hooked", False):
        orig_select = cache.batch_select_indices
        orig_repeat = cache.batch_repeat_interleave

        def _select(indices):
            orig_select(indices)
            if getattr(cache, "_chiha_item_states", None) is not None:
                idx = indices.to(cache._chiha_item_states.device)
                cache._chiha_item_states = cache._chiha_item_states.index_select(0, idx)
                cache._chiha_item_mask = cache._chiha_item_mask.index_select(0, idx)

        def _repeat(repeats):
            orig_repeat(repeats)
            if getattr(cache, "_chiha_item_states", None) is not None:
                cache._chiha_item_states = cache._chiha_item_states.repeat_interleave(repeats, dim=0)
                cache._chiha_item_mask = cache._chiha_item_mask.repeat_interleave(repeats, dim=0)

        cache.batch_select_indices = _select
        cache.batch_repeat_interleave = _repeat
        cache._chiha_hooked = True


class HistoryQwen2ForCausalLM(Qwen2ForCausalLM):
    """在 Qwen2/Qwen2.5 上挂接 CHiHA (HistoryAdapter v2) 的模型类。"""

    def __init__(self, config):
        config.history_adapter_enabled = True
        config.history_adapter_version = getattr(config, "history_adapter_version", 2)
        config.history_rank = getattr(config, "history_rank", 128)
        config.history_num_heads = getattr(config, "history_num_heads", 4)
        super().__init__(config)
        self.history_adapter = HistoryAdapter(
            config.hidden_size,
            rank=config.history_rank,
            num_heads=config.history_num_heads,
        )
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HistoryAdapter):
            module._reset_special_parameters()

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
        cache_position=None, logits_to_keep=0, history_item_ids=None,
        history_item_positions=None, history_token_mask=None,
        history_response_start=None, return_dict=None, **kwargs,
    ):
        if any(x is None for x in (history_token_mask, history_response_start)) or (
            history_item_positions is None and history_item_ids is None
        ):
            raise ValueError("History model requires history tensors; use HistoryDataCollator")

        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0

        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache, cache_position=cache_position, return_dict=True, **kwargs,
        )
        hidden = outputs.last_hidden_state

        # Contextual item-span pooling on full forward / prefill; reuse cached spans on decode steps.
        if past_length == 0:
            if history_item_positions is not None:
                item_states, item_mask = self.history_adapter.pool_item_spans(
                    hidden, history_item_positions, history_token_mask,
                )
            else:
                # Fallback if legacy tensors without positions are passed directly.
                embedding = self.get_input_embeddings()
                item_ids = history_item_ids.to(embedding.weight.device)
                tmask = history_token_mask.to(embedding.weight.device, dtype=torch.bool)
                item_states = embedding(item_ids).masked_fill(~tmask.unsqueeze(-1), 0)
                item_states = item_states.sum(dim=-2) / tmask.sum(dim=-1, keepdim=True).clamp_min(1)
                item_states = item_states.to(device=hidden.device, dtype=hidden.dtype)
                item_mask = tmask.any(dim=-1).to(hidden.device)
            if outputs.past_key_values is not None:
                _attach_history_cache(outputs.past_key_values, item_states, item_mask)
        else:
            item_states = getattr(past_key_values, "_chiha_item_states", None)
            item_mask = getattr(past_key_values, "_chiha_item_mask", None)
            if item_states is None or item_mask is None:
                raise ValueError("Cached decoding requires prefill through HistoryQwen2ForCausalLM")
            if item_states.shape[0] != hidden.shape[0] and hidden.shape[0] % item_states.shape[0] == 0:
                repeats = hidden.shape[0] // item_states.shape[0]
                item_states = item_states.repeat_interleave(repeats, dim=0)
                item_mask = item_mask.repeat_interleave(repeats, dim=0)
                past_key_values._chiha_item_states = item_states
                past_key_values._chiha_item_mask = item_mask

        if cache_position is None:
            positions = torch.arange(past_length, past_length + hidden.shape[1], device=hidden.device)
        else:
            positions = cache_position.to(hidden.device)
        starts = history_response_start.to(hidden.device).unsqueeze(1)
        step_offsets = positions.unsqueeze(0) - starts
        query_mask = step_offsets >= 0
        hidden = self.history_adapter(hidden, item_states, item_mask, query_mask, step_offsets)

        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden[:, indices, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        result = CausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )
        if return_dict is False or (return_dict is None and not self.config.use_return_dict):
            return result.to_tuple()
        return result


def _attach_qbh_cache(cache, item_embs, item_mask, last_tok):
    """Attach QBH prefill state to a Transformers Cache and hook beam selection."""
    cache._qbh_item_embs = item_embs
    cache._qbh_item_mask = item_mask
    cache._qbh_last_tok = last_tok
    if not getattr(cache, "_qbh_hooked", False):
        orig_select = cache.batch_select_indices
        orig_repeat = cache.batch_repeat_interleave
        orig_reorder = getattr(cache, "reorder_cache", None)

        def _reorder_state(indices):
            if getattr(cache, "_qbh_item_embs", None) is not None:
                idx = indices.to(cache._qbh_item_embs.device)
                cache._qbh_item_embs = cache._qbh_item_embs.index_select(0, idx)
                cache._qbh_item_mask = cache._qbh_item_mask.index_select(0, idx)
                cache._qbh_last_tok = cache._qbh_last_tok.index_select(0, indices.to(cache._qbh_last_tok.device))

        def _select(indices):
            orig_select(indices)
            _reorder_state(indices)

        def _reorder(beam_idx):
            orig_reorder(beam_idx)
            _reorder_state(beam_idx)

        def _repeat(repeats):
            orig_repeat(repeats)
            if getattr(cache, "_qbh_item_embs", None) is not None:
                cache._qbh_item_embs = cache._qbh_item_embs.repeat_interleave(repeats, dim=0)
                cache._qbh_item_mask = cache._qbh_item_mask.repeat_interleave(repeats, dim=0)
                cache._qbh_last_tok = cache._qbh_last_tok.repeat_interleave(repeats, dim=0)

        cache.batch_select_indices = _select
        cache.batch_repeat_interleave = _repeat
        if orig_reorder is not None:
            cache.reorder_cache = _reorder
        cache._qbh_hooked = True


class QBHQwen2ForCausalLM(Qwen2ForCausalLM):
    """Qwen2/Qwen2.5 with Quantization-Bridge History-Aware (QBH) Input & Output Modules."""

    def __init__(self, config):
        config.history_adapter_enabled = True
        config.qbh_adapter_enabled = True
        config.qbh_emb_dim = getattr(config, "qbh_emb_dim", 2560)
        config.qbh_rank = getattr(config, "qbh_rank", 128)
        config.qbh_num_heads = getattr(config, "qbh_num_heads", 4)
        config.qbh_input_bridge = getattr(config, "qbh_input_bridge", True)
        config.qbh_output_bridge = getattr(config, "qbh_output_bridge", True)
        config.qbh_whitening = getattr(config, "qbh_whitening", False)
        config.qbh_center_logits = getattr(config, "qbh_center_logits", False)
        config.qbh_catalog_shapes = getattr(config, "qbh_catalog_shapes", {})
        super().__init__(config)
        self.qbh_adapter = QBHAdapter(
            hidden_size=config.hidden_size,
            emb_dim=config.qbh_emb_dim,
            rank=config.qbh_rank,
            num_heads=config.qbh_num_heads,
            input_bridge=config.qbh_input_bridge,
            output_bridge=config.qbh_output_bridge,
            center_logits=config.qbh_center_logits,
            catalog_shapes=config.qbh_catalog_shapes,
        )
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, QBHAdapter):
            module._reset_special_parameters()

    def load_qbh_catalog(self, sid_index_path: str, emb_path: str, tokenizer, whitening: bool = None):
        use_whitening = self.config.qbh_whitening if whitening is None else bool(whitening)
        tensors = build_qbh_catalog_tensors(sid_index_path, emb_path, tokenizer, whitening=use_whitening)
        shapes = self.qbh_adapter.load_catalog_tensors(tensors)
        self.config.qbh_catalog_shapes = shapes
        self.config.qbh_emb_dim = int(tensors["item_embs"].shape[1])

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
        cache_position=None, logits_to_keep=0, history_item_ids=None,
        history_item_positions=None, history_token_mask=None,
        history_response_start=None, return_dict=None, **kwargs,
    ):
        if any(x is None for x in (history_item_ids, history_token_mask, history_response_start)):
            raise ValueError("QBH model requires history tensors; use HistoryDataCollator")

        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0

        if past_length == 0:
            item_embs, valid_mask = self.qbh_adapter.lookup_history_item_embs(
                history_item_ids, history_token_mask,
            )
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            if history_item_positions is not None:
                inputs_embeds = self.qbh_adapter.inject_input_embeddings(
                    inputs_embeds, item_embs, valid_mask, history_item_positions, history_token_mask,
                )
            # Track token IDs at each position and previous position for Level-1/2 prefix lookup.
            tok_at_pos = input_ids
            pad_col = torch.full((input_ids.shape[0], 1), -1, device=input_ids.device, dtype=input_ids.dtype)
            prev_tok_at_pos = torch.cat((pad_col, input_ids[:, :-1]), dim=1)
        else:
            item_embs = getattr(past_key_values, "_qbh_item_embs", None)
            valid_mask = getattr(past_key_values, "_qbh_item_mask", None)
            last_tok = getattr(past_key_values, "_qbh_last_tok", None)
            if item_embs is None or valid_mask is None or last_tok is None:
                raise ValueError("Cached decoding requires prefill through QBHQwen2ForCausalLM")
            if item_embs.shape[0] != input_ids.shape[0] and input_ids.shape[0] % item_embs.shape[0] == 0:
                repeats = input_ids.shape[0] // item_embs.shape[0]
                item_embs = item_embs.repeat_interleave(repeats, dim=0)
                valid_mask = valid_mask.repeat_interleave(repeats, dim=0)
                last_tok = last_tok.repeat_interleave(repeats, dim=0)
                past_key_values._qbh_item_embs = item_embs
                past_key_values._qbh_item_mask = valid_mask
                past_key_values._qbh_last_tok = last_tok
            tok_at_pos = input_ids
            if input_ids.shape[1] == 1:
                prev_tok_at_pos = last_tok.to(input_ids.device)
            else:
                prev_tok_at_pos = torch.cat((last_tok.to(input_ids.device), input_ids[:, :-1]), dim=1)

        outputs = self.model(
            input_ids=None if inputs_embeds is not None else input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            return_dict=True,
            **kwargs,
        )
        hidden = outputs.last_hidden_state

        if outputs.past_key_values is not None and input_ids is not None:
            _attach_qbh_cache(outputs.past_key_values, item_embs, valid_mask, input_ids[:, -1:])

        if cache_position is None:
            positions = torch.arange(past_length, past_length + hidden.shape[1], device=hidden.device)
        else:
            positions = cache_position.to(hidden.device)
        starts = history_response_start.to(hidden.device).unsqueeze(1)
        step_offsets = positions.unsqueeze(0) - starts

        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden_out = hidden[:, indices, :]
        logits = self.lm_head(hidden_out)
        logits = self.qbh_adapter.apply_output_logit_bridge(
            logits=logits,
            hidden=hidden_out,
            history_item_embs=item_embs,
            history_valid_mask=valid_mask,
            step_offsets=step_offsets[:, indices],
            tok_at_pos=tok_at_pos[:, indices],
            prev_tok_at_pos=prev_tok_at_pos[:, indices],
        )

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
            # Keep every QBH parameter touched under DDP find_unused_parameters=False.
            loss = loss + 0.0 * sum(p.sum() for p in self.qbh_adapter.parameters() if p.requires_grad)
        result = CausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )
        if return_dict is False or (return_dict is None and not self.config.use_return_dict):
            return result.to_tuple()
        return result


def load_sft_model(
    base_model,
    history_adapter=None,
    history_rank=128,
    history_num_heads=4,
    qbh_adapter=None,
    qbh_emb_dim=2560,
    qbh_input_bridge=True,
    qbh_output_bridge=True,
    qbh_whitening=True,
    qbh_center_logits=True,
    train_from_scratch=False,
    **kwargs,
):
    """训练和评测共用的模型加载器，负责区分基线、CHiHA 与 QBH checkpoint。"""
    use_cache = kwargs.pop("use_cache", None)
    config = AutoConfig.from_pretrained(base_model)
    if use_cache is not None:
        config.use_cache = use_cache

    saved_qbh = getattr(config, "qbh_adapter_enabled", False)
    saved_history = getattr(config, "history_adapter_enabled", False)

    if saved_qbh and qbh_adapter is False:
        raise ValueError("This checkpoint contains a QBH adapter; do not load it without QBH")
    use_qbh = saved_qbh if qbh_adapter is None else qbh_adapter

    if use_qbh:
        if config.model_type != "qwen2":
            raise ValueError("QBH adapter currently supports Qwen2/Qwen2.5 only")
        config.history_adapter_enabled = True
        config.qbh_adapter_enabled = True
        if not saved_qbh:
            config.qbh_emb_dim = qbh_emb_dim
            config.qbh_rank = history_rank
            config.qbh_num_heads = history_num_heads
            config.qbh_input_bridge = qbh_input_bridge
            config.qbh_output_bridge = qbh_output_bridge
            config.qbh_whitening = qbh_whitening
            config.qbh_center_logits = qbh_center_logits
        if train_from_scratch:
            return QBHQwen2ForCausalLM(config)
        if saved_qbh:
            model, loading_info = QBHQwen2ForCausalLM.from_pretrained(
                base_model, config=config, output_loading_info=True, **kwargs,
            )
            if any(key.startswith("qbh_adapter.") for key in loading_info["missing_keys"]):
                raise ValueError("Checkpoint is missing trained QBH adapter weights")
            return model
        with torch.random.fork_rng(devices=[]):
            return QBHQwen2ForCausalLM.from_pretrained(base_model, config=config, **kwargs)

    if saved_history and history_adapter is False:
        raise ValueError("This checkpoint contains a history adapter; do not load it as a baseline")
    enabled = saved_history if history_adapter is None else history_adapter
    if enabled:
        if config.model_type != "qwen2":
            raise ValueError("History adapter currently supports Qwen2/Qwen2.5 only")
        config.history_adapter_enabled = True
        if not saved_history:
            config.history_adapter_version = 2
            config.history_rank = history_rank
            config.history_num_heads = history_num_heads
        model_class = HistoryQwen2ForCausalLM
    else:
        model_class = AutoModelForCausalLM
    if train_from_scratch:
        if model_class is AutoModelForCausalLM:
            return model_class.from_config(config)
        return model_class(config)
    if saved_history:
        model, loading_info = model_class.from_pretrained(
            base_model, config=config, output_loading_info=True, **kwargs,
        )
        if any(key.startswith("history_adapter.") for key in loading_info["missing_keys"]):
            raise ValueError("Checkpoint is missing trained history-adapter weights")
        return model
    if enabled:
        with torch.random.fork_rng(devices=[]):
            return model_class.from_pretrained(base_model, config=config, **kwargs)
    return model_class.from_pretrained(base_model, config=config, **kwargs)


class HistoryDataCollator:
    """把不同长度文本和不同数量的历史商品 span 补齐为一个 batch。"""

    def __init__(self, tokenizer, pad_to_multiple_of=8):
        self.tokenizer = tokenizer
        self.text_collator = transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=pad_to_multiple_of, return_tensors="pt", padding=True,
        )

    @staticmethod
    def _infer_positions(input_ids, histories, response_start):
        prompt = input_ids[:response_start + 1]
        positions, cursor = [], 0
        for sid_ids in histories:
            if not sid_ids:
                positions.append([])
                continue
            found = None
            for start in range(cursor, len(prompt) - len(sid_ids) + 1):
                if prompt[start:start + len(sid_ids)] == sid_ids:
                    found = list(range(start, start + len(sid_ids)))
                    cursor = start + len(sid_ids)
                    break
            positions.append(found if found is not None else [])
        return positions

    def __call__(self, features):
        text_features, histories, all_positions, starts, lengths = [], [], [], [], []
        for feature in features:
            feature = dict(feature)
            hist_ids = feature.pop("history_item_ids")
            start = feature.pop("history_response_start")
            hist_pos = feature.pop("history_item_positions", None)
            if hist_pos is None:
                hist_pos = self._infer_positions(feature["input_ids"], hist_ids, start)
            histories.append(hist_ids)
            all_positions.append(hist_pos)
            starts.append(start)
            lengths.append(len(feature["input_ids"]))
            text_features.append(feature)
        batch = self.text_collator(text_features)
        batch = {key: value for key, value in batch.items() if value is not None}
        batch_size, width = batch["input_ids"].shape

        max_items = max(1, max(map(len, histories)))
        max_tokens = max(1, max((len(item) for history in histories for item in history), default=0))
        item_ids = torch.full((batch_size, max_items, max_tokens), self.tokenizer.pad_token_id, dtype=torch.long)
        item_positions = torch.zeros((batch_size, max_items, max_tokens), dtype=torch.long)
        token_mask = torch.zeros_like(item_ids, dtype=torch.bool)

        for row, (history, positions, length) in enumerate(zip(histories, all_positions, lengths)):
            pad_shift = (width - length) if self.tokenizer.padding_side == "left" else 0
            for col, (tokens, pos_list) in enumerate(zip(history, positions)):
                if not tokens or len(pos_list) != len(tokens):
                    continue
                item_ids[row, col, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
                item_positions[row, col, :len(pos_list)] = torch.tensor(
                    [p + pad_shift for p in pos_list], dtype=torch.long
                )
                token_mask[row, col, :len(tokens)] = True

        batch["history_item_ids"] = item_ids
        batch["history_item_positions"] = item_positions
        batch["history_token_mask"] = token_mask
        batch["history_response_start"] = torch.tensor([
            start + (width - length if self.tokenizer.padding_side == "left" else 0)
            for start, length in zip(starts, lengths)
        ], dtype=torch.long)
        return batch


class TrieAwareTrainer(transformers.Trainer):
    """Trainer subclass adding optional prefix-trie sibling loss on SID targets."""

    def __init__(self, *args, trie_loss_fn=None, trie_loss_weight=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.trie_loss_fn = trie_loss_fn
        self.trie_loss_weight = float(trie_loss_weight)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        if self.trie_loss_fn is not None and self.trie_loss_weight > 0.0 and labels is not None:
            trie_loss = self.trie_loss_fn(outputs.logits, labels)
            if model.training and self.model_accepts_loss_kwargs and num_items_in_batch is not None:
                trie_loss = trie_loss / self.args.gradient_accumulation_steps
            loss = loss + self.trie_loss_weight * trie_loss.to(loss.dtype)
        return (loss, outputs) if return_outputs else loss


class TokenExtender:
    def __init__(self, data_path, dataset, index_file=".index.json"):
        self.data_path = data_path
        self.dataset = dataset
        self.index_file = index_file
        self.indices = None
        self.new_tokens = None
        
    def _load_data(self):
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)
    
    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens
            
        if self.indices is None:
            self._load_data()
        
        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        self.new_tokens = sorted(list(self.new_tokens))
        
        return self.new_tokens


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _get_cosine_schedule_with_warmup_lr_lambda(
    current_step, *, num_warmup_steps, num_training_steps, num_cycles
):
    if current_step < num_warmup_steps:
        return max(0.1, float(current_step) / float(max(1, num_warmup_steps)))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

def get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps, num_cycles: float = 0.5, last_epoch: int = -1
):

    lr_lambda = partial(
        _get_cosine_schedule_with_warmup_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)



def train(
    # model/data params
    base_model: str = "",  # the only required argument
    train_file: str="",
    eval_file: str="",
    output_dir: str = "",
    sample: int = -1,
    seed: int = 42,
    
    # training hyperparams
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 10,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    # llm hyperparams
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    freeze_LLM: bool = False,  # freeze LLM parameters, only train new token embeddings
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    category: str="",
    train_from_scratch: bool = False,
    sid_index_path: str = "",
    item_meta_path: str = "",
    # False：完全使用原版 MiniOneRec；True：加载带 CHiHA (HistoryAdapter v2) 的 Qwen 子类。
    history_adapter: bool = False,
    # QBH-SFT（Quantization-Bridge History-Aware SFT）开关与配置。
    qbh_adapter: bool = False,
    qbh_emb_path: str = "",
    qbh_input_bridge: bool = True,
    qbh_output_bridge: bool = True,
    qbh_whitening: bool = True,
    qbh_center_logits: bool = True,
    # 历史注意力的总低秩维度与多头数。
    history_rank: int = 128,
    history_num_heads: int = 4,
    # 前缀树对齐的层级兄弟对比损失权重（0 表示关闭）。
    trie_loss_weight: float = 0.0,
    trie_label_smoothing: float = 0.0,
    # 日志平台。sft.sh 默认传 none，避免训练时要求登录 WandB。
    report_to: str = "none",
):
    set_seed(seed)
    os.environ['WANDB_PROJECT'] = wandb_project
    category_dict = {"Industrial_and_Scientific": "industrial and scientific items", "Office_Products": "office products", "Toys_and_Games": "toys and games", "Sports": "sports and outdoors", "Books": "books"}
    print(category)
    category = category_dict[category]
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='decapoda-research/llama-7b-hf'"
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # 有效全局 batch = 每卡 micro_batch_size × GPU 进程数 × 梯度累积步数。
    # 这里先检查它能整除，避免配置错误导致不同 GPU 的训练量不一致。
    if world_size <= 0 or micro_batch_size <= 0 or batch_size <= 0 or batch_size % (micro_batch_size * world_size):
        raise ValueError("batch_size must be divisible by micro_batch_size * GPU process count")
    gradient_accumulation_steps = batch_size // micro_batch_size
    device_map = "auto"
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    use_history_features = bool(history_adapter or qbh_adapter)
    resolved_emb_path = qbh_emb_path or (default_emb_path_from_index(sid_index_path) if qbh_adapter else "")
    qbh_emb_dim = 2560
    if qbh_adapter:
        if not resolved_emb_path or not os.path.exists(resolved_emb_path):
            raise ValueError(f"QBH adapter requires item embeddings (.npy); got {resolved_emb_path!r}")
        import numpy as _np
        qbh_emb_dim = int(_np.load(resolved_emb_path, mmap_mode="r").shape[1])

    # 统一通过加载器选择“原版 Qwen”、“CHiHA”或“QBH”，训练和评测使用同一规则。
    model = load_sft_model(
        base_model,
        history_adapter=history_adapter,
        history_rank=history_rank,
        history_num_heads=history_num_heads,
        qbh_adapter=qbh_adapter,
        qbh_emb_dim=qbh_emb_dim,
        qbh_input_bridge=qbh_input_bridge,
        qbh_output_bridge=qbh_output_bridge,
        qbh_whitening=qbh_whitening,
        qbh_center_logits=qbh_center_logits,
        train_from_scratch=train_from_scratch,
        torch_dtype=torch.bfloat16,
    )
    if train_from_scratch:
        print("Training from scratch!")
        
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    original_vocab_size = len(tokenizer)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    
    # 即使索引文件不存在或没有新增 SID，也先定义为空列表，避免后面的冻结逻辑引用未定义变量。
    new_tokens = []
    if sid_index_path and os.path.exists(sid_index_path):
        print(f"Loading index from {sid_index_path}")
        token_extender = TokenExtender(
            data_path=os.path.dirname(sid_index_path),
            dataset=os.path.basename(sid_index_path).split('.')[0]
        )
        new_tokens = token_extender.get_new_tokens()
        if new_tokens:
            print(f"Adding {len(new_tokens)} new tokens to tokenizer")
            tokenizer.add_tokens(new_tokens)
            model.resize_token_embeddings(len(tokenizer))

    # Freeze LLM parameters if required
    if freeze_LLM:
        print("Freezing LLM parameters, only training new token embeddings")
        for param in model.parameters():
            param.requires_grad = False

        if sid_index_path and os.path.exists(sid_index_path) and new_tokens:
            embedding_layer = model.get_input_embeddings()
            if embedding_layer.weight.shape[0] > original_vocab_size:
                embedding_layer.weight.requires_grad = True

                def mask_grad(grad):
                    # grad shape: [vocab_size, hidden_dim]
                    grad[:original_vocab_size].zero_()
                    return grad
                
                embedding_layer.weight.register_hook(mask_grad)

                print(f"Unfrozen {len(new_tokens)} new token embeddings "
                    f"(indices {original_vocab_size} to {len(tokenizer)-1})")

        else:
            print("Warning: freeze_LLM=True but no new tokens added. All parameters are frozen!")

        # Print the number of trainable parameters (it will still report the size of the entire embedding matrix, but only the newly added rows will have non-zero gradients).
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params     = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters (with grad-mask): {trainable_params:,} / "
            f"{total_params:,} ({100*trainable_params/total_params:.2f}%)")
        
    if qbh_adapter:
        if not (sid_index_path and os.path.exists(sid_index_path)):
            raise ValueError("QBH adapter requires a valid sid_index_path")
        model.load_qbh_catalog(sid_index_path, resolved_emb_path, tokenizer)
        print(f"Loaded QBH catalog from {resolved_emb_path}: shapes={model.config.qbh_catalog_shapes}")
        # Under plain DDP (adamw_torch without FP32 master weights), keep QBH's small
        # trainable parameters in FP32 to prevent BF16 ULP rounding of scalar/vector updates.
        # Under DeepSpeed ZeRO-2, DeepSpeed requires uniform bf16 parameter dtypes and
        # automatically maintains FP32 master weights for every parameter.
        use_deepspeed = os.environ.get("ACCELERATE_USE_DEEPSPEED", "").lower() == "true"
        for parameter in model.qbh_adapter.parameters():
            if not use_deepspeed:
                parameter.data = parameter.data.float()
            parameter.requires_grad = True
    elif history_adapter:
        # 若用户选择 freeze_LLM=True，这里仍让新增历史模块保持可训练；当前 sft.sh 默认
        # freeze_LLM=False，所以实际训练的是 Qwen 全部参数加上历史模块。
        for parameter in model.history_adapter.parameters():
            parameter.requires_grad = True

    train_datasets = []
    # train_data1 = SFTData(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category)
    # 三类训练任务都接收同一开关：主任务和历史→标题任务有真实历史；SID↔标题任务没有历史，
    # 会得到空历史并保持原版输出。
    train_data1 = SidSFTDataset(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=use_history_features)
    train_datasets.append(train_data1)
    train_data2 = SidItemFeatDataset(item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=use_history_features)
    train_datasets.append(train_data2)
    train_data3 = FusionSeqRecDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=use_history_features)
    train_datasets.append(train_data3)
    # train_data4 = SFTData(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category)
    # train_datasets.append(train_data4)
    # train_data5 = TitleHistory2SidSFTDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category)
    # train_datasets.append(train_data5)
    train_data = ConcatDataset(train_datasets)
    # 验证集必须使用同样的数据字段，否则会出现训练和验证输入格式不一致。
    val_data = SidSFTDataset(train_file=eval_file, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=use_history_features)
    # val_data = SFTData(train_file=eval_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=20000, seed=seed, category=category)
    print("LOAD DATA FINISHED")    
    
    if resume_from_checkpoint:
        checkpoint_name = os.path.join(
            resume_from_checkpoint, "pytorch_model.bin"
        )  # Full checkpoint

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    
    sample_frac = 1
    hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
    hf_train_dataset = hf_train_dataset.shuffle(seed=42).select(range(int(sample_frac * len(hf_train_dataset))))
    hf_val_dataset = HFDataset.from_dict({k: [v[k] for v in val_data] for k in val_data[0].keys()}).shuffle(seed=seed)
    hf_val_dataset = hf_val_dataset.shuffle(seed=42)

    trie_loss_fn = None
    if trie_loss_weight > 0.0:
        if not (sid_index_path and os.path.exists(sid_index_path)):
            raise ValueError("trie_loss_weight > 0 requires a valid sid_index_path")
        trie_loss_fn = SIDTrieLoss(
            index_path=sid_index_path,
            tokenizer=tokenizer,
            label_smoothing=trie_label_smoothing,
        )
        print(f"Enabled SIDTrieLoss: weight={trie_loss_weight}, label_smoothing={trie_label_smoothing}")

    print(hf_train_dataset)
    print(hf_val_dataset)
    eval_step = 0.05
    trainer = TrieAwareTrainer(
        # deepspeed=deepspeed,
        model=model,
        train_dataset=hf_train_dataset,
        eval_dataset=hf_val_dataset,
        trie_loss_fn=trie_loss_fn,
        trie_loss_weight=trie_loss_weight,
        args=transformers.TrainingArguments(
            # deepspeed=deepspeed,
            run_name=wandb_run_name,
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=20,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            bf16=True,
            logging_steps=1,
            optim="adamw_torch",
            eval_strategy="steps",
            eval_steps=eval_step, 
            save_strategy="steps",
            save_steps=eval_step,
            output_dir=output_dir,
            save_total_limit=1,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to=report_to,
            # 开启历史模块或 QBH 时，Trainer 不能自动删掉自定义 history_* 字段；否则模型收不到它们。
            remove_unused_columns=not use_history_features,
        ),
        # 基线使用原始补齐器；改进版使用能同时补齐文本和历史商品的补齐器。
        data_collator=HistoryDataCollator(tokenizer) if use_history_features else transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks = [EarlyStoppingCallback(early_stopping_patience=3)],
        # optimizers=(optimizer, lr_scheduler) 
    )
    model.config.use_cache = False
    
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Trainer 负责多卡场景下正确保存模型、配置和权重；最终目录额外保存 tokenizer，
    # 使其可被 evaluate.py 或另一台机器直接加载。
    trainer.save_model(output_dir)
    
    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.save_model(output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output_dir)



if __name__ == "__main__":
    fire.Fire(train)
