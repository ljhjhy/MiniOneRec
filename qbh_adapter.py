"""QBH-SFT: Quantization-Bridge History-Aware SFT for Generative Recommendation.

Bridges pre-quantization continuous item semantic embeddings (already produced
by MiniOneRec Stage-1 in `*.emb-qwen-td.npy`) back into discrete SID-based LLM
SFT via two end-to-end differentiable mechanisms:

1. Input-Side Quantization Bridge (Layer-0 In-Place Semantic Injection):
   Projects each historical item's continuous embedding into Qwen's input
   embedding space (RMS-matched) and adds it in-place onto its SID token span
   before Layer 1, enabling all Transformer layers to reason over fine-grained
   pre-quantization item semantics with zero extra sequence length.

2. Output-Side Hierarchical Semantic Logit Bridge:
   Constructs exact 3-level semantic prototypes (C_0[<a>], C_1[<a,b>],
   C_2[<a,b,c>]) over the SID prefix trie from the pre-quantization item
   embeddings. At each SID decoding step t in {0, 1, 2}, computes:
     - u_hist: recency- and context-attended continuous history representation
     - u_llm : LLM-predicted continuous next-item intent vector
   and adds gated cosine-similarity logit residuals strictly onto the legal
   candidate SID children under the current prefix. Trained end-to-end with
   standard next-token cross-entropy; 100% compatible with KV-cache and
   Constrained Beam Search.
"""

import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_qbh_catalog_tensors(index_path: str, emb_path: str, tokenizer, whitening: bool = True):
    """Build catalog embedding & 3-level SID prefix-trie prototype tensors.

    When `whitening=True`, applies regularized ZCA soft-whitening (subtracting
    global catalog mean and scaling singular values by (s + eps)^-0.5) before
    L2 normalization, curing the severe anisotropy / narrow-cone collapse
    (mean pairwise cos ~0.76, L2 sibling cos ~0.95) in raw LLM item embeddings.
    """
    with open(index_path, "r") as f:
        index_data = json.load(f)
    raw_emb = np.load(emb_path).astype(np.float32)
    if whitening and raw_emb.shape[0] > 2:
        centered = raw_emb - raw_emb.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        # Regularized ZCA soft-whitening keeps the original emb_dim coordinate frame
        # while expanding pairwise cosine std across the full hypersphere.
        raw_emb = ((centered @ vt.T) / np.sqrt(s[None, :] + 1e-2)) @ vt
    raw_emb = raw_emb / (np.linalg.norm(raw_emb, axis=-1, keepdims=True) + 1e-8)
    emb_dim = raw_emb.shape[1]

    # Group item embeddings by exact 3-token SID (handles occasional RQ collisions).
    sid_to_embs = {}
    sid_token_set = set()
    for item_id_str, tokens in index_data.items():
        if len(tokens) != 3:
            continue
        item_id = int(item_id_str)
        if item_id >= len(raw_emb):
            continue
        tids = tuple(tokenizer.convert_tokens_to_ids(tok) for tok in tokens)
        if any(tid is None or tid < 0 for tid in tids):
            continue
        sid_to_embs.setdefault(tids, []).append(raw_emb[item_id])
        sid_token_set.update(tids)

    if not sid_to_embs:
        raise ValueError(f"No valid 3-token SIDs matched between {index_path} and tokenizer")

    # Sort unique SIDs deterministically -> catalog IDs 0..N_unique-1
    unique_sids = sorted(sid_to_embs.keys())
    n_unique = len(unique_sids)
    item_embs = np.zeros((n_unique, emb_dim), dtype=np.float32)
    for cid, tids in enumerate(unique_sids):
        vec = np.mean(sid_to_embs[tids], axis=0)
        item_embs[cid] = vec / (np.linalg.norm(vec) + 1e-8)

    # Compact local SID token vocabulary (e.g. 560 tokens)
    sid_token_ids = sorted(sid_token_set)
    n_sid_tok = len(sid_token_ids)
    vocab_size = len(tokenizer)
    global_to_local = torch.full((vocab_size,), -1, dtype=torch.long)
    for loc, gid in enumerate(sid_token_ids):
        if gid < vocab_size:
            global_to_local[gid] = loc

    # Level 0: unique <a_i> tokens -> prototypes C0 [n_l0, emb_dim]
    l0_embs = {}
    for cid, (t0, t1, t2) in enumerate(unique_sids):
        l0_embs.setdefault(t0, []).append(item_embs[cid])
    l0_tokens = sorted(l0_embs.keys())
    n_l0 = len(l0_tokens)
    l0_to_row = {tok: r for r, tok in enumerate(l0_tokens)}
    l0_token_ids = torch.tensor(l0_tokens, dtype=torch.long)  # global vocab IDs [n_l0]
    c0_protos = np.zeros((n_l0, emb_dim), dtype=np.float32)
    l0_local_to_row = torch.full((n_sid_tok,), -1, dtype=torch.long)
    for r, tok in enumerate(l0_tokens):
        vec = np.mean(l0_embs[tok], axis=0)
        c0_protos[r] = vec / (np.linalg.norm(vec) + 1e-8)
        l0_local_to_row[global_to_local[tok].item()] = r

    # Level 1: unique (t0, t1) -> children per l0 row
    l12_embs = {}
    l0_children = {r: set() for r in range(n_l0)}
    for cid, (t0, t1, t2) in enumerate(unique_sids):
        l12_embs.setdefault((t0, t1), []).append(item_embs[cid])
        l0_children[l0_to_row[t0]].add(t1)

    l12_pairs = sorted(l12_embs.keys())
    n_l12 = len(l12_pairs)
    l12_to_row = {pair: r for r, pair in enumerate(l12_pairs)}
    c1_protos = np.zeros((n_l12, emb_dim), dtype=np.float32)
    l12_lookup = torch.full((n_l0, n_sid_tok), -1, dtype=torch.long)
    for r, (t0, t1) in enumerate(l12_pairs):
        vec = np.mean(l12_embs[(t0, t1)], axis=0)
        c1_protos[r] = vec / (np.linalg.norm(vec) + 1e-8)
        l12_lookup[l0_to_row[t0], global_to_local[t1].item()] = r

    # Dense ragged-padded tables for Level-1 children of each l0_row:
    # l1_child_tok_ids: [n_l0, max_c1] (global vocab IDs)
    # l1_child_proto_idx: [n_l0, max_c1] (indices into c1_protos)
    # l1_child_mask: [n_l0, max_c1]
    max_c1 = max(len(v) for v in l0_children.values())
    l1_child_tok_ids = torch.zeros((n_l0, max_c1), dtype=torch.long)
    l1_child_proto_idx = torch.zeros((n_l0, max_c1), dtype=torch.long)
    l1_child_mask = torch.zeros((n_l0, max_c1), dtype=torch.bool)
    for r0 in range(n_l0):
        t0 = l0_tokens[r0]
        for j, t1 in enumerate(sorted(l0_children[r0])):
            l1_child_tok_ids[r0, j] = t1
            l1_child_proto_idx[r0, j] = l12_to_row[(t0, t1)]
            l1_child_mask[r0, j] = True

    # Dense ragged-padded tables for Level-2 children of each l12_row:
    # l2_child_tok_ids: [n_l12, max_c2] (global vocab IDs)
    # l2_child_item_idx: [n_l12, max_c2] (indices into item_embs)
    # l2_child_mask: [n_l12, max_c2]
    l12_children = {r: [] for r in range(n_l12)}
    # Fast triple lookup: from (l12_row, local_t2) -> catalog item_id
    l123_lookup = torch.full((n_l12, n_sid_tok), -1, dtype=torch.long)
    for cid, (t0, t1, t2) in enumerate(unique_sids):
        r12 = l12_to_row[(t0, t1)]
        l12_children[r12].append((t2, cid))
        l123_lookup[r12, global_to_local[t2].item()] = cid

    max_c2 = max(len(v) for v in l12_children.values())
    l2_child_tok_ids = torch.zeros((n_l12, max_c2), dtype=torch.long)
    l2_child_item_idx = torch.zeros((n_l12, max_c2), dtype=torch.long)
    l2_child_mask = torch.zeros((n_l12, max_c2), dtype=torch.bool)
    for r12, kids in l12_children.items():
        for j, (t2, cid) in enumerate(sorted(kids)):
            l2_child_tok_ids[r12, j] = t2
            l2_child_item_idx[r12, j] = cid
            l2_child_mask[r12, j] = True

    return {
        "item_embs": torch.from_numpy(item_embs).to(torch.bfloat16),       # [N_unique, emb_dim]
        "c0_protos": torch.from_numpy(c0_protos).to(torch.bfloat16),       # [n_l0, emb_dim]
        "c1_protos": torch.from_numpy(c1_protos).to(torch.bfloat16),       # [n_l12, emb_dim]
        "global_to_local": global_to_local,                                # [vocab_size]
        "l0_token_ids": l0_token_ids,                                      # [n_l0]
        "l0_local_to_row": l0_local_to_row,                                # [n_sid_tok]
        "l12_lookup": l12_lookup,                                          # [n_l0, n_sid_tok]
        "l123_lookup": l123_lookup,                                        # [n_l12, n_sid_tok]
        "l1_child_tok_ids": l1_child_tok_ids,                              # [n_l0, max_c1]
        "l1_child_proto_idx": l1_child_proto_idx,                          # [n_l0, max_c1]
        "l1_child_mask": l1_child_mask,                                    # [n_l0, max_c1]
        "l2_child_tok_ids": l2_child_tok_ids,                              # [n_l12, max_c2]
        "l2_child_item_idx": l2_child_item_idx,                            # [n_l12, max_c2]
        "l2_child_mask": l2_child_mask,                                    # [n_l12, max_c2]
    }


def default_emb_path_from_index(sid_index_path: str) -> str:
    """Derive `<category>.emb-qwen-td.npy` next to `<category>.index.json`."""
    if not sid_index_path:
        return ""
    if sid_index_path.endswith(".index.json"):
        candidate = sid_index_path[:-len(".index.json")] + ".emb-qwen-td.npy"
        if os.path.exists(candidate):
            return candidate
    return ""


class QBHAdapter(nn.Module):
    """Quantization-Bridge History-Aware Module (Input + Output Hierarchical Bridge)."""

    def __init__(
        self,
        hidden_size: int,
        emb_dim: int = 2560,
        rank: int = 128,
        num_heads: int = 4,
        max_items: int = 32,
        input_bridge: bool = True,
        output_bridge: bool = True,
        center_logits: bool = True,
        catalog_shapes: dict = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.emb_dim = emb_dim
        self.rank = rank
        num_heads = max(1, min(int(num_heads), int(rank)))
        while rank % num_heads != 0:
            num_heads -= 1
        self.num_heads = num_heads
        self.head_dim = rank // num_heads
        self.max_items = max_items
        self.input_bridge = bool(input_bridge)
        self.output_bridge = bool(output_bridge)
        self.center_logits = bool(center_logits)

        # Runtime ablation switches (for inference-time verification)
        self.disable_input_bridge = False
        self.disable_output_bridge = False

        # --- Mechanism 1: Layer-0 Input-Side Continuous Semantic Injection ---
        if self.input_bridge:
            self.in_proj = nn.Sequential(
                nn.Linear(emb_dim, rank, bias=False),
                nn.SiLU(),
                nn.Linear(rank, hidden_size, bias=False),
            )
            self.in_norm = nn.RMSNorm(hidden_size, eps=1e-6)
            # Per-SID-token-position injection strength (e.g. [<a>, <b>, <c>, <d>])
            # Initialized to small non-zero value so all 24-28 Transformer layers
            # immediately receive continuous semantic gradients from step 0.
            self.in_level_scale = nn.Parameter(torch.full((4,), 0.15))

        # --- Mechanism 2: Output-Side Hierarchical Semantic Logit Bridge ---
        if self.output_bridge:
            self.h_norm = nn.RMSNorm(hidden_size, eps=1e-6)
            # Context- & recency-aware attention over history item continuous embeddings
            self.hist_q = nn.Linear(hidden_size, rank, bias=False)
            self.hist_k = nn.Linear(emb_dim, rank, bias=False)
            self.recency_emb = nn.Embedding(max_items, rank)
            # Initialize per-head recency bias with gentle exponential decay prior
            # (matching observed empirical recency decay; fully learnable during SFT).
            self.recency_bias = nn.Parameter(torch.zeros(num_heads, max_items))
            self.step_q_emb = nn.Embedding(3, rank)

            # LLM-predicted continuous next-item intent projector (bottleneck -> emb_dim)
            self.llm_intent_proj = nn.Sequential(
                nn.Linear(hidden_size, rank, bias=False),
                nn.SiLU(),
                nn.Linear(rank, emb_dim, bias=False),
            )
            self.llm_step_emb = nn.Embedding(3, hidden_size)

            # Per-level gates (conditioned on RMSNorm(h)) & learnable cosine temperatures
            # tau = 12.0 * tanh(raw_tau): bounded in [-12, 12], smooth O(1) gradients.
            self.gate_hist = nn.Linear(hidden_size, 3)
            self.gate_llm = nn.Linear(hidden_size, 3)
            self.raw_tau_hist = nn.Parameter(torch.full((3,), 0.20))  # ~3.95 initial scale
            self.raw_tau_llm = nn.Parameter(torch.full((3,), 0.10))   # ~1.99 initial scale
            if self.center_logits:
                # Decoupled valid-trie validity prior (only active on samples with SID history).
                # Constant across valid children (invariant under constrained beam search), while
                # freeing full-vocab SFT from suppressing invalid vocabulary tokens.
                self.raw_trie_bias = nn.Parameter(torch.tensor([0.255, 0.424, 0.424]))

        # Register persistent catalog buffers (populated via load_catalog_tensors or from_pretrained).
        shapes = catalog_shapes or {}
        self._register_empty_catalog(shapes)
        self._reset_special_parameters()

    def _register_empty_catalog(self, shapes: dict):
        """Register persistent buffers with exact shapes (required for from_pretrained)."""
        n_unique = int(shapes.get("n_unique", 1))
        n_l0 = int(shapes.get("n_l0", 1))
        n_l12 = int(shapes.get("n_l12", 1))
        vocab_size = int(shapes.get("vocab_size", 1))
        n_sid_tok = int(shapes.get("n_sid_tok", 1))
        max_c1 = int(shapes.get("max_c1", 1))
        max_c2 = int(shapes.get("max_c2", 1))

        self.register_buffer("item_embs", torch.zeros((n_unique, self.emb_dim), dtype=torch.bfloat16))
        self.register_buffer("c0_protos", torch.zeros((n_l0, self.emb_dim), dtype=torch.bfloat16))
        self.register_buffer("c1_protos", torch.zeros((n_l12, self.emb_dim), dtype=torch.bfloat16))
        self.register_buffer("global_to_local", torch.full((vocab_size,), -1, dtype=torch.long))
        self.register_buffer("l0_token_ids", torch.zeros((n_l0,), dtype=torch.long))
        self.register_buffer("l0_local_to_row", torch.full((n_sid_tok,), -1, dtype=torch.long))
        self.register_buffer("l12_lookup", torch.full((n_l0, n_sid_tok), -1, dtype=torch.long))
        self.register_buffer("l123_lookup", torch.full((n_l12, n_sid_tok), -1, dtype=torch.long))
        self.register_buffer("l1_child_tok_ids", torch.zeros((n_l0, max_c1), dtype=torch.long))
        self.register_buffer("l1_child_proto_idx", torch.zeros((n_l0, max_c1), dtype=torch.long))
        self.register_buffer("l1_child_mask", torch.zeros((n_l0, max_c1), dtype=torch.bool))
        self.register_buffer("l2_child_tok_ids", torch.zeros((n_l12, max_c2), dtype=torch.long))
        self.register_buffer("l2_child_item_idx", torch.zeros((n_l12, max_c2), dtype=torch.long))
        self.register_buffer("l2_child_mask", torch.zeros((n_l12, max_c2), dtype=torch.bool))

    def load_catalog_tensors(self, tensors: dict):
        """Populate catalog buffers and return shape metadata for config serialization."""
        shapes = {
            "n_unique": int(tensors["item_embs"].shape[0]),
            "n_l0": int(tensors["c0_protos"].shape[0]),
            "n_l12": int(tensors["c1_protos"].shape[0]),
            "vocab_size": int(tensors["global_to_local"].shape[0]),
            "n_sid_tok": int(tensors["l0_local_to_row"].shape[0]),
            "max_c1": int(tensors["l1_child_tok_ids"].shape[1]),
            "max_c2": int(tensors["l2_child_tok_ids"].shape[1]),
        }
        device = next(self.parameters()).device
        for name, tensor in tensors.items():
            self.register_buffer(name, tensor.to(device=device))
        return shapes

    def _reset_special_parameters(self):
        if self.input_bridge:
            nn.init.constant_(self.in_level_scale, 0.15)
        if self.output_bridge:
            # Gentle recency decay prior: -0.35 * r so recent items start slightly preferred
            with torch.no_grad():
                r = torch.arange(self.max_items, dtype=self.recency_bias.dtype)
                for h in range(self.num_heads):
                    # Multi-scale decay across heads (short-term to long-term)
                    slope = 0.6 * (0.5 ** h)
                    self.recency_bias[h].copy_(-slope * r)
            nn.init.normal_(self.recency_emb.weight, std=0.02)
            nn.init.normal_(self.step_q_emb.weight, std=0.02)
            nn.init.normal_(self.llm_step_emb.weight, std=0.02)
            nn.init.zeros_(self.gate_hist.bias)
            nn.init.zeros_(self.gate_llm.bias)
            nn.init.constant_(self.raw_tau_hist, 0.20)
            nn.init.constant_(self.raw_tau_llm, 0.10)
            if self.center_logits:
                with torch.no_grad():
                    self.raw_trie_bias.copy_(torch.tensor([0.255, 0.424, 0.424], dtype=self.raw_trie_bias.dtype))

    def lookup_history_item_embs(self, history_item_ids: torch.Tensor, history_token_mask: torch.Tensor):
        """Resolve each 3-token historical SID in [B, M, T] to its pre-quantization item embedding."""
        device = self.item_embs.device
        B, M, T = history_item_ids.shape
        tmask = history_token_mask.to(device=device, dtype=torch.bool)
        if T < 3:
            return (
                torch.zeros((B, M, self.emb_dim), device=device, dtype=self.item_embs.dtype),
                torch.zeros((B, M), device=device, dtype=torch.bool),
            )

        ids = history_item_ids.to(device=device)
        t0, t1, t2 = ids[:, :, 0], ids[:, :, 1], ids[:, :, 2]
        has3 = tmask[:, :, 0] & tmask[:, :, 1] & tmask[:, :, 2]

        vmax = self.global_to_local.shape[0]
        v0 = has3 & (t0 >= 0) & (t0 < vmax)
        v1 = has3 & (t1 >= 0) & (t1 < vmax)
        v2 = has3 & (t2 >= 0) & (t2 < vmax)

        loc0 = torch.where(v0, self.global_to_local[t0.clamp(0, vmax - 1)], torch.full_like(t0, -1))
        loc1 = torch.where(v1, self.global_to_local[t1.clamp(0, vmax - 1)], torch.full_like(t1, -1))
        loc2 = torch.where(v2, self.global_to_local[t2.clamp(0, vmax - 1)], torch.full_like(t2, -1))

        ok = (loc0 >= 0) & (loc1 >= 0) & (loc2 >= 0)
        r0 = torch.where(ok, self.l0_local_to_row[loc0.clamp_min(0)], torch.full_like(loc0, -1))
        ok = ok & (r0 >= 0)
        r12 = torch.where(ok, self.l12_lookup[r0.clamp_min(0), loc1.clamp_min(0)], torch.full_like(loc0, -1))
        ok = ok & (r12 >= 0)
        cid = torch.where(ok, self.l123_lookup[r12.clamp_min(0), loc2.clamp_min(0)], torch.full_like(loc0, -1))
        valid = ok & (cid >= 0)

        embs = self.item_embs[cid.clamp_min(0)]
        embs = embs.masked_fill(~valid.unsqueeze(-1), 0)
        return embs, valid

    def inject_input_embeddings(
        self,
        inputs_embeds: torch.Tensor,
        history_item_embs: torch.Tensor,
        history_valid_mask: torch.Tensor,
        history_item_positions: torch.Tensor,
        history_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Mechanism 1: In-place continuous semantic injection at Layer 0."""
        if not self.input_bridge or self.disable_input_bridge:
            return inputs_embeds

        B, L, D = inputs_embeds.shape
        _, M, T = history_item_positions.shape
        device = inputs_embeds.device

        # Project continuous embeddings [B, M, emb_dim] -> [B, M, D] (strictly causal local RMS alignment)
        w_dtype = self.in_proj[0].weight.dtype
        proj = self.in_norm(self.in_proj(history_item_embs.to(device=device, dtype=w_dtype)))
        pos = history_item_positions.to(device=device).clamp(0, L - 1)
        flat_pos = pos.reshape(B, M * T).unsqueeze(-1).expand(-1, -1, D)
        local_embeds = torch.gather(inputs_embeds, 1, flat_pos).view(B, M, T, D)
        local_rms = local_embeds.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().detach()

        # Apply per-level scale across the T SID tokens of each item
        if T <= self.in_level_scale.shape[0]:
            lvl_scale = torch.tanh(self.in_level_scale[:T])
        else:
            pad = self.in_level_scale.new_zeros(T - self.in_level_scale.shape[0])
            lvl_scale = torch.tanh(torch.cat((self.in_level_scale, pad), dim=0))

        tmask = history_token_mask.to(device=device, dtype=torch.bool) & history_valid_mask.to(device=device).unsqueeze(-1)
        # [B, M, T, D]
        delta_tok = (proj.unsqueeze(2).float() * local_rms * lvl_scale.view(1, 1, T, 1).float()).to(inputs_embeds.dtype)
        delta_tok = delta_tok.masked_fill(~tmask.unsqueeze(-1), 0)

        # Scatter-add into [B, L, D] cleanly (out-of-place for autograd safety)
        flat_delta = delta_tok.reshape(B, M * T, D)
        return inputs_embeds.scatter_add(1, flat_pos, flat_delta)

    def _compute_semantic_queries(self, h_sel: torch.Tensor, hist_embs: torch.Tensor, hist_mask: torch.Tensor, level: int):
        """Compute (u_hist, u_llm, g_hist, g_llm) for a subset of positions at SID level `level`."""
        # h_sel: [N, D], hist_embs: [N, M, emb_dim], hist_mask: [N, M]
        N, D = h_sel.shape
        M = hist_embs.shape[1]
        H, hd = self.num_heads, self.head_dim
        device = h_sel.device
        dtype = h_sel.dtype

        h_n = self.h_norm(h_sel.to(self.h_norm.weight.dtype))
        p_dtype = h_n.dtype
        step_t = torch.full((N,), level, device=device, dtype=torch.long)

        # 1. Context- & recency-aware multi-head attention over history embeddings -> u_hist [N, emb_dim]
        item_counts = hist_mask.sum(dim=-1, keepdim=True)  # [N, 1]
        item_idx = torch.arange(M, device=device).unsqueeze(0)
        rec_idx = (item_counts - 1 - item_idx).clamp(0, self.max_items - 1)  # [N, M]

        q = (self.hist_q(h_n) + self.step_q_emb(step_t).to(p_dtype)).view(N, H, hd)  # [N, H, hd]
        k = (self.hist_k(hist_embs.to(p_dtype)) + self.recency_emb(rec_idx).to(p_dtype)).view(N, M, H, hd).transpose(1, 2)  # [N, H, M, hd]
        scores = torch.einsum("nhd,nhmd->nhm", q.float(), k.float()) / math.sqrt(hd)
        rec_b = self.recency_bias[:, rec_idx].permute(1, 0, 2).float()  # [N, H, M]
        scores = scores + rec_b
        scores = scores.masked_fill(~hist_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        # Average attention weights across heads -> convex combination in frozen emb_dim space
        weights = (torch.softmax(scores, dim=-1) * hist_mask.unsqueeze(1)).mean(dim=1)  # [N, M]
        u_hist_raw = torch.einsum("nm,nme->ne", weights, hist_embs.float())
        u_hist = F.normalize(u_hist_raw, dim=-1, eps=1e-6)
        has_hist = hist_mask.any(dim=-1, keepdim=True).float()
        u_hist = u_hist * has_hist

        # 2. LLM-predicted continuous next-item intent vector -> u_llm [N, emb_dim]
        h_step = h_n + self.llm_step_emb(step_t).to(p_dtype)
        u_llm = F.normalize(self.llm_intent_proj(h_step).float(), dim=-1, eps=1e-6)

        # 3. Dynamic per-level gates & bounded temperatures (FP32-safe up to +/-20)
        g_hist = torch.sigmoid(self.gate_hist(h_n).float()[:, level]).unsqueeze(-1)  # [N, 1]
        g_llm = torch.sigmoid(self.gate_llm(h_n).float()[:, level]).unsqueeze(-1)    # [N, 1]
        tau_hist = 20.0 * torch.tanh(self.raw_tau_hist[level].float())
        tau_llm = 20.0 * torch.tanh(self.raw_tau_llm[level].float())
        return u_hist, u_llm, tau_hist * g_hist, tau_llm * g_llm

    def apply_output_logit_bridge(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        history_item_embs: torch.Tensor,
        history_valid_mask: torch.Tensor,
        step_offsets: torch.Tensor,
        tok_at_pos: torch.Tensor,
        prev_tok_at_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Mechanism 2: Add hierarchical prefix-conditioned dense semantic logits at steps 0, 1, 2.

        Args:
            logits: [B, L_out, V] (aligned with hidden[:, -L_out:, :]).
            hidden: [B, L_out, D].
            history_item_embs: [B, M, emb_dim].
            history_valid_mask: [B, M].
            step_offsets: [B, L_out] integer offset from history_response_start
                          (0 predicts <a>, 1 predicts <b>, 2 predicts <c>).
            tok_at_pos: [B, L_out] token ID at each position (at step 1 this is <a>; at step 2 this is <b>).
            prev_tok_at_pos: [B, L_out] token ID at position - 1 (at step 2 this is <a>).
        """
        if not self.output_bridge or self.disable_output_bridge:
            return logits

        device = logits.device
        dtype = logits.dtype
        vmax = self.global_to_local.shape[0]
        # Work on a cloned float/dtype tensor only when at least one step-0/1/2 position exists.
        m0 = step_offsets == 0
        m1 = step_offsets == 1
        m2 = step_offsets == 2
        if not (m0.any() or m1.any() or m2.any()):
            return logits

        out_logits = logits.clone()
        h_embs = history_item_embs.to(device=device)
        h_mask = history_valid_mask.to(device=device)

        # --- Level 0: predict <a_i> (score all n_l0 prototypes) ---
        if m0.any():
            b0, s0 = m0.nonzero(as_tuple=True)
            u_h, u_l, w_h, w_l = self._compute_semantic_queries(hidden[b0, s0], h_embs[b0], h_mask[b0], level=0)
            c0 = self.c0_protos.to(device=device, dtype=torch.float32)  # [n_l0, E]
            delta0 = w_h * (u_h @ c0.T) + w_l * (u_l @ c0.T)            # [N0, n_l0]
            if self.center_logits:
                if delta0.shape[-1] > 1:
                    delta0 = delta0 - delta0.mean(dim=-1, keepdim=True)
                has_hist0 = h_mask[b0].any(dim=-1, keepdim=True).float()
                delta0 = delta0 + (10.0 * torch.tanh(self.raw_trie_bias[0].float())) * has_hist0
            tok0 = self.l0_token_ids.to(device=device).unsqueeze(0).expand(b0.shape[0], -1)
            out_logits[b0, s0] = out_logits[b0, s0].scatter_add(1, tok0, delta0.to(dtype))

        # --- Level 1: predict <b_j> given <a_i> = tok_at_pos ---
        if m1.any():
            b1, s1 = m1.nonzero(as_tuple=True)
            t_a = tok_at_pos[b1, s1].to(device=device)
            in_range = (t_a >= 0) & (t_a < vmax)
            loc_a = torch.where(in_range, self.global_to_local[t_a.clamp(0, vmax - 1)], torch.full_like(t_a, -1))
            r0 = torch.where(loc_a >= 0, self.l0_local_to_row[loc_a.clamp_min(0)], torch.full_like(t_a, -1))
            valid1 = r0 >= 0
            if valid1.any():
                b1v, s1v, r0v = b1[valid1], s1[valid1], r0[valid1]
                u_h, u_l, w_h, w_l = self._compute_semantic_queries(hidden[b1v, s1v], h_embs[b1v], h_mask[b1v], level=1)
                proto_idx = self.l1_child_proto_idx[r0v]  # [N1, max_c1]
                child_mask = self.l1_child_mask[r0v]      # [N1, max_c1]
                child_tok = self.l1_child_tok_ids[r0v]    # [N1, max_c1]
                c1 = self.c1_protos[proto_idx].float()    # [N1, max_c1, E]
                sim_h = torch.einsum("ne,nce->nc", u_h, c1)
                sim_l = torch.einsum("ne,nce->nc", u_l, c1)
                delta1 = (w_h * sim_h + w_l * sim_l).masked_fill(~child_mask, 0.0)
                if self.center_logits:
                    cnt1 = child_mask.sum(dim=-1, keepdim=True).clamp_min(1).float()
                    mean1 = delta1.sum(dim=-1, keepdim=True) / cnt1
                    has_hist1 = h_mask[b1v].any(dim=-1, keepdim=True).float()
                    b_trie1 = (10.0 * torch.tanh(self.raw_trie_bias[1].float())) * has_hist1
                    delta1 = (delta1 - mean1 + b_trie1).masked_fill(~child_mask, 0.0)
                out_logits[b1v, s1v] = out_logits[b1v, s1v].scatter_add(1, child_tok, delta1.to(dtype))

        # --- Level 2: predict <c_k> given (<a_i> = prev_tok_at_pos, <b_j> = tok_at_pos) ---
        if m2.any():
            b2, s2 = m2.nonzero(as_tuple=True)
            t_a = prev_tok_at_pos[b2, s2].to(device=device)
            t_b = tok_at_pos[b2, s2].to(device=device)
            in_a = (t_a >= 0) & (t_a < vmax)
            in_b = (t_b >= 0) & (t_b < vmax)
            loc_a = torch.where(in_a, self.global_to_local[t_a.clamp(0, vmax - 1)], torch.full_like(t_a, -1))
            loc_b = torch.where(in_b, self.global_to_local[t_b.clamp(0, vmax - 1)], torch.full_like(t_b, -1))
            ok = (loc_a >= 0) & (loc_b >= 0)
            r0 = torch.where(ok, self.l0_local_to_row[loc_a.clamp_min(0)], torch.full_like(t_a, -1))
            ok = ok & (r0 >= 0)
            r12 = torch.where(ok, self.l12_lookup[r0.clamp_min(0), loc_b.clamp_min(0)], torch.full_like(t_a, -1))
            valid2 = ok & (r12 >= 0)
            if valid2.any():
                b2v, s2v, r12v = b2[valid2], s2[valid2], r12[valid2]
                u_h, u_l, w_h, w_l = self._compute_semantic_queries(hidden[b2v, s2v], h_embs[b2v], h_mask[b2v], level=2)
                item_idx = self.l2_child_item_idx[r12v]   # [N2, max_c2]
                child_mask = self.l2_child_mask[r12v]     # [N2, max_c2]
                child_tok = self.l2_child_tok_ids[r12v]   # [N2, max_c2]
                c2 = self.item_embs[item_idx].float()     # [N2, max_c2, E]
                sim_h = torch.einsum("ne,nce->nc", u_h, c2)
                sim_l = torch.einsum("ne,nce->nc", u_l, c2)
                delta2 = (w_h * sim_h + w_l * sim_l).masked_fill(~child_mask, 0.0)
                if self.center_logits:
                    cnt2 = child_mask.sum(dim=-1, keepdim=True).clamp_min(1).float()
                    mean2 = delta2.sum(dim=-1, keepdim=True) / cnt2
                    has_hist2 = h_mask[b2v].any(dim=-1, keepdim=True).float()
                    b_trie2 = (10.0 * torch.tanh(self.raw_trie_bias[2].float())) * has_hist2
                    delta2 = (delta2 - mean2 + b_trie2).masked_fill(~child_mask, 0.0)
                out_logits[b2v, s2v] = out_logits[b2v, s2v].scatter_add(1, child_tok, delta2.to(dtype))

        return out_logits

    @torch.no_grad()
    def extract_history_from_prompt_ids(self, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor):
        """Extract (history_item_ids, history_item_positions, history_token_mask, history_response_start)
        directly from left-padded prompt_ids for RL/GRPO rollouts and logprob computation.

        Detects all non-overlapping valid 3-token catalog SIDs inside each prompt in chronological order.
        Non-SID prompts (e.g. RLTitle2SidDataset) naturally produce empty masks (all False).
        """
        device = prompt_ids.device
        B, P = prompt_ids.shape
        vmax = self.global_to_local.shape[0]
        g2l = self.global_to_local.to(device=device)
        l0_map = self.l0_local_to_row.to(device=device)
        l12_map = self.l12_lookup.to(device=device)
        l123_map = self.l123_lookup.to(device=device)

        all_ids, all_pos = [], []
        if P >= 3:
            in_range = (prompt_ids >= 0) & (prompt_ids < vmax) & (prompt_mask.bool())
            loc = torch.where(in_range, g2l[prompt_ids.clamp(0, vmax - 1)], torch.full_like(prompt_ids, -1))
            loc0, loc1, loc2 = loc[:, :-2], loc[:, 1:-1], loc[:, 2:]
            ok = (loc0 >= 0) & (loc1 >= 0) & (loc2 >= 0)
            r0 = torch.where(ok, l0_map[loc0.clamp_min(0)], torch.full_like(loc0, -1))
            ok = ok & (r0 >= 0)
            r12 = torch.where(ok, l12_map[r0.clamp_min(0), loc1.clamp_min(0)], torch.full_like(loc0, -1))
            ok = ok & (r12 >= 0)
            cid = torch.where(ok, l123_map[r12.clamp_min(0), loc2.clamp_min(0)], torch.full_like(loc0, -1))
            valid = (ok & (cid >= 0)).cpu().tolist()
            p_cpu = prompt_ids.cpu().tolist()
            for row_valid, row_ids in zip(valid, p_cpu):
                r_ids, r_pos, cursor = [], [], 0
                L = len(row_valid)
                while cursor < L:
                    if row_valid[cursor]:
                        r_ids.append(row_ids[cursor:cursor + 3])
                        r_pos.append([cursor, cursor + 1, cursor + 2])
                        cursor += 3
                    else:
                        cursor += 1
                all_ids.append(r_ids)
                all_pos.append(r_pos)
        else:
            all_ids = [[] for _ in range(B)]
            all_pos = [[] for _ in range(B)]

        max_items = max(1, max(map(len, all_ids)))
        item_ids = torch.zeros((B, max_items, 3), dtype=torch.long, device=device)
        item_pos = torch.zeros((B, max_items, 3), dtype=torch.long, device=device)
        tok_mask = torch.zeros((B, max_items, 3), dtype=torch.bool, device=device)
        for b, (r_ids, r_pos) in enumerate(zip(all_ids, all_pos)):
            for m, (tids, plist) in enumerate(zip(r_ids, r_pos)):
                item_ids[b, m] = torch.tensor(tids, dtype=torch.long, device=device)
                item_pos[b, m] = torch.tensor(plist, dtype=torch.long, device=device)
                tok_mask[b, m] = True

        # Left-padded prompts end at index P - 1 (or last non-pad token if right-padded).
        resp_start = torch.full((B,), max(0, P - 1), dtype=torch.long, device=device)
        return {
            "history_item_ids": item_ids,
            "history_item_positions": item_pos,
            "history_token_mask": tok_mask,
            "history_response_start": resp_start,
        }
