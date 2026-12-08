"""Trie-Aligned Hierarchical Sibling Loss for Generative Recommendation SFT.

At inference time, MiniOneRec decodes Semantic IDs (<a_i><b_j><c_k>) via
Constrained Beam Search over the item prefix trie, so each step only competes
against legal sibling tokens under the current prefix. Standard SFT trains with
unconstrained cross-entropy over the entire LLM vocabulary (~152k tokens),
creating a train-test objective mismatch and weak sibling discrimination.

This module computes an exact, GPU-vectorized auxiliary cross-entropy loss
restricted strictly to legal sibling tokens at each level of the SID trie.
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F


class SIDTrieLoss(nn.Module):
    """Exact prefix-trie-constrained cross-entropy loss on 3-level SID targets."""

    def __init__(self, index_path: str, tokenizer, label_smoothing: float = 0.0, level_weights=(1.0, 1.0, 1.0)):
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.level_weights = tuple(float(w) for w in level_weights)

        with open(index_path, "r") as f:
            indices = json.load(f)

        # Convert each SID token list (e.g. ["<a_1>", "<b_2>", "<c_3>"]) into vocab IDs.
        triples = []
        sid_vocab = set()
        for tokens in indices.values():
            if len(tokens) != 3:
                continue
            ids = [tokenizer.convert_tokens_to_ids(tok) for tok in tokens]
            if any(tid is None or tid < 0 for tid in ids):
                continue
            triples.append(tuple(ids))
            sid_vocab.update(ids)

        if not triples:
            raise ValueError(f"No valid 3-token SIDs found in {index_path}")

        sid_token_ids = sorted(sid_vocab)
        n_sid = len(sid_token_ids)
        vocab_size = len(tokenizer)
        global_to_local = torch.full((vocab_size,), -1, dtype=torch.long)
        for local_idx, global_id in enumerate(sid_token_ids):
            if global_id < vocab_size:
                global_to_local[global_id] = local_idx

        # Build exact level masks over local SID indices [0 .. n_sid - 1].
        l0_tokens = sorted({t[0] for t in triples})
        l0_to_row = {tok: r for r, tok in enumerate(l0_tokens)}
        l0_lookup = torch.full((n_sid,), -1, dtype=torch.long)
        level0_mask = torch.zeros(n_sid, dtype=torch.bool)
        for tok, row in l0_to_row.items():
            loc = global_to_local[tok].item()
            l0_lookup[loc] = row
            level0_mask[loc] = True

        level1_mask = torch.zeros((len(l0_tokens), n_sid), dtype=torch.bool)
        l12_pairs = sorted({(t[0], t[1]) for t in triples})
        l12_to_row = {pair: r for r, pair in enumerate(l12_pairs)}
        # Dense [len(l0_tokens), n_sid] lookup from (l0_row, l1_local) -> l12_row
        l12_lookup = torch.full((len(l0_tokens), n_sid), -1, dtype=torch.long)
        level2_mask = torch.zeros((len(l12_pairs), n_sid), dtype=torch.bool)

        for t0, t1, t2 in triples:
            loc0 = global_to_local[t0].item()
            loc1 = global_to_local[t1].item()
            loc2 = global_to_local[t2].item()
            r0 = l0_to_row[t0]
            r12 = l12_to_row[(t0, t1)]
            level1_mask[r0, loc1] = True
            l12_lookup[r0, loc1] = r12
            level2_mask[r12, loc2] = True

        self.register_buffer("sid_token_ids", torch.tensor(sid_token_ids, dtype=torch.long), persistent=False)
        self.register_buffer("global_to_local", global_to_local, persistent=False)
        self.register_buffer("l0_lookup", l0_lookup, persistent=False)
        self.register_buffer("l12_lookup", l12_lookup, persistent=False)
        self.register_buffer("level0_mask", level0_mask, persistent=False)
        self.register_buffer("level1_mask", level1_mask, persistent=False)
        self.register_buffer("level2_mask", level2_mask, persistent=False)

    def _masked_ce(self, logits_2d: torch.Tensor, mask_2d: torch.Tensor, targets_1d: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy strictly over legal sibling tokens (where mask_2d is True)."""
        # Only positions with >1 legal sibling carry discriminative signal; single-sibling
        # positions have exact 0 loss (log_softmax = 0), still safe to include or average cleanly.
        masked = logits_2d.float().masked_fill(~mask_2d, torch.finfo(torch.float32).min)
        if self.label_smoothing > 0.0:
            log_probs = F.log_softmax(masked, dim=-1)
            nll = -log_probs.gather(dim=-1, index=targets_1d.unsqueeze(-1)).squeeze(-1)
            legal_counts = mask_2d.sum(dim=-1).clamp_min(1).float()
            smooth = -(log_probs.masked_fill(~mask_2d, 0.0).sum(dim=-1) / legal_counts)
            return ((1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth).mean()
        return F.cross_entropy(masked, targets_1d)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute hierarchical sibling loss on all valid 3-token SID targets in labels.

        Args:
            logits: [B, L, V] unshifted causal LM logits.
            labels: [B, L] unshifted target token IDs (-100 for ignored prompt positions).
        """
        device = logits.device
        if self.sid_token_ids.device != device:
            self.to(device)

        # Standard causal LM shift: logits[:, t] predicts labels[:, t + 1].
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        B, S = shift_labels.shape
        if S < 3:
            return logits.new_zeros((), dtype=torch.float32)

        # Map shifted labels to local SID indices (-1 for non-SID or -100 tokens).
        valid_id = (shift_labels >= 0) & (shift_labels < self.global_to_local.shape[0])
        safe_labels = shift_labels.clamp(0, self.global_to_local.shape[0] - 1)
        local_ids = torch.where(valid_id, self.global_to_local[safe_labels], torch.full_like(shift_labels, -1))

        # Detect all valid 3-token SID triples starting at position s (predicting s, s+1, s+2).
        loc0 = local_ids[:, :-2]
        loc1 = local_ids[:, 1:-1]
        loc2 = local_ids[:, 2:]

        is_sid = (loc0 >= 0) & (loc1 >= 0) & (loc2 >= 0)
        r0 = torch.where(loc0 >= 0, self.l0_lookup[loc0.clamp_min(0)], torch.full_like(loc0, -1))
        has_r0 = is_sid & (r0 >= 0)
        r12 = torch.where(
            has_r0,
            self.l12_lookup[r0.clamp_min(0), loc1.clamp_min(0)],
            torch.full_like(loc0, -1),
        )
        has_r12 = has_r0 & (r12 >= 0)
        valid_triple = has_r12 & self.level2_mask[r12.clamp_min(0), loc2.clamp_min(0)]

        if not valid_triple.any():
            return logits.new_zeros((), dtype=torch.float32)

        b_idx, s_idx = valid_triple.nonzero(as_tuple=True)
        t0_local = loc0[b_idx, s_idx]
        t1_local = loc1[b_idx, s_idx]
        t2_local = loc2[b_idx, s_idx]
        row0 = r0[b_idx, s_idx]
        row12 = r12[b_idx, s_idx]

        # Gather ONLY the small [N, n_sid] logit slices for the 3 levels.
        logits_l0 = shift_logits[b_idx, s_idx][:, self.sid_token_ids]
        logits_l1 = shift_logits[b_idx, s_idx + 1][:, self.sid_token_ids]
        logits_l2 = shift_logits[b_idx, s_idx + 2][:, self.sid_token_ids]

        mask_l0 = self.level0_mask.unsqueeze(0).expand_as(logits_l0)
        mask_l1 = self.level1_mask[row0]
        mask_l2 = self.level2_mask[row12]

        loss_l0 = self._masked_ce(logits_l0, mask_l0, t0_local)
        loss_l1 = self._masked_ce(logits_l1, mask_l1, t1_local)
        loss_l2 = self._masked_ce(logits_l2, mask_l2, t2_local)

        w0, w1, w2 = self.level_weights
        return (w0 * loss_l0 + w1 * loss_l1 + w2 * loss_l2) / (w0 + w1 + w2)
