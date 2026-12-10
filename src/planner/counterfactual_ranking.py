#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Affect-Counterfactual Ranking Loss (CF-NLL) for PATHOS-TTS Planner.

Implements Equations (8)-(10) of the main paper and Supplementary Section 6:
  - Given factual instruction Q^+ = Q_{e^+}, constructs counterfactual instruction
    Q^- = Q_{e^-} with e^- != e^+ by replacing ONLY the affect field in the
    five-field specification while holding text X, contextual fields
    R = (scene, speech_act, pragmatic_mode, prominence), and ground-truth speech
    tokens H (including terminal EOS) fixed.
  - Computes length-normalized speech-token negative log-likelihood:
      ell(H; X, Q) = - (1 / |H|) * sum_{t=1}^{|H|} log p_theta(h_t | h_{<t}, X, Q)
  - Imposes the margin ranking objective:
      L_cf = max(0, rho + ell(H; X, Q^+) - ell(H; X, Q^-))
      L_plan = ell(H; X, Q^+) + lambda_cf * L_cf
    with default margin rho = 0.2 and weight lambda_cf = 1.0.
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_ID = -1

# Eight-class training affect inventory and surface forms (Supplementary Section 6)
AFFECT_SURFACE_INVENTORY: Dict[str, List[str]] = {
    "neutral": ["平静自然", "平稳克制", "自然中性"],
    "happy": ["开心愉快", "高兴喜悦", "愉悦轻快"],
    "angry": ["生气愤怒", "恼怒强硬", "愤怒激动"],
    "sad": ["伤心低落", "悲伤难过", "低落消沉"],
    "surprised": ["惊讶", "吃惊意外", "震惊惊讶"],
    "fearful": ["害怕紧张", "恐惧不安", "紧张担忧"],
    "anxious": ["焦虑不安", "急促焦虑"],
    "calm": ["冷静沉稳", "沉着克制"],
}

_AFFECT_SLOT_RE = re.compile(r"(心理状态：)([^；，<]+)")


def sample_counterfactual_instruction(
    factual_instruction: str,
    factual_affect: str,
    rng: Optional[random.Random] = None,
    inventory: Optional[Dict[str, List[str]]] = None,
) -> Tuple[str, str]:
    """Swap ONLY the affect slot `心理状态：...` with a uniformly sampled e^- != e^+."""
    inv = inventory or AFFECT_SURFACE_INVENTORY
    r = rng or random
    canon_pos = str(factual_affect or "neutral").strip().lower()
    if canon_pos == "surprise":
        canon_pos = "surprised"
    candidates = [k for k in inv.keys() if k != canon_pos]
    if not candidates:
        return factual_instruction, canon_pos
    neg_affect = r.choice(candidates)
    neg_surface = r.choice(inv[neg_affect])
    if _AFFECT_SLOT_RE.search(factual_instruction):
        cf_instr = _AFFECT_SLOT_RE.sub(rf"\g<1>{neg_surface}", factual_instruction, count=1)
    else:
        cf_instr = f"心理状态：{neg_surface}；" + factual_instruction
    return cf_instr, neg_affect


def length_normalized_speech_nll(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    ignore_id: int = IGNORE_ID,
) -> torch.Tensor:
    """Compute per-example length-normalized NLL over valid speech targets (including EOS).

    Args:
        logits: [B, T, V] unnormalized decoder logits.
        target_ids: [B, T] target speech token IDs (`ignore_id` on prefix/prompt/pad positions).
    Returns:
        nll_per_example: [B] length-normalized negative log-likelihood.
    """
    batch_size, seq_len, vocab_size = logits.shape
    token_nll = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        target_ids.reshape(-1).long(),
        ignore_index=int(ignore_id),
        reduction="none",
    ).reshape(batch_size, seq_len)
    valid_mask = (target_ids != int(ignore_id)).to(token_nll.dtype)
    valid_counts = valid_mask.sum(dim=1).clamp(min=1.0)
    return (token_nll * valid_mask).sum(dim=1) / valid_counts


class CounterfactualRankingLoss(nn.Module):
    """Computes L_plan = L_AR + lambda_cf * [rho + ell(H; X, Q^+) - ell(H; X, Q^-)]_+."""

    def __init__(self, margin_rho: float = 0.2, lambda_cf: float = 1.0, ignore_id: int = IGNORE_ID):
        super().__init__()
        self.margin_rho = float(margin_rho)
        self.lambda_cf = float(lambda_cf)
        self.ignore_id = int(ignore_id)

    def forward(
        self,
        factual_logits: torch.Tensor,
        counterfactual_logits: torch.Tensor,
        factual_targets: torch.Tensor,
        counterfactual_targets: Optional[torch.Tensor] = None,
        eligible_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute factual AR NLL, counterfactual NLL, ranking hinge loss, and total planning loss."""
        cf_targets = factual_targets if counterfactual_targets is None else counterfactual_targets
        ell_pos = length_normalized_speech_nll(factual_logits, factual_targets, self.ignore_id)
        ell_neg = length_normalized_speech_nll(counterfactual_logits, cf_targets, self.ignore_id)

        gap = ell_neg - ell_pos  # positive when factual instruction is preferred over counterfactual
        hinge = F.relu(self.margin_rho + ell_pos - ell_neg)

        if eligible_mask is not None:
            mask = eligible_mask.to(hinge.dtype)
            denom = mask.sum().clamp(min=1.0)
            loss_cf = (hinge * mask).sum() / denom
            mean_gap = (gap * mask).sum() / denom
            active_rate = ((hinge > 0).to(hinge.dtype) * mask).sum() / denom
        else:
            loss_cf = hinge.mean()
            mean_gap = gap.mean()
            active_rate = (hinge > 0).to(hinge.dtype).mean()

        loss_ar = ell_pos.mean()
        loss_plan = loss_ar + self.lambda_cf * loss_cf
        return {
            "loss": loss_plan,
            "loss_ar": loss_ar.detach(),
            "loss_cf": loss_cf.detach(),
            "cf_nll_pos": ell_pos.mean().detach(),
            "cf_nll_neg": ell_neg.mean().detach(),
            "cf_gap": mean_gap.detach(),
            "cf_active_rate": active_rate.detach(),
        }
