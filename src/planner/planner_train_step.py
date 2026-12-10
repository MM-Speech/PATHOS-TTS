#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Joint Training & Inference Wrapper for the PATHOS-TTS Speech-Token Planner.

Combines:
  1. LoRA adaptation on Qwen2 attention projections (`q_proj, k_proj, v_proj, o_proj`,
     rank=8, alpha=16, dropout=0.1) across all 24 decoder blocks.
  2. Delivery-Depth Injector (`DeliveryDepthInjector`) modulating the final 8 blocks.
  3. Affect-Counterfactual Ranking (`CounterfactualRankingLoss`, rho=0.2, lambda_cf=1.0).
"""
from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn as nn

from src.planner.depth_injector import DeliveryDepthInjector, ENDOFPROMPT_TOKEN_ID
from src.planner.counterfactual_ranking import CounterfactualRankingLoss
from src.flow_warp.cosyvoice_ext.lora import inject_lora


class PathosPlannerWrapper(nn.Module):
    """Wraps a CosyVoice3LM instance with LoRA, Delivery-Depth Injector, and CF-NLL."""

    def __init__(
        self,
        cosyvoice_lm: nn.Module,
        hidden_size: int = 896,
        num_layers: int = 24,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        margin_rho: float = 0.2,
        lambda_cf: float = 1.0,
        enable_depth_injector: bool = True,
        enable_cf_ranking: bool = True,
    ):
        super().__init__()
        self.lm = cosyvoice_lm
        self.enable_depth_injector = bool(enable_depth_injector)
        self.enable_cf_ranking = bool(enable_cf_ranking)

        # 1. Inject LoRA into q_proj, k_proj, v_proj, o_proj across all 24 decoder blocks
        inject_lora(
            self.lm,
            target_suffixes=["q_proj", "k_proj", "v_proj", "o_proj"],
            include_substr="llm.model.model.layers",
            r=int(lora_r),
            alpha=int(lora_alpha),
            dropout=float(lora_dropout),
        )
        for name, param in self.lm.named_parameters():
            param.requires_grad_(("lora_A" in name) or ("lora_B" in name))

        # 2. Attach Delivery-Depth Injector to the final 8 decoder blocks
        self.depth_injector: Optional[DeliveryDepthInjector] = None
        if self.enable_depth_injector:
            self.depth_injector = DeliveryDepthInjector(
                hidden_size=hidden_size,
                num_layers=num_layers,
                modulated_layers=list(range(num_layers - 8, num_layers)),
                gate_init=0.1,
                eop_token_id=ENDOFPROMPT_TOKEN_ID,
            )
            decoder_layers = self.lm.llm.model.model.layers
            self.depth_injector.register_on_decoder_layers(decoder_layers)

        # 3. Counterfactual Ranking Criterion
        self.cf_criterion = CounterfactualRankingLoss(
            margin_rho=margin_rho,
            lambda_cf=lambda_cf,
        )

    def compute_intent_vector(self, instruct_token_ids: torch.Tensor, instruct_token_len: torch.Tensor) -> Optional[torch.Tensor]:
        """Run an instruction-only forward pass (without depth modulation) to extract z = Enc(s_EOP)."""
        if not self.enable_depth_injector or self.depth_injector is None:
            return None
        self.depth_injector.clear_active_intent()
        device = instruct_token_ids.device
        seq_len = instruct_token_ids.size(1)
        embeds = self.lm.llm.model.model.embed_tokens(instruct_token_ids)
        causal_mask = torch.tril(torch.ones((1, seq_len, seq_len), device=device, dtype=torch.bool))
        hidden, _ = self.lm.llm.forward_one_step(embeds, masks=causal_mask, cache=None)
        return self.depth_injector.encode_from_hidden_states(hidden, instruct_token_ids, lengths=instruct_token_len)

    def forward_unistream_logits(
        self,
        instruct_ids: torch.Tensor,
        instruct_len: torch.Tensor,
        lm_Embeddings: torch.Tensor,
        lm_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute decoder logits under active Delivery-Depth Injection."""
        if self.enable_depth_injector and self.depth_injector is not None:
            z = self.compute_intent_vector(instruct_ids, instruct_len)
            self.depth_injector.set_active_intent(z)
        try:
            hidden, _ = self.lm.llm(lm_Embeddings, lm_mask)
            return self.lm.llm_decoder(hidden)
        finally:
            if self.depth_injector is not None:
                self.depth_injector.clear_active_intent()

    def training_step(
        self,
        pos_instruct_ids: torch.Tensor,
        pos_instruct_len: torch.Tensor,
        pos_lm_embeds: torch.Tensor,
        pos_lm_mask: torch.Tensor,
        pos_targets: torch.Tensor,
        neg_instruct_ids: Optional[torch.Tensor] = None,
        neg_instruct_len: Optional[torch.Tensor] = None,
        neg_lm_embeds: Optional[torch.Tensor] = None,
        neg_lm_mask: Optional[torch.Tensor] = None,
        neg_targets: Optional[torch.Tensor] = None,
        eligible_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute one joint training step with factual AR loss and counterfactual ranking."""
        pos_logits = self.forward_unistream_logits(pos_instruct_ids, pos_instruct_len, pos_lm_embeds, pos_lm_mask)
        if not self.enable_cf_ranking or neg_lm_embeds is None:
            from src.planner.counterfactual_ranking import length_normalized_speech_nll
            loss_ar = length_normalized_speech_nll(pos_logits, pos_targets).mean()
            return {"loss": loss_ar, "loss_ar": loss_ar.detach()}

        neg_logits = self.forward_unistream_logits(
            neg_instruct_ids,
            neg_instruct_len,
            neg_lm_embeds,
            neg_lm_mask if neg_lm_mask is not None else pos_lm_mask,
        )
        return self.cf_criterion(
            factual_logits=pos_logits,
            counterfactual_logits=neg_logits,
            factual_targets=pos_targets,
            counterfactual_targets=neg_targets,
            eligible_mask=eligible_mask,
        )
