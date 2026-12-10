#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Delivery-Depth Injector for PATHOS-TTS Speech-Token Planner.

Implements Equations (6)-(7) of the main paper and Supplementary Section 6:
  1. Separately passes instruction tokens through the shared causal planner
     (up to `<|endofprompt|>`, token id 151646) without text or speech tokens.
  2. Reads the final-layer hidden state s_EOP of `<|endofprompt|>` and encodes
     it into an 896-d delivery-intent vector z = Enc_omega(s_EOP) via:
       LayerNorm(d) -> Linear(d, d) -> GELU -> Linear(d, d) -> Linear(d, d).
  3. Modulates the final 8 transformer decoder blocks (layers 16..23 under
     zero-based indexing for a 24-layer Qwen2 planner) via gated AdaLN-inspired
     affine modulation:
       h_l <- h_l + tanh(g_l) * (gamma_l(z) * h_l + beta_l(z))
     where gamma_l and beta_l are independent linear projections initialized to
     zero, and each scalar gate g_l is initialized to 0.1. Because gamma_l and
     beta_l start at zero, the modulation is an exact identity mapping at step 0.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence
import torch
import torch.nn as nn


ENDOFPROMPT_TOKEN_ID = 151646


class IntentEncoder(nn.Module):
    """Encodes the terminal `<|endofprompt|>` hidden state s_EOP into z."""

    def __init__(self, hidden_size: int = 896):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.norm = nn.LayerNorm(self.hidden_size)
        self.fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_size, self.hidden_size)
        self.proj = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, s_eop: torch.Tensor) -> torch.Tensor:
        """s_eop: [B, hidden_size] -> z: [B, hidden_size]."""
        h = self.norm(s_eop)
        h = self.fc2(self.act(self.fc1(h)))
        return self.proj(h)


class BlockAffineModulator(nn.Module):
    """Per-block gated affine modulation: h + tanh(g) * (gamma(z) * h + beta(z))."""

    def __init__(self, hidden_size: int = 896, gate_init: float = 0.1):
        super().__init__()
        self.gamma = nn.Linear(hidden_size, hidden_size)
        self.beta = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, hidden_states: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """hidden_states: [B, T, D], z: [B, D] -> modulated [B, T, D]."""
        scale = self.gamma(z).unsqueeze(1)  # [B, 1, D]
        shift = self.beta(z).unsqueeze(1)   # [B, 1, D]
        g = torch.tanh(self.gate).to(hidden_states.dtype)
        return hidden_states + g * (scale * hidden_states + shift)


class DeliveryDepthInjector(nn.Module):
    """ Attaches `<|endofprompt|>` intent encoding and deep-block hooks to Qwen2/CosyVoice3LM."""

    def __init__(
        self,
        hidden_size: int = 896,
        num_layers: int = 24,
        modulated_layers: Optional[Sequence[int]] = None,
        gate_init: float = 0.1,
        eop_token_id: int = ENDOFPROMPT_TOKEN_ID,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        if modulated_layers is None:
            modulated_layers = list(range(self.num_layers - 8, self.num_layers))
        self.modulated_layers: List[int] = [int(i) for i in modulated_layers]
        self.eop_token_id = int(eop_token_id)

        self.encoder = IntentEncoder(self.hidden_size)
        self.modulators = nn.ModuleDict({
            str(layer_idx): BlockAffineModulator(self.hidden_size, gate_init=gate_init)
            for layer_idx in self.modulated_layers
        })
        self._active_z: Optional[torch.Tensor] = None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

    def set_active_intent(self, z: Optional[torch.Tensor]) -> None:
        """Set or clear the current batch's intent representation z ([B, D])."""
        self._active_z = z

    def clear_active_intent(self) -> None:
        self._active_z = None

    def register_on_decoder_layers(self, layers: Iterable[nn.Module]) -> None:
        """Attach forward hooks to the specified transformer decoder blocks."""
        self.remove_hooks()
        layer_list = list(layers)
        for idx in self.modulated_layers:
            if idx < 0 or idx >= len(layer_list):
                raise IndexError(f"Modulated layer index {idx} out of range (0..{len(layer_list) - 1})")
            modulator = self.modulators[str(idx)]

            def _make_hook(mod: BlockAffineModulator):
                def _hook(_module, _inputs, output):
                    if self._active_z is None:
                        return output
                    if isinstance(output, tuple):
                        h = output[0]
                        h_mod = mod(h, self._active_z.to(device=h.device, dtype=h.dtype))
                        return (h_mod,) + output[1:]
                    return mod(output, self._active_z.to(device=output.device, dtype=output.dtype))
                return _hook

            self._hooks.append(layer_list[idx].register_forward_hook(_make_hook(modulator)))

    def remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    @staticmethod
    def find_eop_positions(input_ids: torch.Tensor, eop_token_id: int = ENDOFPROMPT_TOKEN_ID,
                           lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Locate `<|endofprompt|>` index per row; fall back to last valid token."""
        batch_size, seq_len = input_ids.shape
        matches = (input_ids == int(eop_token_id))
        has_match = matches.any(dim=1)
        first_match = matches.int().argmax(dim=1)
        if lengths is not None:
            fallback = (lengths.to(input_ids.device).long() - 1).clamp(min=0, max=seq_len - 1)
        else:
            fallback = torch.full((batch_size,), seq_len - 1, device=input_ids.device, dtype=torch.long)
        return torch.where(has_match, first_match, fallback)

    def encode_from_hidden_states(
        self,
        final_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract s_EOP at `<|endofprompt|>` and compute z = Enc_omega(s_EOP)."""
        pos = self.find_eop_positions(input_ids, self.eop_token_id, lengths=lengths)
        batch_idx = torch.arange(final_hidden.size(0), device=final_hidden.device)
        s_eop = final_hidden[batch_idx, pos]  # [B, D]
        return self.encoder(s_eop)
