#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native-Condition Emotion Transport Networks for PATHOS-TTS.

Defines the residual speaker-condition warp modules operating in the native
192-dimensional CAM++ space (Equation 2 & Supplementary Section 7.1):
  - `SpkEmotionWarp` (D0): compact 2-layer MLP (~0.3M params).
  - `SpkEmotionWarpDeep` (Deep): 4-block pre-normalized residual MLP (width=1024,
    tag_dim=64, 8.87M params) adopted in the main paper.
  - `SpkEmotionWarpD1`: low-rank affect-subspace diagnostic variant.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = ["neutral", "happy", "sad", "angry", "surprised", "fearful", "disgusted"]
LABEL_TO_ID = {x: i for i, x in enumerate(LABELS)}
LABEL_CANON = {"surprise": "surprised", "unknown": "disgusted", "other": "disgusted"}


class SpkEmotionWarp(nn.Module):
    """Compact D0 emotion warp on 192-d CAM++ speaker embeddings (~0.3M params)."""

    def __init__(self, n_labels: int = 7, emb_dim: int = 192, tag_dim: int = 32, hidden_dim: int = 384):
        super().__init__()
        self.n_labels = int(n_labels)
        self.emb_dim = int(emb_dim)
        self.tag = nn.Embedding(self.n_labels, tag_dim)
        self.net = nn.Sequential(
            nn.Linear(emb_dim + tag_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        x = F.normalize(neutral_emb, dim=-1)
        ids = torch.clamp(label_id.long(), min=0, max=self.n_labels - 1)
        z = torch.cat([x, self.tag(ids)], dim=-1)
        delta = self.net(z)
        return F.normalize(x + delta, dim=-1)


class SpkEmotionWarpDeep(nn.Module):
    """Adopted Deep residual native-condition warp (width=1024, tag_dim=64, 4 blocks, 8.87M params)."""

    def __init__(
        self,
        n_labels: int = 7,
        emb_dim: int = 192,
        tag_dim: int = 64,
        hidden_dim: int = 1024,
        n_blocks: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_labels = int(n_labels)
        self.emb_dim = int(emb_dim)
        self.tag = nn.Embedding(self.n_labels, tag_dim)
        self.in_proj = nn.Linear(emb_dim + tag_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        for _ in range(int(n_blocks)):
            self.blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, emb_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        x = F.normalize(neutral_emb, dim=-1)
        ids = torch.clamp(label_id.long(), min=0, max=self.n_labels - 1)
        h = F.silu(self.in_proj(torch.cat([x, self.tag(ids)], dim=-1)))
        for blk in self.blocks:
            h = h + blk(h)
        delta = self.out(self.out_norm(h))
        return F.normalize(x + delta, dim=-1)


class SpkEmotionWarpD1(nn.Module):
    """Subspace-constrained diagnostic warp variant (restricts delta to span(P_aff))."""

    def __init__(
        self,
        n_labels: int = 7,
        emb_dim: int = 192,
        k: int = 32,
        tag_dim: int = 64,
        hidden_dim: int = 1024,
        n_blocks: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_labels = int(n_labels)
        self.emb_dim = int(emb_dim)
        self.k = int(k)
        self.tag = nn.Embedding(self.n_labels, tag_dim)
        self.P_aff = nn.Parameter(torch.zeros(emb_dim, self.k))
        self.in_proj = nn.Linear(self.k + tag_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        for _ in range(int(n_blocks)):
            self.blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, self.k)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, neutral_emb: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        x = F.normalize(neutral_emb, dim=-1)
        ids = torch.clamp(label_id.long(), min=0, max=self.n_labels - 1)
        a = x @ self.P_aff
        h = F.silu(self.in_proj(torch.cat([a, self.tag(ids)], dim=-1)))
        for blk in self.blocks:
            h = h + blk(h)
        da = self.out(self.out_norm(h))
        delta = da @ self.P_aff.T
        return F.normalize(x + delta, dim=-1)
