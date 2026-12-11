"""Minimal PatchTST encoder used for the paper's encoder memory.

Paper mapping: Methods, ``Structured Horizon Coupling``, paragraph
``Horizon-conditioned evidence``, and Fig. ``fig:model_overview``(A).
"""
from __future__ import annotations
import math
import torch
from torch import nn

class PatchEmbedding(nn.Module):
    """
    Slice each variable's sequence into patches, project to d_model, add sinusoidal PE.

    Paper mapping: Fig. ``fig:model_overview``(A), overlapping temporal
    patches and channel-independent encoding.

    Input:  x [B, L, D]  (L context length, D variables)
    Output: tokens [B*D, P, d_model], n_vars (D), n_patches (P)
    """
    def __init__(self, d_model: int, patch_len: int, stride: int, dropout: float):
        super().__init__()
        self.patch_len, self.stride, self.d_model = patch_len, stride, d_model
        self.proj = nn.Linear(patch_len, d_model)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _sinusoidal_pe(n_pos: int, d_model: int, device):
        pe = torch.zeros(n_pos, d_model, device=device)
        position = torch.arange(0, n_pos, dtype=torch.float, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe  # [P, d_model]

    def forward(self, x: torch.Tensor):
        # x: [B, L, D]
        B, L, D = x.shape
        if L < self.patch_len:
            raise ValueError(f"context_len ({L}) < patch_len ({self.patch_len})")

        # Rearrange to [B*D, L] so we can unfold each variable's sequence independently
        x_bdL = x.permute(0, 2, 1).contiguous().view(B * D, L)  # [B*D, L]

        # Sliding windows: [B*D, P, patch_len], where P = 1 + floor((L - patch_len)/stride)
        patches = x_bdL.unfold(dimension=1, size=self.patch_len, step=self.stride)  # [B*D, P, patch_len]

        # Project each patch to d_model and add sinusoidal PE
        tokens = self.proj(patches)  # [B*D, P, d_model]
        P = tokens.size(1)
        pe = self._sinusoidal_pe(P, self.d_model, tokens.device).unsqueeze(0)  # [1, P, d_model]
        tokens = self.drop(tokens + pe)
        return tokens, D, P


class PatchTSTEncoder(nn.Module):
    """
    Transformer encoder over per-variable patch tokens.

    Paper mapping: Methods, ``Horizon-conditioned evidence``; this module
    produces the patch-level memory E shown in Fig. ``fig:model_overview``(A).

    Returns memory features aggregated per variable and per patch position:
        F: [B, D, P, d_model]
    """
    def __init__(self, d_model=256, n_heads=8, n_layers=4, patch_len=16, stride=8, dropout=0.1, ff_mult=4):
        super().__init__()
        self.embed = PatchEmbedding(d_model, patch_len, stride, dropout)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                               dim_feedforward=ff_mult*d_model, dropout=dropout,
                                               batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.d_model = d_model

    def forward(self, x: torch.Tensor):
        # x: [B, L, D]
        tokens, n_vars, n_patches = self.embed(x)        # [B*D, P, d_model]
        mem = self.encoder(tokens)                       # [B*D, P, d_model]
        F = mem.view(-1, n_vars, n_patches, self.d_model)  # [B, D, P, d_model]
        return F, n_vars, n_patches
