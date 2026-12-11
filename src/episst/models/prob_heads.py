"""Gaussian emission helpers for EPI-SST.

Paper mapping: Methods, ``Uncertainty-Scale Control`` and Fig.
``fig:model_overview``(D--E).  The regularizer applied to this log variance is
implemented in ``scripts/train.py``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


# Keep uncertainty bounds consistent across model forward/train/eval.
DEFAULT_MIN_LOGVAR = -10.0
DEFAULT_MAX_LOGVAR = 2.0

_LOG_2PI = math.log(2.0 * math.pi)


class USSTUncertaintyHead(nn.Module):
    """Two-layer f_sigma head in the paper's direct predictive-scale path."""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None, act_out: bool = True):
        super().__init__()
        hidden = hidden_features if hidden_features is not None else in_features
        self.fc1 = nn.Linear(in_features, hidden, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, 1, bias=False)
        self.out_layer = nn.Softplus(beta=1.0) if act_out else nn.Identity()
        self.apply(self._weights_init)

    @staticmethod
    def _weights_init(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.0001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.out_layer(x)


def gaussian_nll(
    y: torch.Tensor,
    mean: torch.Tensor,
    logvar: torch.Tensor,
    reduction: str = "mean",
    min_logvar: float = DEFAULT_MIN_LOGVAR,
    max_logvar: float = DEFAULT_MAX_LOGVAR,
    var_floor: float = 1e-6,
) -> torch.Tensor:
    """Gaussian NLL for the factorized emission in the Methods overview.

    Paper mapping: the distribution p_theta stated at the start of Methods and
    the L_NLL term in Eq. ``eq:variance_regularization``.
    """
    logvar = torch.clamp(logvar, min=min_logvar, max=max_logvar)
    var = torch.exp(logvar).clamp_min(var_floor)
    nll = 0.5 * (_LOG_2PI + logvar + (y - mean) ** 2 / var)
    if reduction == "mean":
        return nll.mean()
    if reduction == "sum":
        return nll.sum()
    return nll
