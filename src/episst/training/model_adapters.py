"""Shared model, preprocessing, and shape helpers for train/eval paths."""

from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn


def augment_context_features(X: torch.Tensor) -> torch.Tensor:
    """
    Add dynamic context channels:
      [x, dx, |dx|]
    """
    if X.ndim != 3:
        return X
    diff = torch.zeros_like(X)
    diff[:, 1:, :] = X[:, 1:, :] - X[:, :-1, :]
    absdiff = torch.abs(diff)
    return torch.cat([X, diff, absdiff], dim=-1)


def _coerce_region_ids(region_ids) -> torch.Tensor:
    if isinstance(region_ids, torch.Tensor):
        return region_ids.detach().cpu().long().view(-1)
    return torch.as_tensor(region_ids, dtype=torch.long).view(-1)


def augment_region_id_feature(
    X: torch.Tensor,
    region_ids,
    n_regions: int,
    mode: str = "one_hot",
) -> torch.Tensor:
    """Append the repeated region indicator in the Methods opening paragraph."""
    if X.ndim != 3 or region_ids is None:
        return X

    mode = str(mode).lower().strip()
    if mode not in {"scalar", "one_hot"}:
        raise ValueError(f"Unsupported region_id_feature_mode: {mode}")

    rid = _coerce_region_ids(region_ids)
    n_regions = int(max(1, n_regions))
    rid = torch.clamp(rid, min=0, max=n_regions - 1)

    if mode == "scalar":
        denom = max(1, n_regions - 1)
        rid_norm = (rid.float().view(-1, 1, 1) / float(denom)) * 2.0 - 1.0
        rid_feat = rid_norm.expand(-1, X.shape[1], 1).to(X.dtype)
    else:
        rid_onehot = torch.nn.functional.one_hot(rid, num_classes=n_regions).to(dtype=X.dtype)
        rid_feat = rid_onehot.unsqueeze(1).expand(-1, X.shape[1], -1)
    return torch.cat([X, rid_feat], dim=-1)


def resolve_region_ids(bundle: dict, split: str, n_samples: int) -> torch.Tensor:
    """Best-effort region-id lookup across common key variants."""
    candidates = [
        f"region_id_{split}",
        f"region_ids_{split}",
        f"{split}_region_id",
        f"{split}_region_ids",
    ]
    for key in candidates:
        if key in bundle:
            return _coerce_region_ids(bundle[key])
    return torch.zeros(int(n_samples), dtype=torch.long)


def ensure_BHD(x: Union[torch.Tensor, np.ndarray]) -> Union[torch.Tensor, np.ndarray]:
    """
    Ensure tensor is [B, H, D] format.
    
    [B, H] → [B, H, 1]
    [B, H, D] → [B, H, D]
    """
    if isinstance(x, np.ndarray):
        if x.ndim == 2:
            return x[..., None]
        return x
    
    if isinstance(x, torch.Tensor):
        if x.dim() == 2:
            return x.unsqueeze(-1)
        return x
    
    raise ValueError(f"Unexpected type: {type(x)}")


def handle_multivariate_output(
    output: torch.Tensor,
    input_shape: Tuple[int, ...],
    target_column: int = 0,
    is_probabilistic: bool = False,
) -> torch.Tensor:
    """
    Handle multivariate model outputs.
    
    Args:
        output: Model output tensor
        input_shape: Original input shape [B, L, D]
        target_column: Which column to extract (default 0)
        is_probabilistic: Whether this is mean/logvar
    
    Returns:
        Processed output [B, H, 1]
    """
    # If already univariate, return as-is
    if output.shape[-1] == 1:
        return output
    
    # Extract target column
    if output.dim() == 3:
        return output[..., target_column:target_column+1]
    
    return output


def get_adapted_model(model_type: str, config: dict) -> nn.Module:
    """
    Build model from type string and config.
    
    Args:
        model_type: Model identifier
        config: Dictionary with model hyperparameters
    
    Returns:
        Initialized model
    """
    model_type = model_type.lower().strip()
    if model_type not in {"patchtst_ssm_prob", "patchtst_ssm_point",
                          "patchtst_ssm_prob_anchored"}:
        raise ValueError(
            f"Unknown model type: {model_type}\n"
            "Supported: patchtst_ssm_prob, patchtst_ssm_point, patchtst_ssm_prob_anchored"
        )

    horizon = config.get("horizon", config.get("pred_len", 4))
    d_z_ratio = config.get("d_z_ratio", None)
    if d_z_ratio is not None:
        d_z_ratio = float(d_z_ratio)
        if d_z_ratio <= 0.0:
            d_z_ratio = None
    d_model_val = config.get("d_model", 64)

    shared_kwargs = dict(
        horizon=horizon,
        d_model=d_model_val,
        n_heads=config.get("n_heads", 4),
        n_layers=config.get("n_layers", config.get("e_layers", 2)),
        patch_len=config.get("patch_len", 4),
        stride=config.get("stride", 2),
        dropout=config.get("dropout", 0.1),
        ff_mult=config.get("ff_mult", 4),
        d_z_ratio=d_z_ratio,
        use_latent_rollout=config.get("use_latent_rollout", True),
        use_attention_conditioning=config.get("use_attention_conditioning", True),
        history_aggregation_mode=config.get("history_aggregation_mode", "self_attention"),
        memory_condition_mode=config.get("memory_condition_mode", "cross_attention"),
        use_phase_adaptive_fusion=config.get("use_phase_adaptive_fusion", False),
        phase_window=config.get("phase_window", 4),
        # Paper mapping: Methods ``Structured Horizon Coupling`` and Eq.
        # ``eq:renewal_mean``.  Disabling this switch gives the paper's free
        # neural-rollout ablation without allocating renewal parameters.
        use_renewal_transition=bool(config.get("use_renewal_transition", False)),
        renew_K=config.get("renew_K", 6),
        renew_Kd=config.get("renew_Kd", 6),
        renew_R_min=config.get("renew_R_min", 0.1),
        renew_R_max=config.get("renew_R_max", 4.0),
        renew_logR_step_cap=config.get("renew_logR_step_cap", 0.7),
        renew_eps_cap=config.get("renew_eps_cap", 0.3),
        renew_resid_cap=config.get("renew_resid_cap", 0.3),
        gen_kernel=config.get("gen_kernel", None),
        delay_kernel=config.get("delay_kernel", None),
        renew_learn_kernels=bool(config.get("renew_learn_kernels", False)),
        renew_independent_R=bool(config.get("renew_independent_R", False)),
    )

    if model_type in ("patchtst_ssm_prob", "patchtst_ssm_prob_anchored"):
        if model_type == "patchtst_ssm_prob_anchored":
            from models.PatchTST_SSM_RenewalAnchored import (
                PatchTST_SSM_RenewalAnchored as _ProbCls,
            )
            extra = dict(renew_i_init_cap=config.get("renew_i_init_cap", 0.5))
        else:
            from models.PatchTST_SSM_Renewal import PatchTST_SSM_Probabilistic as _ProbCls
            extra = {}

        backbone = _ProbCls(
            **shared_kwargs,
            **extra,
            uncertainty_act_out=config.get("uncertainty_act_out", True),
            learn_global_logvar_bias=config.get("learn_global_logvar_bias", True),
            init_global_logvar_bias=config.get("init_global_logvar_bias", 0.0),
            sigma_detach_from_backbone=config.get("sigma_detach_from_backbone", False),
            logvar_hard_clamp_output=config.get("logvar_hard_clamp_output", True),
            logvar_min=config.get("logvar_min", -10.0),
            logvar_max=config.get("logvar_max", 2.0),
        )
    else:
        from models.PatchTST_SSM_Renewal import PatchTST_SSM_Point
        backbone = PatchTST_SSM_Point(**shared_kwargs)

    return backbone
