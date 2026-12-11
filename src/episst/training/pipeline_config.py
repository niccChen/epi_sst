"""Shared config schema/validation for the current train/eval pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from models.prob_heads import DEFAULT_MAX_LOGVAR, DEFAULT_MIN_LOGVAR


# Config fields that must be present in training YAML to avoid ambiguous runs.
TRAIN_REQUIRED_CONFIG_KEYS = (
    "path_raw",
    "model_type",
    "context_len",
    "pred_len",
    "augment_context_features",
    "augment_region_id_feature",
    "region_id_feature_mode",
    "epochs",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "patience",
    "min_delta",
    "seed",
    "nll_dist",
    "nll_weight",
    "variance_reg_mode",
    "use_latent_rollout",
    "uncertainty_act_out",
    "learn_global_logvar_bias",
    "init_global_logvar_bias",
    "sigma_detach_from_backbone",
    "logvar_hard_clamp_output",
    "logvar_min",
    "logvar_max",
    "d_model",
    "n_heads",
    "n_layers",
    "patch_len",
    "stride",
    "ff_mult",
    "dropout",
)


REQUIRED_HPARAM_RECORD_KEYS = tuple(TRAIN_REQUIRED_CONFIG_KEYS) + (
    "run_name",
    "init_checkpoint",
    "region_id_num_classes",
    "horizon",
    "point_loss_mode",
    "early_stop_metric",
    "lambda_sigma",
    "variance_reg_m",
    "variance_reg_m_strategy",
    "variance_reg_m_resolved",
    "r_supervision_weight",
    "true_r_level_weight",
    "renew_i_init_cap",
    "renew_calibrate_warmup_epochs",
    "use_attention_conditioning",
    "history_aggregation_mode",
    "memory_condition_mode",
    "use_phase_adaptive_fusion",
    "phase_window",
    "d_z_ratio",
)


DEFAULT_CONFIG = {
    "path_raw": "data/hosp_icu_L8_H4_perregion.pt",
    "model_type": "patchtst_ssm_prob",
    "context_len": 8,
    "pred_len": 4,
    "augment_context_features": False,
    "augment_region_id_feature": True,
    "region_id_feature_mode": "one_hot",
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "patience": 10,
    "min_delta": 1e-4,
    "seed": 42,
    "nll_dist": "gaussian",
    "nll_weight": 1.0,
    "point_loss_mode": "gaussian_nll",
    "early_stop_metric": "val_total",
    "variance_reg_mode": "none",
    "use_latent_rollout": True,
    "use_attention_conditioning": True,
    "history_aggregation_mode": "self_attention",
    "memory_condition_mode": "cross_attention",
    "use_phase_adaptive_fusion": False,
    "phase_window": 4,
    "use_renewal_transition": False,
    "renew_K": 6,
    "renew_Kd": 6,
    "renew_R_min": 0.1,
    "renew_R_max": 4.0,
    "renew_logR_step_cap": 0.7,
    "renew_eps_cap": 0.3,
    "renew_resid_cap": 0.3,
    "renew_learn_kernels": False,
    "renew_independent_R": False,
    "renew_i_init_cap": 0.5,
    "renew_calibrate_warmup_epochs": 0,
    "r_supervision_weight": 0.0,
    "true_r_supervision": False,
    "true_r_level_weight": 1.0,
    "renew_true_r_path": "",
    "lambda_sigma": 0.0,
    "variance_reg_m": 0.0,
    "variance_reg_m_strategy": "fixed",
    "uncertainty_act_out": True,
    "learn_global_logvar_bias": True,
    "init_global_logvar_bias": 0.0,
    "sigma_detach_from_backbone": False,
    "logvar_hard_clamp_output": False,
    "logvar_min": float(DEFAULT_MIN_LOGVAR),
    "logvar_max": float(DEFAULT_MAX_LOGVAR),
    "d_model": 64,
    "n_heads": 4,
    "n_layers": 2,
    "patch_len": 4,
    "stride": 2,
    "ff_mult": 4,
    "dropout": 0.1,
    "d_z_ratio": 0.0,
    "log_loss_components": True,
}


_ALIAS_TO_CANONICAL = {
    "lr": "learning_rate",
    "horizon": "pred_len",
    "context_length": "context_len",
    "prediction_length": "pred_len",
    "e_layers": "n_layers",
}


_BOOL_KEYS = {
    "augment_context_features",
    "augment_region_id_feature",
    "use_latent_rollout",
    "use_attention_conditioning",
    "use_phase_adaptive_fusion",
    "use_renewal_transition",
    "renew_learn_kernels",
    "renew_independent_R",
    "true_r_supervision",
    "uncertainty_act_out",
    "learn_global_logvar_bias",
    "sigma_detach_from_backbone",
    "logvar_hard_clamp_output",
    "log_loss_components",
    "true_r_supervision",
}

_INT_KEYS = {
    "context_len",
    "pred_len",
    "epochs",
    "batch_size",
    "seed",
    "patience",
    "n_heads",
    "n_layers",
    "patch_len",
    "stride",
    "ff_mult",
    "phase_window",
    "renew_K",
    "renew_Kd",
    "renew_calibrate_warmup_epochs",
}

_FLOAT_KEYS = {
    "learning_rate",
    "weight_decay",
    "min_delta",
    "nll_weight",
    "init_global_logvar_bias",
    "logvar_min",
    "logvar_max",
    "dropout",
    "lambda_sigma",
    "variance_reg_m",
    "d_z_ratio",
    "renew_R_min",
    "renew_R_max",
    "renew_logR_step_cap",
    "renew_eps_cap",
    "renew_resid_cap",
    "renew_i_init_cap",
    "r_supervision_weight",
    "true_r_level_weight",
}


_REGION_ID_FEATURE_MODES = ("scalar", "one_hot")
_NLL_DISTS = ("gaussian",)
_POINT_LOSS_MODES = ("gaussian_nll", "mse")
_EARLY_STOP_METRICS = ("val_total", "val_mse")
_VARIANCE_REG_MODES = ("none", "prior")
_VARIANCE_REG_M_STRATEGIES = ("fixed",)
_MODEL_TYPES = ("patchtst_ssm_prob", "patchtst_ssm_point", "patchtst_ssm_prob_anchored")
_HISTORY_AGGREGATION_MODES = ("self_attention", "mean_pool")
_MEMORY_CONDITION_MODES = ("cross_attention", "pooled_summary")


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "y", "on"}:
            return True
        if v in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"Cannot coerce to bool: {value!r}")


def load_yaml_config(path: str | Path) -> dict:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {cfg_path}")
    return data


def canonicalize_config_keys(raw_cfg: dict) -> dict:
    out = dict(raw_cfg)
    for alias, target in _ALIAS_TO_CANONICAL.items():
        if target not in out and alias in out:
            out[target] = out[alias]
    # Keep horizon aligned for downstream consumers expecting this field.
    if "pred_len" in out and "horizon" not in out:
        out["horizon"] = out["pred_len"]
    return out


def validate_required_keys(raw_cfg: dict, required_keys: tuple[str, ...], source: str) -> None:
    missing = [k for k in required_keys if k not in raw_cfg]
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(f"Missing required config keys in {source}: {joined}")


def _normalize_choice(value: Any, *, field_name: str, allowed: tuple[str, ...], error_message: str) -> str:
    normalized = str(value).lower().strip()
    if normalized not in allowed:
        raise ValueError(error_message)
    return normalized


def _require_explicit_keys(canonical_raw: dict, keys: tuple[str, ...], error_message: str) -> None:
    missing = [k for k in keys if k not in canonical_raw]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{error_message}: {joined}")


def _validate_variance_reg_config(cfg: dict, canonical_raw: dict) -> None:
    if cfg["variance_reg_mode"] == "none":
        cfg["lambda_sigma"] = 0.0
        return

    # mode == "prior"
    _require_explicit_keys(
        canonical_raw,
        ("lambda_sigma", "variance_reg_m"),
        "variance_reg_mode=prior requires explicit lambda_sigma and variance_reg_m",
    )
    if cfg["lambda_sigma"] <= 0.0:
        raise ValueError("lambda_sigma must be > 0 when variance_reg_mode=prior")


def _validate_r_supervision_config(cfg: dict) -> None:
    if cfg["r_supervision_weight"] < 0.0:
        raise ValueError("r_supervision_weight must be >= 0")
    if cfg["true_r_level_weight"] < 0.0:
        raise ValueError("true_r_level_weight must be >= 0")
    if cfg["r_supervision_weight"] > 0.0 and not cfg["use_renewal_transition"]:
        raise ValueError(
            "r_supervision_weight > 0 requires use_renewal_transition=true"
        )


def _validate_calibrate_schedule(cfg: dict) -> None:
    warmup = int(cfg["renew_calibrate_warmup_epochs"])
    if warmup < 0:
        raise ValueError("renew_calibrate_warmup_epochs must be >= 0")
    if warmup == 0:
        return
    if not cfg["use_renewal_transition"]:
        raise ValueError(
            "renew_calibrate_warmup_epochs > 0 requires use_renewal_transition=true"
        )
    if warmup >= int(cfg["epochs"]):
        raise ValueError(
            "renew_calibrate_warmup_epochs must be smaller than epochs so a "
            "post-freeze checkpoint can be selected"
        )


def resolve_pipeline_config(raw_cfg: dict) -> dict:
    canonical_raw = canonicalize_config_keys(raw_cfg)
    cfg = dict(DEFAULT_CONFIG)
    for key, value in canonical_raw.items():
        if key in DEFAULT_CONFIG:
            cfg[key] = value

    for key in _BOOL_KEYS:
        cfg[key] = _as_bool(cfg[key])
    for key in _INT_KEYS:
        cfg[key] = int(cfg[key])
    for key in _FLOAT_KEYS:
        cfg[key] = float(cfg[key])

    cfg["region_id_feature_mode"] = _normalize_choice(
        cfg["region_id_feature_mode"],
        field_name="region_id_feature_mode",
        allowed=_REGION_ID_FEATURE_MODES,
        error_message="region_id_feature_mode must be one of [scalar, one_hot]",
    )
    cfg["nll_dist"] = _normalize_choice(
        cfg["nll_dist"],
        field_name="nll_dist",
        allowed=_NLL_DISTS,
        error_message="nll_dist must be 'gaussian'",
    )
    cfg["point_loss_mode"] = _normalize_choice(
        cfg.get("point_loss_mode", "gaussian_nll"),
        field_name="point_loss_mode",
        allowed=_POINT_LOSS_MODES,
        error_message="point_loss_mode must be one of [gaussian_nll, mse]",
    )
    cfg["early_stop_metric"] = _normalize_choice(
        cfg.get("early_stop_metric", "val_total"),
        field_name="early_stop_metric",
        allowed=_EARLY_STOP_METRICS,
        error_message="early_stop_metric must be one of [val_total, val_mse]",
    )
    cfg["variance_reg_mode"] = _normalize_choice(
        cfg["variance_reg_mode"],
        field_name="variance_reg_mode",
        allowed=_VARIANCE_REG_MODES,
        error_message="variance_reg_mode must be one of [none, prior]",
    )
    cfg["history_aggregation_mode"] = _normalize_choice(
        cfg.get("history_aggregation_mode", "self_attention"),
        field_name="history_aggregation_mode",
        allowed=_HISTORY_AGGREGATION_MODES,
        error_message="history_aggregation_mode must be one of [self_attention, mean_pool]",
    )
    cfg["memory_condition_mode"] = _normalize_choice(
        cfg.get("memory_condition_mode", "cross_attention"),
        field_name="memory_condition_mode",
        allowed=_MEMORY_CONDITION_MODES,
        error_message="memory_condition_mode must be one of [cross_attention, pooled_summary]",
    )
    cfg["variance_reg_m_strategy"] = "fixed"

    cfg["horizon"] = int(cfg["pred_len"])
    cfg["path_raw"] = str(cfg["path_raw"])
    cfg["renew_true_r_path"] = str(cfg.get("renew_true_r_path", "") or "")
    cfg["model_type"] = _normalize_choice(
        cfg["model_type"],
        field_name="model_type",
        allowed=_MODEL_TYPES,
        error_message=("model_type must be patchtst_ssm_prob, patchtst_ssm_point "
                       "or patchtst_ssm_prob_anchored"),
    )

    if cfg["model_type"] == "patchtst_ssm_point":
        cfg["point_loss_mode"] = "mse"
        cfg["nll_weight"] = 1.0

    if cfg["nll_weight"] <= 0.0:
        raise ValueError("nll_weight must be > 0")
    if cfg["d_z_ratio"] < 0.0:
        raise ValueError("d_z_ratio must be >= 0")
    _validate_variance_reg_config(cfg, canonical_raw)
    _validate_r_supervision_config(cfg)
    _validate_calibrate_schedule(cfg)
    return cfg


def validate_hparams_completeness(hparams: dict) -> None:
    missing = [k for k in REQUIRED_HPARAM_RECORD_KEYS if k not in hparams]
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(f"hparams.yaml missing required keys: {joined}")
