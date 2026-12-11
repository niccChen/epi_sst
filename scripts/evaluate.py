#!/usr/bin/env python3
"""
scripts/eval_global.py

Global evaluation in NORMALIZED space (no denormalization).

Usage:
    python scripts/eval_global.py \
        --run_name sup_ussthead_regime_fixed_onehot_notuning_nllonly_s42_20260219c \
        --config configs/sup_ussthead_regime.yaml
"""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import norm
import yaml


def _configure_streaming_stdio():
    """Force line-buffered stdio so logs stream in non-interactive shells."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True, write_through=True)
        except Exception:
            pass


_configure_streaming_stdio()

# Import the one packaged EPI-SST implementation.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src/episst"
sys.path.insert(0, str(SOURCE_ROOT))

# Import model utilities
from training.model_adapters import (
    augment_context_features,
    augment_region_id_feature,
    ensure_BHD,
    get_adapted_model,
    handle_multivariate_output,
    resolve_region_ids,
)

from models.prob_heads import DEFAULT_MIN_LOGVAR, DEFAULT_MAX_LOGVAR
from training.pipeline_config import (
    TRAIN_REQUIRED_CONFIG_KEYS,
    load_yaml_config,
    canonicalize_config_keys,
    resolve_pipeline_config,
    validate_required_keys,
)


TUNING_GUARD_FORBID_TEST_EVAL = "EPISST_FORBID_TEST_EVAL"
TUNING_GUARD_STRIP_TEST_KEYS = "EPISST_ENFORCE_NO_TEST_KEYS"


def _select_device() -> torch.device:
    requested = str(os.getenv("EPISST_DEVICE", "auto")).strip().lower()
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sanitize_output_tag(tag: str) -> str:
    cleaned = []
    for ch in str(tag):
        if ch.isalnum() or ch in {"_", "-"}:
            cleaned.append(ch)
        else:
            cleaned.append("_")
    return "".join(cleaned).strip("_")


# ============================================================================
# Config Loading
# ============================================================================

def _try_load_yaml(path: Path):
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return None


def load_run_config(args, run_dir: Path) -> dict:
    """Load and resolve current pipeline config for evaluation."""
    if args is not None and getattr(args, "config", None):
        raw = load_yaml_config(Path(args.config))
        raw = canonicalize_config_keys(raw)
        validate_required_keys(raw, TRAIN_REQUIRED_CONFIG_KEYS, source=str(args.config))
        return resolve_pipeline_config(raw)

    for name in ["hparams.yaml", "hparams.yml", "config.yaml", "config.yml"]:
        p = run_dir / name
        cfg = _try_load_yaml(p)
        if isinstance(cfg, dict):
            run_cfg = canonicalize_config_keys(cfg)
            # Older checkpoints did not persist every architecture switch (for
            # example use_renewal_transition) in hparams.yaml.  Rehydrate the
            # recorded training config first, then let run-specific hparams
            # override it.  Otherwise evaluation can silently instantiate a
            # different architecture while strict=False accepts the checkpoint.
            config_path_raw = run_cfg.get("config_path")
            if config_path_raw:
                config_path = Path(str(config_path_raw)).expanduser()
                if not config_path.is_absolute():
                    config_path = Path.cwd() / config_path
                if config_path.exists():
                    base_cfg = canonicalize_config_keys(load_yaml_config(config_path))
                    base_cfg.update(run_cfg)
                    run_cfg = base_cfg
                    print(f"  Rehydrated architecture config: {config_path}")
                else:
                    print(f"  ⚠️  Recorded config_path not found: {config_path}")
            return resolve_pipeline_config(run_cfg)

    raise RuntimeError(
        f"No config found for run '{run_dir.name}'. "
        "Expected --config or run_dir/hparams.yaml."
    )


def load_state_dict_from_checkpoint(ckpt_path: Path) -> dict:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        return state["state_dict"]
    if isinstance(state, dict) and "model" in state:
        return state["model"]
    if isinstance(state, dict) and all(isinstance(k, str) for k in state.keys()):
        return state
    raise RuntimeError("Checkpoint format not recognized")


def infer_hparams_from_state_dict(state_dict: dict) -> dict:
    inferred = {}

    sd = state_dict

    w = sd.get("encoder.embed.proj.weight")
    if isinstance(w, torch.Tensor) and w.ndim == 2:
        inferred["d_model"] = int(w.shape[0])
        inferred["patch_len"] = int(w.shape[1])

    layer_ids = set()
    for k in sd.keys():
        if "encoder.encoder.layers." in k:
            rest = k.split("encoder.encoder.layers.")[1]
            idx = rest.split(".", 1)[0]
            if idx.isdigit():
                layer_ids.add(int(idx))
    if layer_ids:
        inferred["n_layers"] = int(max(layer_ids) + 1)

    w0 = sd.get("w0")
    if isinstance(w0, torch.Tensor) and w0.ndim >= 3:
        inferred["d_z"] = int(w0.shape[-1])
        inferred["use_latent_rollout"] = True
    else:
        h_to_w = sd.get("h_to_w.weight")
        if isinstance(h_to_w, torch.Tensor) and h_to_w.ndim == 2:
            inferred["d_z"] = int(h_to_w.shape[0])
            inferred["use_latent_rollout"] = True
        else:
            inferred["use_latent_rollout"] = False

    return inferred


def gaussian_nll_np(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    y_logvar: np.ndarray,
    min_logvar: float = DEFAULT_MIN_LOGVAR,
    max_logvar: float = DEFAULT_MAX_LOGVAR,
) -> float:
    y_logvar = np.clip(y_logvar, min_logvar, max_logvar)
    var = np.exp(y_logvar)
    nll = 0.5 * (
        np.log(2 * np.pi) + np.log(var + 1e-8) + ((y_true - y_mean) ** 2) / (var + 1e-8)
    )
    return float(np.mean(nll))


def calibration_score_symmetric(
    residuals: np.ndarray,
    scale: np.ndarray,
    ppf_fn,
    n_levels: int = 99,
) -> float:
    """
    Calibration score over c in {0.01, ..., 0.99}.
    This matches the discrete averaging form commonly used with Eq.12-style CS.
    """
    cs_sum = 0.0
    for c_int in range(1, n_levels + 1):
        c = c_int / 100.0
        q_c = ppf_fn((1.0 + c) / 2.0)
        k_c = np.mean(residuals <= q_c * scale)
        cs_sum += abs(k_c - c)
    return float(cs_sum / n_levels)


def _extract_output_array(output, input_shape: tuple[int, ...]) -> np.ndarray:
    if output is None:
        raise RuntimeError("Model output missing required prediction tensor")
    output = handle_multivariate_output(output, input_shape, 0, False)
    output = ensure_BHD(output)
    return output.detach().cpu().numpy()


def _collect_region_predictions(
    model,
    X_region: torch.Tensor,
    Y_region: torch.Tensor,
    device: torch.device,
    batch_size: int,
    is_probabilistic: bool,
):
    region_loader = DataLoader(
        TensorDataset(X_region, Y_region),
        batch_size=batch_size,
        shuffle=False,
    )

    region_preds = []
    region_trues = []
    region_logvars = []

    for xb, yb in region_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        out = model(xb)

        if isinstance(out, dict):
            mean = _extract_output_array(out.get("traj", out.get("pred", out.get("mean"))), tuple(xb.shape))
            region_preds.append(mean)

            if is_probabilistic:
                logvar = _extract_output_array(
                    out.get("unct", out.get("uncertainty", out.get("logvar"))),
                    tuple(xb.shape),
                )
                if logvar is not None:
                    region_logvars.append(logvar)
        else:
            region_preds.append(_extract_output_array(out, tuple(xb.shape)))

        region_trues.append(ensure_BHD(yb).detach().cpu().numpy())

    y_pred = np.concatenate(region_preds, axis=0)
    y_true = np.concatenate(region_trues, axis=0)
    y_logvar = np.concatenate(region_logvars, axis=0) if region_logvars else None
    return y_pred, y_true, y_logvar


def _resolve_eval_region_num_classes(model_cfg: dict, region_ids) -> int:
    cfg_n = int(model_cfg.get("region_id_num_classes", 0) or 0)
    if cfg_n > 0:
        return cfg_n

    rid_arr = region_ids.detach().cpu().numpy() if isinstance(region_ids, torch.Tensor) else np.asarray(region_ids)
    return int(max(int(np.max(rid_arr)), 1) + 1)


def _apply_eval_feature_transforms(model_cfg: dict, X_eval: torch.Tensor, region_ids) -> torch.Tensor:
    region_id_feature_mode = str(model_cfg.get("region_id_feature_mode", "one_hot")).lower().strip()
    if region_id_feature_mode not in {"scalar", "one_hot"}:
        raise ValueError(f"Invalid region_id_feature_mode: {region_id_feature_mode}")

    if bool(model_cfg.get("augment_context_features", False)):
        X_eval = augment_context_features(X_eval)
    if bool(model_cfg.get("augment_region_id_feature", False)):
        n_regions_feat = _resolve_eval_region_num_classes(model_cfg, region_ids)
        X_eval = augment_region_id_feature(
            X_eval,
            region_ids,
            n_regions=n_regions_feat,
            mode=region_id_feature_mode,
        )
        print(f"  Region-id feature mode: {region_id_feature_mode} (num_classes={n_regions_feat})")
    return X_eval


def _load_eval_bundle(bundle_path: str, split: str):
    try:
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"❌ Failed to load bundle: {e}")
        return None

    if os.environ.get(TUNING_GUARD_STRIP_TEST_KEYS, "0") == "1" and split in {"train", "val"}:
        removed = 0
        for key in (
            "X_test",
            "Y_test",
            "region_id_test",
            "region_ids_test",
            "test_region_id",
            "test_region_ids",
        ):
            if key in bundle:
                bundle.pop(key, None)
                removed += 1
        if removed > 0:
            print(f"[leakage_guard] removed {removed} test-related keys from loaded bundle.")
    return bundle


def _resolve_model_config(
    config: dict,
    run_hparams: dict,
    state_dict: dict,
    context_len: int,
    pred_len: int,
    Y_eval: torch.Tensor,
) -> dict:
    inferred = infer_hparams_from_state_dict(state_dict)
    model_cfg = dict(config)
    model_cfg.update(inferred)
    for key in (
        "augment_context_features",
        "augment_region_id_feature",
        "region_id_feature_mode",
        "region_id_num_classes",
        "batch_size",
        "d_z_ratio",
    ):
        if key in run_hparams:
            model_cfg[key] = run_hparams[key]
    model_cfg["seq_len"] = context_len
    model_cfg["pred_len"] = pred_len
    model_cfg["horizon"] = pred_len
    model_cfg["output_size"] = int(Y_eval.shape[-1])
    return model_cfg


def _save_eval_artifacts(
    run_dir: Path,
    artifact_suffix: str,
    results_path: Path,
    results: dict,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)

    y_pred_all = results.pop("_y_pred_all", None)
    y_true_all = results.pop("_y_true_all", None)
    y_logvar_all = results.pop("_y_logvar_all", None)

    if y_pred_all is not None:
        y_pred_path = run_dir / f"y_pred{artifact_suffix}.npy"
        np.save(y_pred_path, y_pred_all)
        print(f"✅ Saved: {y_pred_path} {y_pred_all.shape}")
    if y_true_all is not None:
        y_true_path = run_dir / f"y_true{artifact_suffix}.npy"
        np.save(y_true_path, y_true_all)
        print(f"✅ Saved: {y_true_path} {y_true_all.shape}")
    if y_logvar_all is not None:
        y_logvar_path = run_dir / f"y_logvar{artifact_suffix}.npy"
        np.save(y_logvar_path, y_logvar_all)
        print(f"✅ Saved: {y_logvar_path} {y_logvar_all.shape}")

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"✅ Saved: {results_path}")


# ============================================================================
# Global Metrics Computation (NORMALIZED SPACE - NO DENORM)
# ============================================================================

def compute_global_metrics(
    model,
    X_test,
    Y_test,
    region_ids,
    device,
    batch_size=32,
    is_probabilistic=True,
):
    """
    Compute global metrics in NORMALIZED space (no denormalization).
    Runs once (deterministic model produces same results each time).

    Returns:
        dict with RMSE, MAE, R², Cov68, Cov95, CRPS, NLL, CS, LS, z_std
    """

    if isinstance(region_ids, torch.Tensor):
        region_ids = region_ids.numpy()

    unique_region_ids = np.unique(region_ids)

    print(f"\n[eval] Running evaluation in NORMALIZED space...")
    print(f"  Total samples: {len(X_test)}")
    print(f"  Unique regions: {len(unique_region_ids)}")
    print(f"  Probabilistic: {is_probabilistic}")
    if is_probabilistic:
        print("  Predictive distribution: gaussian")

    y_pred_list = []
    y_true_list = []
    y_logvar_list = []

    model.eval()
    with torch.no_grad():
        for region_id in unique_region_ids:
            mask = (region_ids == region_id)
            X_region = X_test[mask]
            Y_region = Y_test[mask]
            if len(X_region) == 0:
                continue

            region_pred, region_true, region_logvar = _collect_region_predictions(
                model=model,
                X_region=X_region,
                Y_region=Y_region,
                device=device,
                batch_size=batch_size,
                is_probabilistic=is_probabilistic,
            )

            y_pred_list.append(region_pred)
            y_true_list.append(region_true)
            if is_probabilistic and region_logvar is not None:
                y_logvar_list.append(region_logvar)

    y_pred_bhd = np.concatenate(y_pred_list, axis=0)
    y_true_bhd = np.concatenate(y_true_list, axis=0)
    y_pred_all = y_pred_bhd.flatten()
    y_true_all = y_true_bhd.flatten()
    y_logvar_all = (
        np.concatenate(y_logvar_list, axis=0).flatten()
        if (is_probabilistic and len(y_logvar_list) > 0)
        else None
    )

    mask = np.isfinite(y_pred_all) & np.isfinite(y_true_all)
    if y_logvar_all is not None:
        mask = mask & np.isfinite(y_logvar_all)
    y_pred_all = y_pred_all[mask]
    y_true_all = y_true_all[mask]
    if y_logvar_all is not None:
        y_logvar_all = y_logvar_all[mask]

    rmse_global = np.sqrt(np.mean((y_pred_all - y_true_all) ** 2))
    mae_global = np.mean(np.abs(y_pred_all - y_true_all))
    ss_res = np.sum((y_pred_all - y_true_all) ** 2)
    ss_tot = np.sum((y_true_all - np.mean(y_true_all)) ** 2)
    r2_global = 1 - (ss_res / (ss_tot + 1e-8))

    results = {
        "global_RMSE": float(rmse_global),
        "global_MAE": float(mae_global),
        "global_R2": float(r2_global),
    }

    print(f"  RMSE: {rmse_global:.4f}, MAE: {mae_global:.4f}, R²: {r2_global:.4f}", end="")

    if y_logvar_all is not None:
        y_scale_all = np.exp(0.5 * y_logvar_all)
        y_logvar_bhd = np.concatenate(y_logvar_list, axis=0)
        y_scale_bhd = np.exp(0.5 * y_logvar_bhd)
        signed_residuals = y_true_all - y_pred_all
        residuals = np.abs(signed_residuals)

        q60 = float(norm.ppf((1.0 + 0.60) / 2.0))
        q68 = float(norm.ppf((1.0 + 0.68) / 2.0))
        q95 = float(norm.ppf((1.0 + 0.95) / 2.0))
        nll = gaussian_nll_np(y_true_all, y_pred_all, y_logvar_all)
        z = (y_true_all - y_pred_all) / (y_scale_all + 1e-8)
        crps_vals = y_scale_all * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        crps = float(np.mean(crps_vals))

        cov60 = float(np.mean(residuals <= q60 * y_scale_all))
        cov68 = float(np.mean(residuals <= q68 * y_scale_all))
        cov95 = float(np.mean(residuals <= q95 * y_scale_all))
        z_std = float(np.std(signed_residuals / (y_scale_all + 1e-8)))
        cs = calibration_score_symmetric(residuals, y_scale_all, norm.ppf, n_levels=99)

        bin_hw = 0.3
        upper_z = (y_true_all + bin_hw - y_pred_all) / (y_scale_all + 1e-8)
        lower_z = (y_true_all - bin_hw - y_pred_all) / (y_scale_all + 1e-8)
        bin_prob = norm.cdf(upper_z) - norm.cdf(lower_z)
        ls = float(np.mean(-np.log(np.clip(bin_prob, 1e-10, None))))

        results.update(
            {
                "global_Cov60": float(cov60),
                "global_Cov68": float(cov68),
                "global_Cov95": float(cov95),
                "global_CRPS": float(crps),
                "global_NLL": float(nll),
                "global_CS": float(cs),
                "global_LS": float(ls),
                "global_z_std": float(z_std),
                "global_z_convention": "z=(y_true-y_pred)/sigma",
                "global_predictive_dist": "gaussian",
            }
        )

        print(
            f", Cov60: {cov60:.4f}, Cov68: {cov68:.4f}, Cov95: {cov95:.4f}, "
            f"CRPS: {crps:.4f}, NLL: {nll:.4f}, CS: {cs:.4f}, LS: {ls:.4f}, z_std: {z_std:.4f}"
        )
    else:
        print()

    results["_y_pred_all"] = y_pred_all
    results["_y_true_all"] = y_true_all
    if y_logvar_all is not None:
        results["_y_logvar_all"] = y_logvar_all

    return results

def evaluate(args):
    """Main evaluation function"""
    device = _select_device()
    print(f"Using device: {device}\n")
    run_dir = Path("checkpoints") / args.run_name
    split = str(args.split).lower().strip()
    if split not in {"train", "val", "test"}:
        raise ValueError(f"--split must be one of train/val/test, got: {args.split}")
    if os.environ.get(TUNING_GUARD_FORBID_TEST_EVAL, "0") == "1" and split == "test":
        raise RuntimeError(
            "Leakage guard: test-split evaluation is forbidden in this process "
            f"(env {TUNING_GUARD_FORBID_TEST_EVAL}=1)."
        )
    suffix_parts = []
    if split != "test":
        suffix_parts.append(split)
    output_tag = str(args.output_tag).strip() if args.output_tag else ""
    if output_tag:
        suffix_parts.append(_sanitize_output_tag(output_tag))
    artifact_suffix = f"_{'_'.join(suffix_parts)}" if suffix_parts else ""
    results_path = run_dir / f"eval_global_normalized{artifact_suffix}.json"

    print("[1/4] Loading run config...")
    config = load_run_config(args, run_dir)
    if getattr(args, "bundle_override", None):
        config["path_raw"] = str(Path(args.bundle_override).expanduser().resolve())
    run_hparams = _try_load_yaml(run_dir / "hparams.yaml")
    if not isinstance(run_hparams, dict):
        run_hparams = {}
    else:
        run_hparams = canonicalize_config_keys(run_hparams)

    variance_reg_mode = str(run_hparams.get("variance_reg_mode", config.get("variance_reg_mode", "none")))
    variance_reg_lambda_sigma = float(run_hparams.get("lambda_sigma", config.get("lambda_sigma", 0.0)))
    variance_reg_m = float(
        run_hparams.get(
            "variance_reg_m_resolved",
            run_hparams.get(
                "variance_reg_m",
                config.get("variance_reg_m_resolved", config.get("variance_reg_m", 0.0)),
            ),
        )
    )
    variance_reg_m_strategy = str(run_hparams.get("variance_reg_m_strategy", config.get("variance_reg_m_strategy", "fixed")))

    model_type = str(config["model_type"])
    context_len = int(config["context_len"])
    pred_len = int(config["pred_len"])

    # Load bundle
    print("[2/4] Loading data bundle...")
    bundle_path = str(config["path_raw"])
    bundle = _load_eval_bundle(bundle_path, split=split)
    if bundle is None:
        return

    x_key = f"X_{split}"
    y_key = f"Y_{split}"
    if x_key not in bundle or y_key not in bundle:
        print(f"❌ Bundle missing split keys: {x_key}, {y_key}")
        return
    X_test = bundle[x_key].detach().cpu()
    Y_test = bundle[y_key].detach().cpu()
    region_ids = resolve_region_ids(bundle, split=split, n_samples=len(X_test))

    print(f"  ✅ Bundle: {bundle_path}")
    print(f"  ✅ Eval split: {split}")
    print(f"  ✅ {x_key}: {tuple(X_test.shape)}")
    print(f"  ✅ {y_key}: {tuple(Y_test.shape)}")

    if X_test.shape[1] != context_len:
        X_test = X_test[:, -context_len:, :]
    if Y_test.shape[1] != pred_len:
        Y_test = Y_test[:, :pred_len, :]

    # Load checkpoint
    print("\n[3/4] Loading checkpoint...")
    ckpt_path = run_dir / "best_model.pt"
    if not ckpt_path.exists():
        fallback = run_dir / "best.pt"
        if fallback.exists():
            ckpt_path = fallback
    if not ckpt_path.exists():
        print(f"❌ No checkpoint at {ckpt_path}")
        return

    try:
        state_dict = load_state_dict_from_checkpoint(ckpt_path)
        print(f"  ✅ Loaded: {ckpt_path}")
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        return

    # Build model config
    model_cfg = _resolve_model_config(
        config=config,
        run_hparams=run_hparams,
        state_dict=state_dict,
        context_len=context_len,
        pred_len=pred_len,
        Y_eval=Y_test,
    )
    X_test = _apply_eval_feature_transforms(model_cfg, X_test, region_ids)
    model_cfg["input_size"] = int(X_test.shape[-1])

    print(
        f"  Config: model_type={model_type}, d_model={model_cfg.get('d_model')}, "
        f"patch_len={model_cfg.get('patch_len')}, n_layers={model_cfg.get('n_layers')}, "
        f"d_z_ratio={model_cfg.get('d_z_ratio')}"
    )
    print(
        "  VarianceReg: "
        f"mode={variance_reg_mode}, lambda_sigma={variance_reg_lambda_sigma:.6g}, "
        f"m={variance_reg_m:.6g}"
    )

    try:
        model = get_adapted_model(model_type, model_cfg).to(device)
        load_message = model.load_state_dict(state_dict, strict=False)
        if load_message.missing_keys:
            print(
                f"  ⚠️  Checkpoint missing keys: {len(load_message.missing_keys)} "
                f"(first: {load_message.missing_keys[:5]})"
            )
        if load_message.unexpected_keys:
            print(
                f"  ⚠️  Checkpoint unexpected keys: {len(load_message.unexpected_keys)} "
                f"(first: {load_message.unexpected_keys[:5]})"
            )
        print(f"  ✅ Built: {model_type}")
    except Exception as e:
        print(f"❌ Failed to build model: {e}")
        import traceback
        traceback.print_exc()
        return

    is_prob = "prob" in model_type.lower()
    # Evaluate
    print("\n[4/4] Evaluating...")
    results = compute_global_metrics(
        model=model,
        X_test=X_test,
        Y_test=Y_test,
        region_ids=region_ids,
        device=device,
        batch_size=int(model_cfg.get("batch_size", 32)),
        is_probabilistic=is_prob,
    )
    results.update(
        {
            "global_variance_reg_mode": variance_reg_mode,
            "global_variance_reg_lambda_sigma": variance_reg_lambda_sigma,
            "global_variance_reg_m": variance_reg_m,
            "global_eval_split": split,
        }
    )
    
    # Print
    print("\n" + "="*70)
    print("GLOBAL METRICS (Normalized Space)")
    print("="*70)
    print(f"  RMSE:  {results['global_RMSE']:.4f}")
    print(f"  MAE:   {results['global_MAE']:.4f}")
    print(f"  R²:    {results['global_R2']:.4f}")
    
    if is_prob and 'global_Cov68' in results:
        if results.get("global_predictive_dist") == "gaussian":
            print("  Dist:  gaussian")
        print(f"  Cov60: {results['global_Cov60']:.4f}")
        print(f"  Cov68: {results['global_Cov68']:.4f}")
        print(f"  Cov95: {results['global_Cov95']:.4f}")
        print(f"  CRPS:  {results['global_CRPS']:.4f}")
        print(f"  NLL:   {results['global_NLL']:.4f}")
        print(f"  CS:    {results['global_CS']:.4f}")
        print(f"  LS:    {results['global_LS']:.4f}")
        if "global_z_std" in results:
            print(f"  z_std: {results['global_z_std']:.4f}")
    
    print("="*70)
    print("\nNote: metrics computed in normalized space")
    print("="*70)
    
    # Save
    _save_eval_artifacts(
        run_dir=run_dir,
        artifact_suffix=artifact_suffix,
        results_path=results_path,
        results=results,
    )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate with the single current global eval pipeline."
    )
    parser.add_argument("--run_name", type=str, required=True, help="Run directory under checkpoints/.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional pipeline config path. If omitted, uses run_dir/hparams.yaml.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Which bundle split to evaluate.",
    )
    parser.add_argument(
        "--output_tag",
        type=str,
        default="",
        help="Optional suffix tag for output artifact names.",
    )
    parser.add_argument(
        "--bundle_override",
        type=str,
        default=None,
        help="Optional dataset bundle path override for evaluation only.",
    )

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
