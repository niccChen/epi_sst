#!/usr/bin/env python3
from __future__ import annotations

"""
Training script with proper heteroscedastic loss for probabilistic models,
plus YAML config support for hyperparameter sweeps.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import argparse
import csv
import hashlib
import os
import random
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import yaml
import sys


def _configure_streaming_stdio():
    """Force line-buffered stdio so logs stream in non-interactive shells."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True, write_through=True)
        except Exception:
            pass


_configure_streaming_stdio()

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src/episst"
sys.path.insert(0, str(SOURCE_ROOT))



def set_seed(seed: int):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[seed] Random seed set to {seed}")


def _resolve_abs_path(path_like) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p.resolve()
    return (Path.cwd() / p).resolve()


def _compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


from training.model_adapters import (
    augment_context_features,
    augment_region_id_feature,
    get_adapted_model,
)
from training.pipeline_config import (
    TRAIN_REQUIRED_CONFIG_KEYS,
    load_yaml_config,
    canonicalize_config_keys,
    resolve_pipeline_config,
    validate_required_keys,
    validate_hparams_completeness,
)
from models.prob_heads import gaussian_nll


SIGMA_PARAM_KEYS = (
    "emission_uncertainty",
    "global_logvar_bias",
)

# Fixed sigma-head LR ratio (sigma_lr = base_lr * ratio).
# Default preserves current-best behavior, but can be overridden for ablations:
#   EPISST_SIGMA_LR_RATIO_FIXED=1.0
SIGMA_LR_RATIO_FIXED = float(os.getenv("EPISST_SIGMA_LR_RATIO_FIXED", "0.131687242798"))


TUNING_GUARD_STRIP_TEST_KEYS = "EPISST_ENFORCE_NO_TEST_KEYS"


def _select_device() -> torch.device:
    requested = str(os.getenv("EPISST_DEVICE", "auto")).strip().lower()
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def split_sigma_params(model: nn.Module):
    """Split parameters into mean/trunk group and sigma-head group."""
    base_params = []
    sigma_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(key in name for key in SIGMA_PARAM_KEYS):
            sigma_params.append(p)
        else:
            base_params.append(p)
    return base_params, sigma_params


CALIBRATE_PARAM_NAMES = ("calibrate_log_scale", "calibrate_bias")


def _set_calibrate_trainable(model: nn.Module, trainable: bool) -> None:
    """Enable/disable the global renewal affine map without touching other heads."""
    found = []
    for name in CALIBRATE_PARAM_NAMES:
        param = getattr(model, name, None)
        if not isinstance(param, nn.Parameter):
            raise ValueError(
                f"Calibrate scheduling requested but model has no parameter {name!r}"
            )
        param.requires_grad_(bool(trainable))
        if not trainable:
            # The rebuilt optimizer no longer owns these parameters, so clear
            # warmup gradients explicitly instead of leaving stale diagnostics.
            param.grad = None
        found.append(name)
    print(
        f"[calibrate] {'trainable' if trainable else 'frozen'} parameters: "
        + ", ".join(found)
    )


def _calibrate_snapshot(model: nn.Module) -> tuple[float, float, bool]:
    log_scale = getattr(model, "calibrate_log_scale", None)
    bias = getattr(model, "calibrate_bias", None)
    if not isinstance(log_scale, torch.Tensor) or not isinstance(bias, torch.Tensor):
        return float("nan"), float("nan"), False
    scale = torch.nn.functional.softplus(log_scale.detach()).item()
    return float(scale), float(bias.detach().item()), not bool(log_scale.requires_grad)


GRADIENT_GROUPS = {
    "R": ("logR0_head", "dR_head", "R_head_indep"),
    "i_init": ("i_init",),
    "calibrate": CALIBRATE_PARAM_NAMES,
    "eps": ("eps_head",),
    "resid": ("resid_head",),
}


def _parameter_group_grad_norm(model: nn.Module, name_fragments: tuple[str, ...]) -> float:
    total_sq = 0.0
    for name, param in model.named_parameters():
        if param.grad is None or not any(fragment in name for fragment in name_fragments):
            continue
        grad = param.grad.detach()
        total_sq += float(torch.sum(grad * grad).item())
    return float(total_sq ** 0.5)


LOSS_TERM_PRINT_ORDER = (
    "total",
    "nll_raw",
    "nll_weighted",
    "reg_raw",
    "reg_weighted",
    "rsup_raw",
    "rsup_weighted",
    "mse_raw",
)


def _accumulate_loss_components(accumulator: dict, components: dict):
    """Accumulate scalar loss components across batches."""
    for key, value in components.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                continue
            scalar = float(value.detach().item())
        else:
            scalar = float(value)
        accumulator[key] = accumulator.get(key, 0.0) + scalar


def _mean_loss_components(accumulator: dict, count: int) -> dict:
    """Convert accumulated component sums to per-batch averages."""
    if count <= 0:
        return {}
    return {k: v / float(count) for k, v in accumulator.items()}


def _format_loss_components(components: dict) -> str:
    """Format loss component dictionary for concise epoch logging."""
    if not components:
        return "(none)"
    ordered = [k for k in LOSS_TERM_PRINT_ORDER if k in components]
    extras = sorted(k for k in components.keys() if k not in ordered)
    keys = ordered + extras
    return " | ".join(f"{k}={components[k]:.6f}" for k in keys)


def _component_value(components: dict, key: str, fallback: float) -> float:
    if not isinstance(components, dict):
        return float(fallback)
    value = components.get(key, fallback)
    try:
        return float(value)
    except Exception:
        return float(fallback)


class HeteroscedasticLoss(nn.Module):
    """Implement the paper's scale-regularized training objective.

    Paper mapping: Methods, ``Uncertainty-Scale Control``, Eq.
    ``eq:variance_regularization``.  ``nll`` is L_NLL; ``reg_raw`` is the
    minibatch mean of (ell - m)^2; and ``lambda_sigma`` is lambda.  The optional
    R-supervision branch is disabled in every released paper configuration and
    is therefore not part of the reported objective.
    """
    def __init__(
        self,
        point_loss_mode: str = "gaussian_nll",
        variance_reg_mode: str = "none",
        lambda_sigma: float = 0.0,
        variance_reg_m: float = 0.0,
        r_supervision_weight: float = 0.0,
        true_r_supervision: bool = False,
        true_r_level_weight: float = 1.0,
    ):
        super().__init__()
        self.point_loss_mode = str(point_loss_mode).lower().strip()
        self.variance_reg_mode = str(variance_reg_mode).lower().strip()
        self.lambda_sigma = float(lambda_sigma)
        self.variance_reg_m = float(variance_reg_m)
        # Auxiliary supervision pulling log R toward the observed growth signal.
        # 0.0 => term is never constructed, so existing runs are bit-identical.
        self.r_supervision_weight = float(r_supervision_weight)
        # When true_r_supervision is set and a per-window true R is supplied,
        # supervise log R directly against the known generative R (synthetic
        # only) instead of the observed-growth proxy. This has no target leakage
        # and controls both shape and level.
        self.true_r_supervision = bool(true_r_supervision)
        self.true_r_level_weight = float(true_r_level_weight)
        if self.point_loss_mode not in {"gaussian_nll", "mse"}:
            raise ValueError(f"Unsupported point_loss_mode: {point_loss_mode}")
        if self.variance_reg_mode not in {"none", "prior"}:
            raise ValueError(f"Unsupported variance_reg_mode: {variance_reg_mode}")
        if self.r_supervision_weight < 0.0:
            raise ValueError("r_supervision_weight must be >= 0")
        if self.true_r_level_weight < 0.0:
            raise ValueError("true_r_level_weight must be >= 0")

    def forward(self, output, target, return_components: bool = False, r_true=None):
        components = {} if return_components else None

        if isinstance(output, dict):
            mean = output["traj"]
            logvar = output.get("unct", torch.zeros_like(mean))
        else:
            if self.r_supervision_weight > 0.0:
                raise ValueError("R supervision requires dict output containing 'epi'")
            mse = nn.functional.mse_loss(output, target)
            if components is not None:
                components["mse_raw"] = mse.detach()
                components["total"] = mse.detach()
                return mse, components
            return mse

        if mean.shape[-1] != target.shape[-1]:
            mean = mean[..., : target.shape[-1]]
            logvar = logvar[..., : target.shape[-1]]

        nll = gaussian_nll(target, mean, logvar, reduction="mean")
        mse_raw = torch.mean((target - mean) ** 2)

        if self.point_loss_mode == "mse":
            nll_weighted = torch.zeros_like(nll)
            reg_raw = torch.zeros_like(nll)
            reg_weighted = torch.zeros_like(nll)
            total = mse_raw
        else:
            nll_weighted = nll
            if self.variance_reg_mode == "prior":
                reg_raw = torch.mean((logvar - self.variance_reg_m) ** 2)
            else:
                reg_raw = torch.zeros_like(nll)
            reg_weighted = self.lambda_sigma * reg_raw
            total = nll_weighted + reg_weighted

        rsup_raw = torch.zeros_like(nll)
        if self.r_supervision_weight > 0.0:
            if "epi" not in output:
                raise ValueError("R supervision requires model output['epi']")
            if self.true_r_supervision:
                if r_true is None:
                    raise ValueError("true_r_supervision=true requires an R_true batch tensor")
                rsup_raw = self._true_r_supervision(output["epi"], r_true, self.true_r_level_weight)
            else:
                rsup_raw = self._r_supervision(output["epi"], target)
        rsup_weighted = self.r_supervision_weight * rsup_raw
        total = total + rsup_weighted

        if components is not None:
            components["nll_raw"] = nll.detach()
            components["nll_weighted"] = nll_weighted.detach()
            components["reg_raw"] = reg_raw.detach()
            components["reg_weighted"] = reg_weighted.detach()
            components["mse_raw"] = mse_raw.detach()
            components["rsup_raw"] = rsup_raw.detach()
            components["rsup_weighted"] = rsup_weighted.detach()
            components["total"] = total.detach()
            return total, components
        return total

    @staticmethod
    def _true_r_supervision(epi: torch.Tensor, r_true: torch.Tensor, level_weight: float) -> torch.Tensor:
        """MSE of log R against the known generative R (synthetic only).

        Unlike the growth-correlation proxy, this supervises the actual
        reproduction number: it uses no future observation (r_true is a fixed
        generative parameter, not derived from the target), and it constrains
        both the trajectory shape and its level. The shape term is always on;
        the level term is weighted so the two can be traded off.
        """
        if epi.ndim < 3 or epi.shape[-1] < 2:
            raise ValueError(f"epi must have shape [B,H,>=2], got {tuple(epi.shape)}")
        R = epi[..., 1]                                        # (B, H)
        r_true = torch.as_tensor(r_true, device=R.device, dtype=R.dtype)
        if r_true.ndim == 3 and r_true.shape[-1] == 1:
            r_true = r_true[..., 0]
        if r_true.shape != R.shape:
            raise ValueError(
                f"R_true shape {tuple(r_true.shape)} does not match predicted R {tuple(R.shape)}"
            )
        if not torch.isfinite(r_true).all():
            raise ValueError("R_true contains non-finite values")
        if torch.any(r_true <= 0):
            raise ValueError("R_true must be strictly positive")
        log_R = torch.log(R.clamp_min(1e-6))
        log_true = torch.log(r_true)                            # (B, H)
        # shape: centered per window; level: per-window mean
        shape_err = (log_R - log_R.mean(dim=1, keepdim=True)) - (
            log_true - log_true.mean(dim=1, keepdim=True)
        )
        level_err = log_R.mean(dim=1) - log_true.mean(dim=1)
        return shape_err.pow(2).mean() + level_weight * level_err.pow(2).mean()

    @staticmethod
    def _r_supervision(epi: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Negative Pearson correlation between log R and observed growth.

        The forecasting loss alone leaves R unidentified: many R paths yield the
        same mean, so nothing pushes R toward the true reproduction number. The
        growth signal is present in the data (a plain first difference of the
        context attains corr ~0.55 with the true future R on synth_match, while
        the unsupervised model attains ~0.15), so this term simply asks R to
        track it.

        Correlation is invariant to scale and offset, which matters because the
        outcome is per-region z-scored: absolute units carry no information, only
        relative variation does.
        """
        R = epi[..., 1]                                        # (B, H)
        log_R = torch.log(R.clamp_min(1e-6))
        y = target[..., 0] if target.dim() == 3 else target    # (B, H)
        growth = y[:, 1:] - y[:, :-1]                          # (B, H-1)
        a = log_R[:, 1:].reshape(-1)                           # align to the step that produced growth
        b = growth.reshape(-1)
        if a.numel() < 2:
            return torch.zeros((), device=R.device, dtype=R.dtype)
        a = a - a.mean()
        b = b - b.mean()
        denom = a.norm() * b.norm()
        if float(denom) < 1e-12:
            return torch.zeros((), device=R.device, dtype=R.dtype)
        return -(a @ b) / denom                                # in [-1, 1]; minimized at corr=+1



class SupervisedWindowDataset(Dataset):
    """Dataset that returns X [L, D], Y [H, 1], and optionally R_true [H]."""
    def __init__(self, X, Y, R_true=None):
        if len(X) != len(Y):
            raise ValueError(f"X/Y row mismatch: {len(X)} != {len(Y)}")
        if R_true is not None and len(R_true) != len(X):
            raise ValueError(f"X/R_true row mismatch: {len(X)} != {len(R_true)}")
        self.X = X
        self.Y = Y
        self.R_true = R_true

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.R_true is not None:
            return self.X[idx], self.Y[idx], self.R_true[idx]
        return self.X[idx], self.Y[idx]


def _unpack_supervised_batch(batch):
    if not isinstance(batch, (list, tuple)):
        raise TypeError(f"Expected list/tuple batch, got {type(batch).__name__}")
    if len(batch) == 2:
        X, Y = batch
        return X, Y, None
    if len(batch) == 3:
        X, Y, R_true = batch
        return X, Y, R_true
    raise ValueError(f"Expected a 2- or 3-element supervised batch, got {len(batch)}")


def _run_epoch(
    model,
    data_loader,
    criterion,
    device,
    optimizer=None,
    track_components: bool = False,
):
    """Run one train or validation epoch and optionally return averaged loss components."""
    is_training = optimizer is not None
    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    batch_count = 0
    component_sums = {}

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for batch_idx, batch in enumerate(data_loader):
            try:
                X, Y, R_true = _unpack_supervised_batch(batch)
                X = X.to(device)
                Y = Y.to(device)
                if R_true is not None:
                    R_true = R_true.to(device=device, dtype=X.dtype)

                if is_training:
                    optimizer.zero_grad()

                out = model(X)
                loss_out = criterion(
                    out,
                    Y,
                    return_components=track_components,
                    r_true=R_true,
                )

                if track_components and isinstance(loss_out, tuple):
                    loss, batch_components = loss_out
                else:
                    loss = loss_out
                    batch_components = {}

                if track_components and isinstance(out, dict):
                    for key, value in out.get("diag", {}).items():
                        batch_components[f"diag_{key}"] = value

                if is_training:
                    loss.backward()
                    if track_components:
                        for key, fragments in GRADIENT_GROUPS.items():
                            batch_components[f"grad_norm_{key}"] = _parameter_group_grad_norm(
                                model, fragments
                            )
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                if track_components:
                    _accumulate_loss_components(component_sums, batch_components)

                total_loss += loss.item()
                batch_count += 1
            except Exception as e:
                if is_training and batch_idx < 2:
                    print(f"  ⚠️  Error in batch {batch_idx}: {str(e)[:120]}")
                continue

    if batch_count == 0:
        return float('nan'), {}
    return total_loss / batch_count, _mean_loss_components(component_sums, batch_count)


def train_epoch(model, train_loader, optimizer, criterion, device, track_components: bool = False):
    """Train one epoch and optionally return averaged loss components."""
    return _run_epoch(
        model,
        train_loader,
        criterion,
        device,
        optimizer=optimizer,
        track_components=track_components,
    )


def validate(model, val_loader, criterion, device, track_components: bool = False):
    """Validate model and optionally return averaged loss components."""
    return _run_epoch(
        model,
        val_loader,
        criterion,
        device,
        optimizer=None,
        track_components=track_components,
    )


def _load_training_bundle(path_raw: str) -> tuple[dict, Path, str]:
    bundle_path_abs = _resolve_abs_path(path_raw)
    if not bundle_path_abs.exists():
        raise FileNotFoundError(f"Dataset bundle not found: {bundle_path_abs}")

    bundle_sha256 = _compute_file_sha256(bundle_path_abs)
    print(f"\n[data] Loading bundle from {path_raw}...")
    print(f"[data] bundle_abs_path={bundle_path_abs}")
    print(f"[data] bundle_sha256={bundle_sha256}")

    bundle = torch.load(bundle_path_abs)
    if os.environ.get(TUNING_GUARD_STRIP_TEST_KEYS, "0") == "1":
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

    return bundle, bundle_path_abs, bundle_sha256


def _extract_train_val_tensors(bundle: dict, pred_len: int):
    X_train = bundle["X_train"]
    Y_train = bundle["Y_train"]
    X_val = bundle["X_val"]
    Y_val = bundle["Y_val"]
    region_id_train = bundle.get("region_id_train", None)
    region_id_val = bundle.get("region_id_val", None)

    print(f"  X_train: {X_train.shape}, Y_train: {Y_train.shape}")
    print(f"  X_val:   {X_val.shape},   Y_val:   {Y_val.shape}")

    if Y_train.shape[1] > pred_len:
        print(f"\n  ✅ Slicing Y from horizon {Y_train.shape[1]} to {pred_len}")
        Y_train = Y_train[:, :pred_len, :]
        Y_val = Y_val[:, :pred_len, :]
        print(f"  After slicing: Y_train {Y_train.shape}, Y_val {Y_val.shape}")

    return X_train, Y_train, X_val, Y_val, region_id_train, region_id_val


def _coerce_true_r_split(
    values,
    *,
    split: str,
    expected_rows: int,
    pred_len: int,
) -> torch.Tensor:
    array = np.asarray(values)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"true R {split} must have shape [N,H], got {array.shape}")
    if array.shape[0] != expected_rows:
        raise ValueError(
            f"true R {split} rows {array.shape[0]} != dataset rows {expected_rows}"
        )
    if array.shape[1] < pred_len:
        raise ValueError(
            f"true R {split} horizon {array.shape[1]} is shorter than pred_len={pred_len}"
        )
    array = array[:, :pred_len]
    if not np.isfinite(array).all():
        raise ValueError(f"true R {split} contains non-finite values")
    if np.any(array <= 0):
        raise ValueError(f"true R {split} must be strictly positive")
    return torch.as_tensor(array, dtype=torch.float32)


def _load_true_r_targets(args, *, train_rows: int, val_rows: int):
    if not (
        bool(getattr(args, "true_r_supervision", False))
        and float(getattr(args, "r_supervision_weight", 0.0)) > 0.0
    ):
        return None, None, None

    requested_path = str(getattr(args, "renew_true_r_path", "") or "").strip()
    if requested_path:
        true_r_path = requested_path
    else:
        bundle_path = Path(str(args.path_raw))
        dataset_prefix = bundle_path.name.split("_L", 1)[0]
        true_r_path = str(bundle_path.with_name(f"{dataset_prefix}_trueR.npz"))
    true_r_abs = _resolve_abs_path(true_r_path)
    if not true_r_abs.exists():
        raise FileNotFoundError(f"True-R supervision file not found: {true_r_abs}")

    with np.load(true_r_abs) as archive:
        missing = [split for split in ("train", "val") if split not in archive]
        if missing:
            raise KeyError(f"True-R archive {true_r_abs} is missing splits: {missing}")
        train = _coerce_true_r_split(
            archive["train"],
            split="train",
            expected_rows=train_rows,
            pred_len=int(args.pred_len),
        )
        val = _coerce_true_r_split(
            archive["val"],
            split="val",
            expected_rows=val_rows,
            pred_len=int(args.pred_len),
        )
    return train, val, true_r_abs


def _log_variance_reg(args) -> None:
    print(
        "[variance_reg] "
        f"mode={args.variance_reg_mode} | lambda_sigma={float(args.lambda_sigma):.6g} | "
        f"m={float(args.variance_reg_m):.6g}"
    )


def _apply_feature_transforms(
    X_train: torch.Tensor,
    X_val: torch.Tensor,
    region_id_train,
    region_id_val,
    args,
    effective_augment_region_id_feature: bool,
):
    if args.augment_context_features:
        X_train = augment_context_features(X_train)
        X_val = augment_context_features(X_val)
        print(f"\n  ✅ Augmented X features: X_train {X_train.shape}, X_val {X_val.shape}")

    region_id_num_classes = None
    if region_id_train is not None and region_id_val is not None:
        region_id_num_classes = int(
            max(int(region_id_train.max().item()), int(region_id_val.max().item())) + 1
        )

    if effective_augment_region_id_feature and region_id_train is not None and region_id_val is not None:
        n_regions = int(region_id_num_classes)
        X_train = augment_region_id_feature(
            X_train,
            region_id_train,
            n_regions=n_regions,
            mode=args.region_id_feature_mode,
        )
        X_val = augment_region_id_feature(
            X_val,
            region_id_val,
            n_regions=n_regions,
            mode=args.region_id_feature_mode,
        )
        print(
            f"\n  ✅ Added region-id feature ({args.region_id_feature_mode}): "
            f"X_train {X_train.shape}, X_val {X_val.shape}"
        )

    print(
        "[features] "
        f"augment_context_features={bool(args.augment_context_features)} | "
        f"augment_region_id_feature={bool(effective_augment_region_id_feature)} | "
        f"region_id_feature_mode={args.region_id_feature_mode} | "
        f"use_latent_rollout={bool(args.use_latent_rollout)} | "
        f"use_attention_conditioning={bool(args.use_attention_conditioning)} | "
        f"history_aggregation_mode={args.history_aggregation_mode} | "
        f"memory_condition_mode={args.memory_condition_mode} | "
        f"use_phase_adaptive_fusion={bool(args.use_phase_adaptive_fusion)} | "
        f"sigma_detach_from_backbone={bool(args.sigma_detach_from_backbone)} | "
        f"logvar_hard_clamp_output={bool(args.logvar_hard_clamp_output)}"
    )
    if region_id_num_classes is not None:
        print(f"[features] region_id_num_classes={int(region_id_num_classes)}")

    return X_train, X_val, region_id_num_classes


def _build_model_config(args) -> dict:
    return {
        "horizon": int(args.pred_len),
        "d_model": int(args.d_model),
        "n_heads": int(args.n_heads),
        "n_layers": int(args.n_layers),
        "patch_len": int(args.patch_len),
        "stride": int(args.stride),
        "dropout": float(args.dropout),
        "ff_mult": int(args.ff_mult),
        "d_z_ratio": float(args.d_z_ratio),
        "use_latent_rollout": bool(args.use_latent_rollout),
        "use_attention_conditioning": bool(args.use_attention_conditioning),
        "history_aggregation_mode": str(args.history_aggregation_mode),
        "memory_condition_mode": str(args.memory_condition_mode),
        "use_phase_adaptive_fusion": bool(args.use_phase_adaptive_fusion),
        "phase_window": int(args.phase_window),
        "use_renewal_transition": bool(args.use_renewal_transition),
        "renew_K": int(args.renew_K),
        "renew_Kd": int(args.renew_Kd),
        "renew_R_min": float(args.renew_R_min),
        "renew_R_max": float(args.renew_R_max),
        "renew_logR_step_cap": float(args.renew_logR_step_cap),
        "renew_eps_cap": float(args.renew_eps_cap),
        "renew_resid_cap": float(args.renew_resid_cap),
        "renew_i_init_cap": float(args.renew_i_init_cap),
        "renew_learn_kernels": bool(args.renew_learn_kernels),
        "renew_independent_R": bool(args.renew_independent_R),
        "uncertainty_act_out": bool(args.uncertainty_act_out),
        "learn_global_logvar_bias": bool(args.learn_global_logvar_bias),
        "init_global_logvar_bias": float(args.init_global_logvar_bias),
        "sigma_detach_from_backbone": bool(args.sigma_detach_from_backbone),
        "logvar_hard_clamp_output": bool(args.logvar_hard_clamp_output),
        "logvar_min": float(args.logvar_min),
        "logvar_max": float(args.logvar_max),
    }


def _maybe_load_init_checkpoint(model: nn.Module, init_checkpoint: str | None, device: torch.device) -> None:
    if not init_checkpoint:
        return

    init_path = Path(init_checkpoint)
    if not init_path.exists():
        raise FileNotFoundError(f"Init checkpoint not found: {init_path}")
    state_dict = torch.load(init_path, map_location=device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]
    model_state = model.state_dict()
    compatible_state = {}
    skipped_mismatch = []
    for k, v in state_dict.items():
        if k in model_state and tuple(model_state[k].shape) == tuple(v.shape):
            compatible_state[k] = v
        else:
            skipped_mismatch.append(k)
    load_msg = model.load_state_dict(compatible_state, strict=False)
    print(f"  Loaded init checkpoint: {init_path}")
    if skipped_mismatch:
        print(f"  [init] skipped shape-mismatch keys: {len(skipped_mismatch)}")
    if getattr(load_msg, "missing_keys", None):
        print(f"  [init] missing_keys: {len(load_msg.missing_keys)}")
    if getattr(load_msg, "unexpected_keys", None):
        print(f"  [init] unexpected_keys: {len(load_msg.unexpected_keys)}")


def _build_model(args, device: torch.device) -> tuple[nn.Module, dict]:
    print("\n[model] Creating model...")
    model_config = _build_model_config(args)
    model = get_adapted_model(args.model_type, model_config).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    _maybe_load_init_checkpoint(model, args.init_checkpoint, device)
    return model, model_config


def _build_loss(args, device: torch.device) -> nn.Module:
    criterion = HeteroscedasticLoss(
        point_loss_mode=args.point_loss_mode,
        variance_reg_mode=args.variance_reg_mode,
        lambda_sigma=args.lambda_sigma,
        variance_reg_m=args.variance_reg_m,
        r_supervision_weight=getattr(args, "r_supervision_weight", 0.0),
        true_r_supervision=bool(getattr(args, "true_r_supervision", False)),
        true_r_level_weight=float(getattr(args, "true_r_level_weight", 1.0)),
    ).to(device)
    print(f"\n[loss] point_loss_mode={args.point_loss_mode}")
    print(
        f"[loss] variance_reg={args.variance_reg_mode} | "
        f"lambda_sigma={float(args.lambda_sigma):.6g} | "
        f"m={float(args.variance_reg_m):.6g}"
    )
    rsw = float(getattr(args, "r_supervision_weight", 0.0))
    if rsw > 0.0:
        mode = "true R (MSE)" if bool(getattr(args, "true_r_supervision", False)) else "corr of log R vs observed growth"
        print(f"[loss] R supervision ({mode}) weight={rsw:.6g}")
    return criterion


def _build_optimizer(model: nn.Module, args):
    base_params, sigma_params = split_sigma_params(model)
    sigma_lr = float(args.lr) * float(SIGMA_LR_RATIO_FIXED)
    if len(sigma_params) > 0 and len(base_params) > 0:
        optimizer = torch.optim.Adam(
            [
                {"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": sigma_params, "lr": sigma_lr, "weight_decay": args.weight_decay},
            ]
        )
        print(
            f"[opt] base params: {len(base_params)} tensors @ lr={args.lr:.2e} | "
            f"sigma params: {len(sigma_params)} tensors @ lr={sigma_lr:.2e} "
            f"(fixed ratio={SIGMA_LR_RATIO_FIXED:.6g})"
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    return optimizer, sigma_lr


def _build_run_hparams(
    args,
    model_config: dict,
    bundle_path_abs: Path,
    bundle_sha256: str,
    region_id_num_classes,
    effective_augment_region_id_feature: bool,
    sigma_lr: float,
) -> dict:
    return {
        "run_name": str(args.run_name),
        "config_path": str(args.config),
        "path_raw": str(args.path_raw),
        "dataset_abs_path": str(bundle_path_abs),
        "dataset_sha256": str(bundle_sha256),
        "model_type": str(args.model_type),
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else "",
        "context_len": int(args.context_len),
        "pred_len": int(args.pred_len),
        "augment_context_features": bool(args.augment_context_features),
        "augment_region_id_feature": bool(effective_augment_region_id_feature),
        "augment_region_id_feature_requested": bool(args.augment_region_id_feature),
        "region_id_feature_mode": str(args.region_id_feature_mode),
        "region_id_num_classes": int(region_id_num_classes) if region_id_num_classes is not None else 0,
        "horizon": int(args.pred_len),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "sigma_lr_ratio_fixed": float(SIGMA_LR_RATIO_FIXED),
        "sigma_learning_rate_effective": float(sigma_lr),
        "log_loss_components": bool(args.log_loss_components),
        "patience": int(args.patience),
        "min_delta": float(args.min_delta),
        "seed": int(args.seed),
        "nll_dist": "gaussian",
        "nll_weight": float(args.nll_weight),
        "point_loss_mode": str(args.point_loss_mode),
        "early_stop_metric": str(args.early_stop_metric),
        "variance_reg_mode": str(args.variance_reg_mode),
        "use_latent_rollout": bool(args.use_latent_rollout),
        "use_attention_conditioning": bool(args.use_attention_conditioning),
        "history_aggregation_mode": str(args.history_aggregation_mode),
        "memory_condition_mode": str(args.memory_condition_mode),
        "use_phase_adaptive_fusion": bool(args.use_phase_adaptive_fusion),
        "phase_window": int(args.phase_window),
        "use_renewal_transition": bool(model_config["use_renewal_transition"]),
        "renew_K": int(model_config["renew_K"]),
        "renew_Kd": int(model_config["renew_Kd"]),
        "renew_R_min": float(model_config["renew_R_min"]),
        "renew_R_max": float(model_config["renew_R_max"]),
        "renew_logR_step_cap": float(model_config["renew_logR_step_cap"]),
        "renew_eps_cap": float(model_config["renew_eps_cap"]),
        "renew_resid_cap": float(model_config["renew_resid_cap"]),
        "renew_i_init_cap": float(model_config["renew_i_init_cap"]),
        "renew_learn_kernels": bool(model_config["renew_learn_kernels"]),
        "renew_independent_R": bool(model_config["renew_independent_R"]),
        "lambda_sigma": float(args.lambda_sigma),
        "variance_reg_m": float(args.variance_reg_m),
        "r_supervision_weight": float(getattr(args, "r_supervision_weight", 0.0)),
        "true_r_supervision": bool(getattr(args, "true_r_supervision", False)),
        "true_r_level_weight": float(getattr(args, "true_r_level_weight", 1.0)),
        "renew_true_r_path": str(getattr(args, "renew_true_r_path", "") or ""),
        "renew_calibrate_warmup_epochs": int(
            getattr(args, "renew_calibrate_warmup_epochs", 0)
        ),
        "variance_reg_m_strategy": str(args.variance_reg_m_strategy),
        "variance_reg_m_resolved": float(args.variance_reg_m),
        "uncertainty_act_out": bool(model_config["uncertainty_act_out"]),
        "learn_global_logvar_bias": bool(model_config["learn_global_logvar_bias"]),
        "init_global_logvar_bias": float(model_config["init_global_logvar_bias"]),
        "sigma_detach_from_backbone": bool(model_config["sigma_detach_from_backbone"]),
        "logvar_hard_clamp_output": bool(model_config["logvar_hard_clamp_output"]),
        "logvar_min": float(model_config["logvar_min"]),
        "logvar_max": float(model_config["logvar_max"]),
        "d_z_ratio": float(model_config["d_z_ratio"]),
        "d_model": int(model_config["d_model"]),
        "n_heads": int(model_config["n_heads"]),
        "n_layers": int(model_config["n_layers"]),
        "patch_len": int(model_config["patch_len"]),
        "stride": int(model_config["stride"]),
        "ff_mult": int(model_config["ff_mult"]),
        "dropout": float(model_config["dropout"]),
    }


def _initialize_history_file(ckpt_dir: Path) -> tuple[Path, list[str]]:
    history_fieldnames = [
        "epoch",
        "train_nll_raw",
        "train_reg_raw",
        "train_reg_weighted",
        "train_rsup_raw",
        "train_rsup_weighted",
        "train_total",
        "train_mse_raw",
        "val_nll_raw",
        "val_reg_raw",
        "val_reg_weighted",
        "val_rsup_raw",
        "val_rsup_weighted",
        "val_total",
        "val_mse_raw",
        "early_stop_score",
        "checkpoint_eligible",
        "calibrate_frozen",
        "calibrate_scale",
        "calibrate_bias",
        "train_R_mean",
        "train_R_frac_above1",
        "train_eps_abs_mean",
        "train_resid_abs_mean",
        "train_grad_norm_R",
        "train_grad_norm_i_init",
        "train_grad_norm_calibrate",
        "train_grad_norm_eps",
        "train_grad_norm_resid",
        "val_R_mean",
        "val_R_frac_above1",
        "val_eps_abs_mean",
        "val_resid_abs_mean",
    ]
    history_path = ckpt_dir / "epoch_loss_history.csv"
    with history_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history_fieldnames)
        writer.writeheader()
    return history_path, history_fieldnames


def main():

    parser = argparse.ArgumentParser(
        description="Train with the single current pipeline (config-driven)."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to pipeline YAML config (must satisfy current schema).",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        required=True,
        help="Run name under checkpoints/.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed override. Defaults to config seed.",
    )
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path to initialize weights.",
    )
    cli_args = parser.parse_args()

    raw_cfg = load_yaml_config(cli_args.config)
    raw_cfg = canonicalize_config_keys(raw_cfg)
    validate_required_keys(raw_cfg, TRAIN_REQUIRED_CONFIG_KEYS, source=str(cli_args.config))
    cfg = resolve_pipeline_config(raw_cfg)

    if cli_args.seed is not None:
        cfg["seed"] = int(cli_args.seed)

    # CLI overrides config; if CLI is not provided, fall back to config value.
    init_checkpoint = cli_args.init_checkpoint
    if init_checkpoint is None:
        init_checkpoint = cfg.get("init_checkpoint", None)

    runtime_cfg = dict(cfg)
    runtime_cfg.update(
        {
            "config": str(cli_args.config),
            "run_name": str(cli_args.run_name),
            "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
            # Keep compatibility with existing training loop field names.
            "lr": float(cfg["learning_rate"]),
        }
    )
    args = argparse.Namespace(**runtime_cfg)

    print(f"[config] Loaded current pipeline config: {args.config}")
    print(f"[config] run_name={args.run_name} | path_raw={args.path_raw}")

    set_seed(args.seed)

    device = _select_device()
    print(f"Device: {device}\n")
    
    print(f"[model] Model type: {args.model_type}")
    effective_augment_region_id_feature = bool(args.augment_region_id_feature)

    bundle, bundle_path_abs, bundle_sha256 = _load_training_bundle(args.path_raw)
    X_train, Y_train, X_val, Y_val, region_id_train, region_id_val = _extract_train_val_tensors(
        bundle=bundle,
        pred_len=int(args.pred_len),
    )
    _log_variance_reg(args)
    X_train, X_val, region_id_num_classes = _apply_feature_transforms(
        X_train=X_train,
        X_val=X_val,
        region_id_train=region_id_train,
        region_id_val=region_id_val,
        args=args,
        effective_augment_region_id_feature=effective_augment_region_id_feature,
    )

    R_true_train, R_true_val, true_r_abs = _load_true_r_targets(
        args,
        train_rows=int(X_train.shape[0]),
        val_rows=int(X_val.shape[0]),
    )
    if true_r_abs is not None:
        args.renew_true_r_path = str(true_r_abs)
        print(
            f"[loss] true-R supervision: loaded {true_r_abs} | "
            f"train={tuple(R_true_train.shape)} val={tuple(R_true_val.shape)}"
        )

    train_dataset = SupervisedWindowDataset(X_train, Y_train, R_true_train)
    val_dataset = SupervisedWindowDataset(X_val, Y_val, R_true_val)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model, model_config = _build_model(args, device)
    criterion = _build_loss(args, device)
    optimizer, sigma_lr = _build_optimizer(model, args)
    calibrate_warmup_epochs = int(getattr(args, "renew_calibrate_warmup_epochs", 0))
    if calibrate_warmup_epochs > 0:
        _set_calibrate_trainable(model, True)
        print(
            f"[calibrate] warmup epochs=1..{calibrate_warmup_epochs}; "
            f"freeze before epoch {calibrate_warmup_epochs + 1}; "
            "warmup checkpoints are ineligible"
        )
    
    ckpt_dir = Path("checkpoints") / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_hparams = _build_run_hparams(
        args=args,
        model_config=model_config,
        bundle_path_abs=bundle_path_abs,
        bundle_sha256=bundle_sha256,
        region_id_num_classes=region_id_num_classes,
        effective_augment_region_id_feature=effective_augment_region_id_feature,
        sigma_lr=sigma_lr,
    )
    validate_hparams_completeness(run_hparams)
    hparams_path = ckpt_dir / "hparams.yaml"

    def _save_hparams() -> None:
        with hparams_path.open("w") as f:
            yaml.safe_dump(run_hparams, f, sort_keys=True)

    _save_hparams()
    print(f"  Saved hparams: {hparams_path}")

    print("\n[train] Starting training")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}, WD: {args.weight_decay}\n")

    history_path, history_fieldnames = _initialize_history_file(ckpt_dir)

    best_epoch = 0
    best_val_loss = float("inf")
    best_observed_val_loss = float("inf")
    best_early_stop_score = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        if calibrate_warmup_epochs > 0 and epoch == calibrate_warmup_epochs + 1:
            _set_calibrate_trainable(model, False)
            optimizer, sigma_lr_after_freeze = _build_optimizer(model, args)
            if not np.isclose(float(sigma_lr_after_freeze), float(sigma_lr)):
                raise RuntimeError("sigma learning rate changed across Calibrate freeze")
            best_epoch = 0
            best_val_loss = float("inf")
            best_early_stop_score = float("inf")
            patience_counter = 0
            print(
                f"[calibrate] phase boundary at epoch {epoch}: optimizer rebuilt, "
                "early stopping reset, post-freeze checkpoint selection begins"
            )

        train_loss, train_components = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            track_components=True,
        )
        val_loss, val_components = validate(
            model,
            val_loader,
            criterion,
            device,
            track_components=True,
        )
        best_observed_val_loss = min(best_observed_val_loss, float(val_loss))

        train_nll_raw = _component_value(train_components, "nll_raw", train_loss)
        train_reg_raw = _component_value(train_components, "reg_raw", 0.0)
        train_reg_weighted = _component_value(train_components, "reg_weighted", 0.0)
        train_rsup_raw = _component_value(train_components, "rsup_raw", 0.0)
        train_rsup_weighted = _component_value(train_components, "rsup_weighted", 0.0)
        train_total = _component_value(train_components, "total", train_loss)
        train_mse_raw = _component_value(train_components, "mse_raw", 0.0)

        val_nll_raw = _component_value(val_components, "nll_raw", val_loss)
        val_reg_raw = _component_value(val_components, "reg_raw", 0.0)
        val_reg_weighted = _component_value(val_components, "reg_weighted", 0.0)
        val_rsup_raw = _component_value(val_components, "rsup_raw", 0.0)
        val_rsup_weighted = _component_value(val_components, "rsup_weighted", 0.0)
        val_total = _component_value(val_components, "total", val_loss)
        val_mse_raw = _component_value(val_components, "mse_raw", 0.0)

        stop_metric = str(args.early_stop_metric).lower().strip()
        if stop_metric == "val_mse":
            early_stop_score = float(val_mse_raw)
        else:
            early_stop_score = float(val_loss)

        checkpoint_eligible = bool(
            calibrate_warmup_epochs == 0 or epoch > calibrate_warmup_epochs
        )
        calibrate_scale, calibrate_bias, calibrate_frozen = _calibrate_snapshot(model)

        msg = (
            f"epoch {epoch:03d} | "
            f"train nll={train_nll_raw:.6f} reg={train_reg_weighted:.6f} "
            f"rsup={train_rsup_weighted:.6f} mse={train_mse_raw:.6f} total={train_total:.6f} | "
            f"val nll={val_nll_raw:.6f} reg={val_reg_weighted:.6f} "
            f"rsup={val_rsup_weighted:.6f} mse={val_mse_raw:.6f} total={val_total:.6f}"
        )
        if not checkpoint_eligible:
            msg += " | calibrate_warmup (checkpoint ineligible)"
        print(msg)
        print(
            f"  calibrate   | scale={calibrate_scale:.6f} | bias={calibrate_bias:.6f} "
            f"| frozen={calibrate_frozen}"
        )
        if bool(args.log_loss_components):
            print(f"  train_terms | {_format_loss_components(train_components)}")
            print(f"  val_terms   | {_format_loss_components(val_components)}")

        with history_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history_fieldnames)
            writer.writerow(
                {
                    "epoch": int(epoch),
                    "train_nll_raw": train_nll_raw,
                    "train_reg_raw": train_reg_raw,
                    "train_reg_weighted": train_reg_weighted,
                    "train_rsup_raw": train_rsup_raw,
                    "train_rsup_weighted": train_rsup_weighted,
                    "train_total": train_total,
                    "train_mse_raw": train_mse_raw,
                    "val_nll_raw": val_nll_raw,
                    "val_reg_raw": val_reg_raw,
                    "val_reg_weighted": val_reg_weighted,
                    "val_rsup_raw": val_rsup_raw,
                    "val_rsup_weighted": val_rsup_weighted,
                    "val_total": val_total,
                    "val_mse_raw": val_mse_raw,
                    "early_stop_score": early_stop_score,
                    "checkpoint_eligible": int(checkpoint_eligible),
                    "calibrate_frozen": int(calibrate_frozen),
                    "calibrate_scale": calibrate_scale,
                    "calibrate_bias": calibrate_bias,
                    "train_R_mean": _component_value(train_components, "diag_R_mean", float("nan")),
                    "train_R_frac_above1": _component_value(train_components, "diag_R_frac_above1", float("nan")),
                    "train_eps_abs_mean": _component_value(train_components, "diag_eps_abs_mean", float("nan")),
                    "train_resid_abs_mean": _component_value(train_components, "diag_resid_abs_mean", float("nan")),
                    "train_grad_norm_R": _component_value(train_components, "grad_norm_R", float("nan")),
                    "train_grad_norm_i_init": _component_value(train_components, "grad_norm_i_init", float("nan")),
                    "train_grad_norm_calibrate": _component_value(train_components, "grad_norm_calibrate", float("nan")),
                    "train_grad_norm_eps": _component_value(train_components, "grad_norm_eps", float("nan")),
                    "train_grad_norm_resid": _component_value(train_components, "grad_norm_resid", float("nan")),
                    "val_R_mean": _component_value(val_components, "diag_R_mean", float("nan")),
                    "val_R_frac_above1": _component_value(val_components, "diag_R_frac_above1", float("nan")),
                    "val_eps_abs_mean": _component_value(val_components, "diag_eps_abs_mean", float("nan")),
                    "val_resid_abs_mean": _component_value(val_components, "diag_resid_abs_mean", float("nan")),
                }
            )

        if not checkpoint_eligible:
            continue

        if early_stop_score < best_early_stop_score - float(args.min_delta):
            best_epoch = int(epoch)
            best_early_stop_score = float(early_stop_score)
            best_val_loss = float(val_loss)
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= int(args.patience):
                print(f"\nEarly stopping at epoch {epoch}")
                break

    def _finite_or_none(v: float):
        vv = float(v)
        if np.isfinite(vv):
            return vv
        return None

    run_hparams.update(
        {
            "best_epoch": int(best_epoch),
            "best_val_loss": _finite_or_none(best_val_loss),
            "best_observed_val_loss": _finite_or_none(best_observed_val_loss),
            "best_early_stop_score": _finite_or_none(best_early_stop_score),
            "early_stop_metric": str(args.early_stop_metric).lower().strip(),
            "calibrate_freeze_epoch": (
                int(calibrate_warmup_epochs + 1) if calibrate_warmup_epochs > 0 else 0
            ),
            "calibrate_optimizer_reset_after_freeze": bool(calibrate_warmup_epochs > 0),
            "calibrate_frozen_final": bool(_calibrate_snapshot(model)[2]),
            "calibrate_scale_final": _finite_or_none(_calibrate_snapshot(model)[0]),
            "calibrate_bias_final": _finite_or_none(_calibrate_snapshot(model)[1]),
        }
    )
    _save_hparams()

    print("\n✓ Training complete!")
    print(f"  Checkpoint: {ckpt_dir}")
    print(f"  Epoch history: {history_path}")
    print(f"  Best checkpoint epoch: {best_epoch}")
    print(f"  Best val_loss (checkpoint): {best_val_loss:.6f}")
    print(f"  Seed: {args.seed}")


if __name__ == "__main__":
    main()
