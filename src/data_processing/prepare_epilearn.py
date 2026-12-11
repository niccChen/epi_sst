#!/usr/bin/env python3
"""Build the four paper datasets from user-supplied raw EpiLearn files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "selection_manifest.yaml"
FILE_STEMS = {
    "hospital": "hosp_icu",
    "deaths": "covid_deaths",
    "measles": "tycho_measles",
    "mumps": "tycho_mumps",
}


def _assert_same_model_data(rebuilt: dict[str, Any], released: dict[str, Any], label: str) -> None:
    tensor_keys = [
        f"{prefix}_{split}"
        for split in ("train", "val", "test")
        for prefix in ("X", "Y", "region_id")
    ]
    for key in tensor_keys:
        if not torch.equal(rebuilt[key], released[key]):
            raise RuntimeError(f"{label}: rebuilt {key} differs from the released bundle")
    if rebuilt["norm_stats"] != released["norm_stats"]:
        raise RuntimeError(f"{label}: rebuilt normalization statistics differ")
    boundary_fields = ("T_original", "T_keep", "T_train", "T_val", "T_test", "active")
    for region, values in rebuilt["trim_info"].items():
        if any(int(values[field]) != int(released["trim_info"][region][field])
               for field in boundary_fields):
            raise RuntimeError(f"{label}: rebuilt split/trim metadata differs for {region}")


def _interpolate(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    good = np.isfinite(values)
    if not good.any():
        return np.zeros_like(values)
    index = np.arange(values.size)
    return np.interp(index, index[good], values[good])


def _load_panel(spec: dict[str, Any], raw_root: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    source = torch.load(raw_root / spec["raw_file"], map_location="cpu", weights_only=False)
    if spec["raw_kind"] == "covid_panel":
        node_names = [str(name) for name in source["node_names"]]
        feature_idx = int(spec["feature_idx"])
        series = {
            name: source["x"][idx, :, feature_idx].detach().cpu().numpy()
            for idx, name in enumerate(node_names)
        }
        return series, node_names

    if not isinstance(source, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(source)}")
    frame = source.copy()
    frame["loc_type"] = frame["loc_type"].astype(str).str.strip().str.upper()
    frame["disease"] = frame["disease"].astype(str).str.strip().str.upper()
    frame["state"] = frame["state"].astype(str).str.strip()
    frame["epi_week"] = pd.to_numeric(frame["epi_week"], errors="coerce")
    frame["cases"] = pd.to_numeric(frame["cases"], errors="coerce")
    frame = frame[
        (frame["loc_type"] == "STATE")
        & (frame["disease"] == str(spec["disease"]).upper())
    ].dropna(subset=["epi_week"])
    frame["epi_week"] = frame["epi_week"].astype(np.int64)
    grouped = frame.groupby(["state", "epi_week"], as_index=False)["cases"].sum(min_count=1)
    pivot = grouped.pivot(index="state", columns="epi_week", values="cases")
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)
    pivot = pivot.loc[pivot.notna().any(axis=1)]
    node_names = [str(name) for name in pivot.index]
    return {name: pivot.loc[name].to_numpy(dtype=np.float64) for name in node_names}, node_names


def _windows(values: np.ndarray, context: int, horizon: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    total = context + horizon
    for start in range(max(0, len(values) - total + 1)):
        x_rows.append(values[start : start + context, None])
        y_rows.append(values[start + context : start + total, None])
    return x_rows, y_rows


def _build_dataset(
    dataset_id: str,
    spec: dict[str, Any],
    protocol: dict[str, Any],
    raw_root: Path,
    context: int,
    horizon: int,
) -> dict[str, Any]:
    panel, source_nodes = _load_panel(spec, raw_root)
    all_nodes = [str(name) for name in spec["all_node_names"]]
    if source_nodes != all_nodes:
        raise RuntimeError(f"{dataset_id}: raw node ordering/content differs from frozen manifest")

    active = [str(name) for name in spec["active_regions"]]
    split_x: dict[str, list[np.ndarray]] = {name: [] for name in ("train", "val", "test")}
    split_y: dict[str, list[np.ndarray]] = {name: [] for name in ("train", "val", "test")}
    split_ids: dict[str, list[int]] = {name: [] for name in ("train", "val", "test")}
    norm_stats: dict[str, dict[str, float]] = {}
    trim_info: dict[str, dict[str, int]] = {}

    tail_window = int(protocol["tail_window"])
    epsilon = float(protocol["tail_epsilon"])
    train_ratio = float(protocol["train_ratio"])
    val_ratio = float(protocol["val_ratio"])

    for name in active:
        region_id = all_nodes.index(name)
        raw_values = _interpolate(panel[name])
        nonzero = np.flatnonzero(np.abs(raw_values) > epsilon)
        if nonzero.size == 0:
            raise RuntimeError(f"{dataset_id}/{name}: selected region has no active observations")
        keep = min(raw_values.size, int(nonzero[-1]) + tail_window)
        train_stop = int(train_ratio * keep)
        # Preserve the exact historical floating-point boundary expression:
        # 0.7 + 0.1 is slightly below 0.8 in binary floating point.
        val_stop = int((train_ratio + val_ratio) * keep)
        train_values = raw_values[:train_stop]
        mean = float(np.mean(train_values))
        std = float(np.std(train_values, ddof=0))
        if std <= 0:
            raise RuntimeError(f"{dataset_id}/{name}: non-positive training std")
        normalized = ((raw_values[:keep] - mean) / std).astype(np.float32)
        norm_stats[name] = {
            "mean": mean,
            "std": std,
            "train_var": float(np.var(train_values, ddof=0)),
        }

        boundaries = {
            "train": (0, train_stop),
            "val": (train_stop, val_stop),
            "test": (val_stop, keep),
        }
        counts: dict[str, int] = {}
        for split, (start, stop) in boundaries.items():
            x_rows, y_rows = _windows(normalized[start:stop], context, horizon)
            split_x[split].extend(x_rows)
            split_y[split].extend(y_rows)
            split_ids[split].extend([region_id] * len(x_rows))
            counts[split] = len(x_rows)
        trim_info[name] = {
            "T_original": int(raw_values.size),
            "T_keep": int(keep),
            "T_train": int(train_stop),
            "T_val": int(val_stop - train_stop),
            "T_test": int(keep - val_stop),
            "n_train_windows": counts["train"],
            "n_val_windows": counts["val"],
            "n_test_windows": counts["test"],
            "active": 1,
        }

    output: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        output[f"X_{split}"] = torch.from_numpy(np.stack(split_x[split])).float()
        output[f"Y_{split}"] = torch.from_numpy(np.stack(split_y[split])).float()
        output[f"region_id_{split}"] = torch.tensor(split_ids[split], dtype=torch.long)
    output["norm_stats"] = norm_stats
    output["meta"] = {
        "context_len": context,
        "pred_len": horizon,
        "horizon": horizon,
        "stride": 1,
        "feature_idx": int(spec["feature_idx"]),
        "feature_name": str(spec["feature_name"]),
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "interpolate_missing": True,
        "trim_flat_tail": True,
        "tail_window": tail_window,
        "tail_eps_abs": epsilon,
        "tail_eps_std": epsilon,
        "node_names": all_nodes,
        "active_regions": active,
        "excluded_extreme_variance": list(spec["excluded_regions"]),
        "source_raw": f"data/raw/epilearn/{spec['raw_file']}",
        "selection_manifest": "src/data_processing/selection_manifest.yaml",
    }
    output["trim_info"] = trim_info
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/epilearn")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--context", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--datasets", nargs="+", default=list(FILE_STEMS))
    args = parser.parse_args()

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset_id in args.datasets:
        if dataset_id not in FILE_STEMS:
            raise ValueError(f"Unknown dataset: {dataset_id}")
        rebuilt = _build_dataset(
            dataset_id,
            manifest["datasets"][dataset_id],
            manifest["protocol"],
            args.raw_root,
            args.context,
            args.horizon,
        )
        filename = f"{FILE_STEMS[dataset_id]}_L{args.context}_H{args.horizon}_perregion.pt"
        output_path = args.output_dir / filename
        if output_path.exists():
            released = torch.load(output_path, map_location="cpu", weights_only=False)
            _assert_same_model_data(rebuilt, released, dataset_id)
            print(f"[matched] {dataset_id}: {output_path}")
        else:
            torch.save(rebuilt, output_path)
            print(f"[saved] {dataset_id}: {output_path}")


if __name__ == "__main__":
    main()
