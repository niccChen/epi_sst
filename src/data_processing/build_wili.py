#!/usr/bin/env python3
"""Build a full WILI bundle where train/val/test all use the same aligned fixed-window rule."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from build_wili_bundles import (
    DEFAULT_REGION,
    DEFAULT_REGION_TYPE,
    DEFAULT_VALUE_COLUMN,
    _load_wili_csv,
)


def _next_week(year: int, week: int) -> tuple[int, int]:
    if week >= 52:
        return year + 1, 1
    return year, week + 1


def _prev_week(year: int, week: int) -> tuple[int, int]:
    if week <= 1:
        return year - 1, 52
    return year, week - 1


def _shift_week(year: int, week: int, offset: int) -> tuple[int, int]:
    cur_year, cur_week = int(year), int(week)
    if offset >= 0:
        for _ in range(offset):
            cur_year, cur_week = _next_week(cur_year, cur_week)
    else:
        for _ in range(-offset):
            cur_year, cur_week = _prev_week(cur_year, cur_week)
    return cur_year, cur_week


def _iter_weeks(start_year: int, start_week: int, end_year: int, end_week: int):
    year, week = int(start_year), int(start_week)
    end = (int(end_year), int(end_week))
    while True:
        yield year, week
        if (year, week) == end:
            break
        year, week = _next_week(year, week)


def _format_week(year: int, week: int) -> str:
    return f"{int(year)}-W{int(week):02d}"


def _season_start_year(season_label: str) -> int:
    return int(str(season_label).split("/")[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a full train/val/test WILI bundle using the same aligned calendar-window rule."
    )
    parser.add_argument("--base_bundle", type=Path, required=True)
    parser.add_argument("--csv_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--first_target_week", type=int, default=40)
    parser.add_argument("--last_target_week", type=int, default=20)
    parser.add_argument("--horizon", type=int, required=True, help="1-based aligned horizon inside the H-step target block.")
    parser.add_argument("--value_column", type=str, default=DEFAULT_VALUE_COLUMN)
    parser.add_argument("--region_type", type=str, default=DEFAULT_REGION_TYPE)
    parser.add_argument("--region", type=str, default=DEFAULT_REGION)
    return parser.parse_args()


def _generate_split(
    *,
    split_name: str,
    season_labels: list[str],
    context_len: int,
    pred_len: int,
    horizon: int,
    first_target_week: int,
    last_target_week: int,
    value_lookup: dict[tuple[int, int], float],
    mean: float,
    std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]], list[str]]:
    horizon_idx = int(horizon) - 1
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    skipped: list[str] = []

    for season in season_labels:
        start_year = _season_start_year(season)
        for target_year, target_week in _iter_weeks(
            start_year,
            first_target_week,
            start_year + 1,
            last_target_week,
        ):
            target_start_year, target_start_week = _shift_week(target_year, target_week, -horizon_idx)
            context_start_year, context_start_week = _shift_week(
                target_start_year,
                target_start_week,
                -context_len,
            )
            context_end_year, context_end_week = _shift_week(target_start_year, target_start_week, -1)
            target_end_year, target_end_week = _shift_week(
                target_start_year,
                target_start_week,
                pred_len - 1,
            )

            seq_values = []
            missing = []
            for year, week in _iter_weeks(
                context_start_year,
                context_start_week,
                target_end_year,
                target_end_week,
            ):
                key = (year, week)
                if key not in value_lookup:
                    missing.append(_format_week(year, week))
                else:
                    seq_values.append(value_lookup[key])

            if missing:
                skipped.append(
                    f"{split_name}:{season}:{_format_week(target_year, target_week)}:{','.join(missing[:4])}"
                )
                continue

            seq = np.asarray(seq_values, dtype=np.float32)
            expected_len = context_len + pred_len
            if len(seq) != expected_len:
                skipped.append(
                    f"{split_name}:{season}:{_format_week(target_year, target_week)}:len={len(seq)}"
                )
                continue

            x_rows.append((seq[:context_len] - mean) / std)
            y_rows.append((seq[context_len:] - mean) / std)
            records.append(
                {
                    "season": season,
                    "context_start_year": int(context_start_year),
                    "context_start_week": int(context_start_week),
                    "context_end_year": int(context_end_year),
                    "context_end_week": int(context_end_week),
                    "target_start_year": int(target_start_year),
                    "target_start_week": int(target_start_week),
                    "target_end_year": int(target_end_year),
                    "target_end_week": int(target_end_week),
                    "aligned_target_year": int(target_year),
                    "aligned_target_week": int(target_week),
                    "aligned_horizon": int(horizon),
                    "start_index_in_season": -1,
                }
            )

    if not x_rows:
        raise ValueError(f"No aligned windows generated for split={split_name} seasons={season_labels}")

    X = torch.tensor(np.stack(x_rows), dtype=torch.float32).unsqueeze(-1)
    Y = torch.tensor(np.stack(y_rows), dtype=torch.float32).unsqueeze(-1)
    region_ids = torch.zeros(len(records), dtype=torch.long)
    return X, Y, region_ids, records, skipped


def main() -> None:
    args = parse_args()
    base_bundle = torch.load(args.base_bundle.resolve(), map_location="cpu", weights_only=False)
    meta = copy.deepcopy(base_bundle["meta"])
    context_len = int(meta["context_len"])
    pred_len = int(meta["pred_len"])
    horizon = int(args.horizon)
    if not (1 <= horizon <= pred_len):
        raise ValueError(f"--horizon must be in [1, {pred_len}], got {horizon}")

    mean = float(base_bundle["norm_stats"]["NATIONAL"]["mean"])
    std = float(base_bundle["norm_stats"]["NATIONAL"]["std"])
    if std <= 0:
        raise ValueError("Base bundle norm std must be positive")

    df = _load_wili_csv(
        csv_path=args.csv_path.resolve(),
        value_column=args.value_column,
        region_type=args.region_type,
        region=args.region,
    )
    value_lookup = {
        (int(row.YEAR), int(row.WEEK)): float(row.value)
        for row in df.itertuples(index=False)
    }

    train_seasons = list(meta["train_seasons"])
    val_seasons = list(meta["val_seasons"])
    test_seasons = list(meta["test_seasons"])

    X_train, Y_train, rid_train, rec_train, skipped_train = _generate_split(
        split_name="train",
        season_labels=train_seasons,
        context_len=context_len,
        pred_len=pred_len,
        horizon=horizon,
        first_target_week=int(args.first_target_week),
        last_target_week=int(args.last_target_week),
        value_lookup=value_lookup,
        mean=mean,
        std=std,
    )
    X_val, Y_val, rid_val, rec_val, skipped_val = _generate_split(
        split_name="val",
        season_labels=val_seasons,
        context_len=context_len,
        pred_len=pred_len,
        horizon=horizon,
        first_target_week=int(args.first_target_week),
        last_target_week=int(args.last_target_week),
        value_lookup=value_lookup,
        mean=mean,
        std=std,
    )
    X_test, Y_test, rid_test, rec_test, skipped_test = _generate_split(
        split_name="test",
        season_labels=test_seasons,
        context_len=context_len,
        pred_len=pred_len,
        horizon=horizon,
        first_target_week=int(args.first_target_week),
        last_target_week=int(args.last_target_week),
        value_lookup=value_lookup,
        mean=mean,
        std=std,
    )

    out_bundle = copy.deepcopy(base_bundle)
    out_bundle["X_train"] = X_train
    out_bundle["Y_train"] = Y_train
    out_bundle["X_val"] = X_val
    out_bundle["Y_val"] = Y_val
    out_bundle["X_test"] = X_test
    out_bundle["Y_test"] = Y_test
    out_bundle["region_id_train"] = rid_train
    out_bundle["region_id_val"] = rid_val
    out_bundle["region_id_test"] = rid_test
    out_bundle["window_meta_train"] = rec_train
    out_bundle["window_meta_val"] = rec_val
    out_bundle["window_meta_test"] = rec_test
    out_bundle["meta"]["split_name"] = f"{meta['split_name']}_aligned_full_h{horizon}"
    out_bundle["meta"]["windowing"] = "calendar_aligned_full_cross_season"
    out_bundle["meta"]["aligned_full_horizon"] = int(horizon)
    out_bundle["meta"]["aligned_target_first_week"] = f"W{int(args.first_target_week):02d}"
    out_bundle["meta"]["aligned_target_last_week"] = f"W{int(args.last_target_week):02d}"
    out_bundle["meta"]["source_csv"] = str(args.csv_path.resolve())
    out_bundle["trim_info"]["NATIONAL"]["n_train_windows"] = int(len(rec_train))
    out_bundle["trim_info"]["NATIONAL"]["n_val_windows"] = int(len(rec_val))
    out_bundle["trim_info"]["NATIONAL"]["n_test_windows"] = int(len(rec_test))
    out_bundle["trim_info"]["NATIONAL"]["aligned_full_horizon"] = int(horizon)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_bundle, args.output_path)

    summary = {
        "output_path": str(args.output_path.resolve()),
        "base_bundle": str(args.base_bundle.resolve()),
        "csv_path": str(args.csv_path.resolve()),
        "context_len": context_len,
        "pred_len": pred_len,
        "aligned_horizon": int(horizon),
        "first_target_week": f"W{int(args.first_target_week):02d}",
        "last_target_week": f"W{int(args.last_target_week):02d}",
        "shapes": {
            "X_train": list(X_train.shape),
            "Y_train": list(Y_train.shape),
            "X_val": list(X_val.shape),
            "Y_val": list(Y_val.shape),
            "X_test": list(X_test.shape),
            "Y_test": list(Y_test.shape),
        },
        "first_window_meta_train": rec_train[0],
        "first_window_meta_test": rec_test[0],
        "last_window_meta_test": rec_test[-1],
        "skipped_counts": {
            "train": len(skipped_train),
            "val": len(skipped_val),
            "test": len(skipped_test),
        },
        "skipped_examples": {
            "train": skipped_train[:10],
            "val": skipped_val[:10],
            "test": skipped_test[:10],
        },
    }
    summary_path = args.output_path.with_suffix(args.output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[saved] aligned full bundle -> {args.output_path}")


if __name__ == "__main__":
    main()
