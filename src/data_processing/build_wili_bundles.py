#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


DEFAULT_VALUE_COLUMN = "% WEIGHTED ILI"
DEFAULT_REGION_TYPE = "National"
DEFAULT_REGION = "X"


@dataclass(frozen=True)
class SeasonSeries:
    season: str
    values: np.ndarray
    years: np.ndarray
    weeks: np.ndarray


def _season_label(year: int, week: int) -> str:
    start_year = year if week >= 40 else year - 1
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def _sanitize_season_label(label: str) -> str:
    return label.replace("/", "_").replace("-", "_")


def _load_wili_csv(
    csv_path: Path,
    value_column: str,
    region_type: str,
    region: str,
) -> pd.DataFrame:
    # CDC exports appear in two equivalent layouts: some prepend a one-line
    # report title, while repository copies begin directly with the CSV header.
    # Detect the header instead of unconditionally discarding the first row.
    with csv_path.open("r", encoding="utf-8-sig") as handle:
        first_line = handle.readline()
    skiprows = 0 if "REGION TYPE" in first_line and "YEAR" in first_line else 1
    df = pd.read_csv(csv_path, skiprows=skiprows)
    missing = {"REGION TYPE", "REGION", "YEAR", "WEEK", value_column} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")

    df = df.loc[df["REGION TYPE"] == region_type].copy()
    if region is not None:
        df = df.loc[df["REGION"] == region].copy()
    if df.empty:
        raise ValueError(
            f"No rows found for REGION TYPE={region_type!r}, REGION={region!r} in {csv_path}"
        )

    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce").astype("Int64")
    df["WEEK"] = pd.to_numeric(df["WEEK"], errors="coerce").astype("Int64")
    df["value"] = pd.to_numeric(df[value_column], errors="coerce")
    df = df.dropna(subset=["YEAR", "WEEK", "value"]).copy()
    df["YEAR"] = df["YEAR"].astype(int)
    df["WEEK"] = df["WEEK"].astype(int)
    df["season"] = [
        _season_label(int(year), int(week))
        for year, week in zip(df["YEAR"].to_numpy(), df["WEEK"].to_numpy())
    ]
    df = df.sort_values(["YEAR", "WEEK"], kind="stable").reset_index(drop=True)

    dup_mask = df.duplicated(subset=["YEAR", "WEEK"], keep=False)
    if dup_mask.any():
        dup_rows = df.loc[dup_mask, ["YEAR", "WEEK"]].drop_duplicates().to_dict("records")
        raise ValueError(f"Duplicate YEAR/WEEK rows found: {dup_rows[:10]}")
    return df


def _group_complete_seasons(
    df: pd.DataFrame,
    *,
    min_complete_weeks: int,
    drop_incomplete_last: bool,
) -> list[SeasonSeries]:
    seasons: list[SeasonSeries] = []
    for season, part in df.groupby("season", sort=False):
        values = part["value"].to_numpy(dtype=np.float32)
        years = part["YEAR"].to_numpy(dtype=np.int32)
        weeks = part["WEEK"].to_numpy(dtype=np.int32)
        seasons.append(SeasonSeries(season=season, values=values, years=years, weeks=weeks))

    if not seasons:
        raise ValueError("No seasons found after filtering")

    if drop_incomplete_last and len(seasons[-1].values) < min_complete_weeks:
        seasons = seasons[:-1]

    kept = [s for s in seasons if len(s.values) >= min_complete_weeks]
    if not kept:
        raise ValueError(
            f"No seasons remain after requiring at least {min_complete_weeks} weeks per season"
        )
    return kept


def _split_standard_seasons(
    season_names: list[str],
    *,
    val_ratio: float,
    test_ratio: float,
) -> tuple[list[str], list[str], list[str]]:
    n = len(season_names)
    if n < 5:
        raise ValueError("Need at least 5 complete seasons for a standard train/val/test split")

    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train := n - n_val - n_test:
        pass
    else:
        n_train = 0
    while n_train < 3 and (n_test > 1 or n_val > 1):
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        n_train = n - n_val - n_test
    if n_train < 3:
        raise ValueError(
            f"Standard split would leave only {n_train} train seasons from {n} total seasons"
        )

    train = season_names[:n_train]
    val = season_names[n_train : n_train + n_val]
    test = season_names[n_train + n_val :]
    return train, val, test


def _split_holdout_seasons(
    season_names: list[str],
    *,
    target_season: str,
    n_val_seasons: int,
) -> tuple[list[str], list[str], list[str]]:
    if target_season not in season_names:
        raise ValueError(f"Target season {target_season!r} not found in season list")
    target_idx = season_names.index(target_season)
    if target_idx < n_val_seasons + 3:
        raise ValueError(
            f"Not enough seasons before {target_season} to reserve {n_val_seasons} val season(s)"
        )
    train = season_names[: target_idx - n_val_seasons]
    val = season_names[target_idx - n_val_seasons : target_idx]
    test = [target_season]
    return train, val, test


def _make_windows(
    seasons: list[SeasonSeries],
    selected_seasons: list[str],
    *,
    context_len: int,
    pred_len: int,
    stride: int,
    mean: float,
    std: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    season_map = {s.season: s for s in seasons}
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    records: list[dict[str, Any]] = []

    for season in selected_seasons:
        seq = season_map[season]
        max_start = len(seq.values) - context_len - pred_len
        if max_start < 0:
            continue
        for start in range(0, max_start + 1, stride):
            mid = start + context_len
            end = mid + pred_len
            x_rows.append((seq.values[start:mid] - mean) / std)
            y_rows.append((seq.values[mid:end] - mean) / std)
            records.append(
                {
                    "season": season,
                    "context_start_year": int(seq.years[start]),
                    "context_start_week": int(seq.weeks[start]),
                    "context_end_year": int(seq.years[mid - 1]),
                    "context_end_week": int(seq.weeks[mid - 1]),
                    "target_start_year": int(seq.years[mid]),
                    "target_start_week": int(seq.weeks[mid]),
                    "target_end_year": int(seq.years[end - 1]),
                    "target_end_week": int(seq.weeks[end - 1]),
                    "start_index_in_season": int(start),
                }
            )

    if not x_rows:
        raise ValueError(f"No windows generated for seasons: {selected_seasons}")

    x = torch.tensor(np.stack(x_rows), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(np.stack(y_rows), dtype=torch.float32).unsqueeze(-1)
    region_ids = torch.zeros(len(x_rows), dtype=torch.long)
    return x, y, region_ids, records


def _build_trim_info(
    seasons: list[SeasonSeries],
    train_seasons: list[str],
    val_seasons: list[str],
    test_seasons: list[str],
    split_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    season_map = {s.season: s for s in seasons}
    return {
        "NATIONAL": {
            "n_complete_seasons": len(seasons),
            "complete_seasons": [s.season for s in seasons],
            "train_seasons": train_seasons,
            "val_seasons": val_seasons,
            "test_seasons": test_seasons,
            "T_keep": int(sum(len(s.values) for s in seasons)),
            "T_train": int(sum(len(season_map[s].values) for s in train_seasons)),
            "T_val": int(sum(len(season_map[s].values) for s in val_seasons)),
            "T_test": int(sum(len(season_map[s].values) for s in test_seasons)),
            "n_train_windows": len(split_records["train"]),
            "n_val_windows": len(split_records["val"]),
            "n_test_windows": len(split_records["test"]),
            "active": 1,
        }
    }


def _build_bundle(
    seasons: list[SeasonSeries],
    *,
    split_name: str,
    train_seasons: list[str],
    val_seasons: list[str],
    test_seasons: list[str],
    context_len: int,
    pred_len: int,
    stride: int,
    csv_path: Path,
    value_column: str,
    region_type: str,
    region: str,
) -> dict[str, Any]:
    season_map = {s.season: s for s in seasons}
    train_values = np.concatenate([season_map[s].values for s in train_seasons], axis=0)
    mean = float(train_values.mean())
    std = float(train_values.std())
    if std <= 0:
        std = 1.0

    X_train, Y_train, region_id_train, train_records = _make_windows(
        seasons,
        train_seasons,
        context_len=context_len,
        pred_len=pred_len,
        stride=stride,
        mean=mean,
        std=std,
    )
    X_val, Y_val, region_id_val, val_records = _make_windows(
        seasons,
        val_seasons,
        context_len=context_len,
        pred_len=pred_len,
        stride=stride,
        mean=mean,
        std=std,
    )
    X_test, Y_test, region_id_test, test_records = _make_windows(
        seasons,
        test_seasons,
        context_len=context_len,
        pred_len=pred_len,
        stride=stride,
        mean=mean,
        std=std,
    )

    split_records = {"train": train_records, "val": val_records, "test": test_records}
    bundle = {
        "X_train": X_train,
        "Y_train": Y_train,
        "X_val": X_val,
        "Y_val": Y_val,
        "X_test": X_test,
        "Y_test": Y_test,
        "region_id_train": region_id_train,
        "region_id_val": region_id_val,
        "region_id_test": region_id_test,
        "norm_stats": {
            "NATIONAL": {
                "mean": mean,
                "std": std,
                "train_var": float(np.var(train_values)),
            }
        },
        "meta": {
            "dataset_name": "WILI national",
            "split_name": split_name,
            "source_csv": str(csv_path.resolve()),
            "region_type": region_type,
            "region": region,
            "context_len": context_len,
            "pred_len": pred_len,
            "stride": stride,
            "feature_idx": 0,
            "feature_name": value_column,
            "node_names": ["NATIONAL"],
            "active_regions": ["NATIONAL"],
            "n_complete_seasons": len(seasons),
            "complete_seasons": [s.season for s in seasons],
            "train_seasons": train_seasons,
            "val_seasons": val_seasons,
            "test_seasons": test_seasons,
            "windowing": "within_season_only",
        },
        "trim_info": _build_trim_info(
            seasons,
            train_seasons,
            val_seasons,
            test_seasons,
            split_records,
        ),
        "window_meta_train": train_records,
        "window_meta_val": val_records,
        "window_meta_test": test_records,
    }
    return bundle


def _save_bundle(bundle: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)


def _write_summary(output_path: Path, bundle: dict[str, Any]) -> None:
    summary = {
        "output_path": str(output_path.resolve()),
        "meta": bundle["meta"],
        "shapes": {
            key: list(bundle[key].shape)
            for key in (
                "X_train",
                "Y_train",
                "X_val",
                "Y_val",
                "X_test",
                "Y_test",
            )
        },
        "trim_info": bundle["trim_info"],
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def _build_and_save_standard_bundle(
    seasons: list[SeasonSeries],
    *,
    csv_path: Path,
    output_path: Path,
    context_len: int,
    pred_len: int,
    stride: int,
    value_column: str,
    region_type: str,
    region: str,
    val_ratio: float,
    test_ratio: float,
) -> None:
    season_names = [s.season for s in seasons]
    train_seasons, val_seasons, test_seasons = _split_standard_seasons(
        season_names,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    bundle = _build_bundle(
        seasons,
        split_name="standard",
        train_seasons=train_seasons,
        val_seasons=val_seasons,
        test_seasons=test_seasons,
        context_len=context_len,
        pred_len=pred_len,
        stride=stride,
        csv_path=csv_path,
        value_column=value_column,
        region_type=region_type,
        region=region,
    )
    _save_bundle(bundle, output_path)
    _write_summary(output_path, bundle)


def _build_and_save_holdout_bundle(
    seasons: list[SeasonSeries],
    *,
    csv_path: Path,
    output_dir: Path,
    target_season: str,
    context_len: int,
    pred_len: int,
    stride: int,
    value_column: str,
    region_type: str,
    region: str,
    n_val_seasons: int,
) -> Path:
    season_names = [s.season for s in seasons]
    train_seasons, val_seasons, test_seasons = _split_holdout_seasons(
        season_names,
        target_season=target_season,
        n_val_seasons=n_val_seasons,
    )
    output_path = output_dir / (
        f"wili_national_holdout_{_sanitize_season_label(target_season)}"
        f"_L{context_len}_H{pred_len}_perregion.pt"
    )
    bundle = _build_bundle(
        seasons,
        split_name=f"holdout_{target_season}",
        train_seasons=train_seasons,
        val_seasons=val_seasons,
        test_seasons=test_seasons,
        context_len=context_len,
        pred_len=pred_len,
        stride=stride,
        csv_path=csv_path,
        value_column=value_column,
        region_type=region_type,
        region=region,
    )
    _save_bundle(bundle, output_path)
    _write_summary(output_path, bundle)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build EPI-SST-ready WILI bundles from an ILINet CSV export."
    )
    parser.add_argument("--csv_path", type=Path, required=True, help="Path to ILINet CSV file.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data"),
        help="Directory for generated bundle(s).",
    )
    parser.add_argument("--context_len", type=int, default=8)
    parser.add_argument("--pred_len", type=int, default=4)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--value_column", type=str, default=DEFAULT_VALUE_COLUMN)
    parser.add_argument("--region_type", type=str, default=DEFAULT_REGION_TYPE)
    parser.add_argument("--region", type=str, default=DEFAULT_REGION)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--n_val_seasons", type=int, default=1)
    parser.add_argument(
        "--holdout_season",
        action="append",
        default=[],
        help="Season label like 2019/20. Can be passed multiple times.",
    )
    parser.add_argument(
        "--min_complete_weeks",
        type=int,
        default=50,
        help="Minimum number of weeks to keep a season as complete.",
    )
    parser.add_argument(
        "--keep_incomplete_last_season",
        action="store_true",
        help="Keep the trailing incomplete season if present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path.resolve()
    df = _load_wili_csv(
        csv_path=csv_path,
        value_column=args.value_column,
        region_type=args.region_type,
        region=args.region,
    )
    seasons = _group_complete_seasons(
        df,
        min_complete_weeks=max(args.min_complete_weeks, args.context_len + args.pred_len),
        drop_incomplete_last=not args.keep_incomplete_last_season,
    )

    standard_path = args.output_dir / (
        f"wili_national_L{args.context_len}_H{args.pred_len}_perregion.pt"
    )
    _build_and_save_standard_bundle(
        seasons,
        csv_path=csv_path,
        output_path=standard_path,
        context_len=args.context_len,
        pred_len=args.pred_len,
        stride=args.stride,
        value_column=args.value_column,
        region_type=args.region_type,
        region=args.region,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(f"[saved] standard bundle -> {standard_path}")

    for target_season in args.holdout_season:
        out = _build_and_save_holdout_bundle(
            seasons,
            csv_path=csv_path,
            output_dir=args.output_dir,
            target_season=target_season,
            context_len=args.context_len,
            pred_len=args.pred_len,
            stride=args.stride,
            value_column=args.value_column,
            region_type=args.region_type,
            region=args.region,
            n_val_seasons=args.n_val_seasons,
        )
        print(f"[saved] holdout bundle -> {out}")

    print("[summary] complete seasons:", [s.season for s in seasons])


if __name__ == "__main__":
    main()
