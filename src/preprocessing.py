"""
preprocessing.py
================
Data cleaning, merging, flood labeling, and outlier handling for the
Indus Basin flood prediction pipeline.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def validate_master_data(df: pd.DataFrame) -> None:
    """Fail early when the merged monthly table is malformed or incomplete."""
    required = {"HYBAS_ID", "year", "month", "rainfall_mm", "Flood_Flag"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Master data is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Master data is empty.")
    if df[["HYBAS_ID", "year", "month"]].isna().any().any():
        raise ValueError("Basin, year, and month keys cannot be missing.")
    if not df["month"].between(1, 12).all():
        raise ValueError("Month values must be between 1 and 12.")
    if df.duplicated(["HYBAS_ID", "year", "month"]).any():
        raise ValueError("Duplicate basin/year/month rows found.")
    labels = set(df["Flood_Flag"].dropna().unique())
    if not labels.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(f"Flood_Flag must contain only 0/1 values; found {labels}.")
    if df["rainfall_mm"].isna().all():
        raise ValueError("rainfall_mm has no observed values.")
    if df["Flood_Flag"].notna().sum() == 0:
        raise ValueError("Flood_Flag has no observed labels.")


# ── Flood Thresholds ───────────────────────────────────────────────────────────

def calculate_flood_thresholds(historical_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-basin, per-month flood thresholds using the mu + 2*sigma rule.

    Parameters
    ----------
    historical_df : DataFrame with columns [HYBAS_ID, month, rainfall_mm]

    Returns
    -------
    DataFrame with columns [HYBAS_ID, month, threshold]
    """
    stats = (historical_df
             .groupby(["HYBAS_ID", "month"])["rainfall_mm"]
             .agg(["mean", "std"])
             .reset_index())
    stats["std"]       = stats["std"].fillna(0)
    stats["threshold"] = stats["mean"] + 2 * stats["std"]
    return stats[["HYBAS_ID", "month", "threshold"]]


def flag_floods_by_threshold(df: pd.DataFrame,
                              thresholds: pd.DataFrame) -> pd.DataFrame:
    """Apply thresholds to flag flood months (1) vs normal months (0)."""
    merged = df.merge(thresholds, on=["HYBAS_ID", "month"], how="left")
    merged["Flood_Flag"] = (merged["rainfall_mm"] > merged["threshold"]).astype(float)
    return merged.drop(columns=["threshold"])


# ── Data Merging ───────────────────────────────────────────────────────────────

def merge_datasets(rain_path: str,
                   tmax_path: str,
                   static_path: str,
                   flood_2010_2018_path: str) -> pd.DataFrame:
    """
    Merge rainfall, temperature, topography, and flood labels into one table.

    Parameters
    ----------
    rain_path          : path to CHIRPS_monthly_data_2010_2024.csv
    tmax_path          : path to TerraClimate_Tmax_monthly_2010_2025.csv
    static_path        : path to static_features.csv
    flood_2010_2018_path : path to Pakistan_Flood_Flags_2010_2018.csv

    Returns
    -------
    Merged DataFrame indexed by (HYBAS_ID, year, month)
    """
    rain   = pd.read_csv(rain_path)
    tmax   = pd.read_csv(tmax_path)
    static = pd.read_csv(static_path)
    floods = pd.read_csv(flood_2010_2018_path)

    # ── Standardize rainfall ──
    rain = rain[["HYBAS_ID", "date", "rainfall_mm"]].copy()
    rain[["year", "month", "day"]] = rain["date"].astype(str).str.split("-", expand=True)
    rain = rain.drop(columns=["date", "day"]).astype({"year": int, "month": int})

    # ── Standardize temperature ──
    tmax = tmax.rename(columns={"mean": "tmax_value"})
    tmax = tmax[["HYBAS_ID", "year_month", "tmax_value"]].copy()
    tmax[["year", "month"]] = tmax["year_month"].astype(str).str.split("-", expand=True)
    tmax = tmax.drop(columns=["year_month"]).astype({"year": int, "month": int})

    # ── Standardize static ──
    static = static[["HYBAS_ID", "elev_mean", "slope_mean"]].drop_duplicates("HYBAS_ID")

    # ── Standardize historical flood labels ──
    floods = floods.rename(columns={"Year": "year", "Month": "month"})
    floods = floods[["HYBAS_ID", "year", "month", "Flood_Flag"]]
    floods = floods[(floods["year"] >= 2010) & (floods["year"] <= 2018)]

    # ── Merge ──
    master = rain.merge(static, on="HYBAS_ID", how="left", validate="many_to_one")
    master = master.merge(tmax[["HYBAS_ID", "year", "month", "tmax_value"]],
                          on=["HYBAS_ID", "year", "month"], how="left")
    master = master.merge(floods, on=["HYBAS_ID", "year", "month"], how="left")

    # Fill historical flood flags (NaN means no flood record → 0)
    mask = (master["year"] >= 2010) & (master["year"] <= 2018)
    master.loc[mask, "Flood_Flag"] = master.loc[mask, "Flood_Flag"].fillna(0).astype(int)

    print(f"[merge] Final shape: {master.shape}")
    return master


def apply_future_flood_flags(master: pd.DataFrame,
                              thresholds: pd.DataFrame) -> pd.DataFrame:
    """
    For years 2019–2024, derive flood flags from the rainfall threshold rule.
    Historical (2010–2018) flags are left unchanged.
    """
    historical = master[master["year"] <= 2018].copy()
    future     = master[master["year"] >= 2019].copy()

    if len(future) == 0:
        return master

    future = flag_floods_by_threshold(future.drop(columns=["Flood_Flag"],
                                                   errors="ignore"),
                                      thresholds)
    combined = pd.concat([historical, future], ignore_index=True)
    combined["Flood_Flag"] = combined["Flood_Flag"].fillna(0).astype(int)
    return combined


# ── Missing Value Imputation ───────────────────────────────────────────────────

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
      - rainfall_mm & tmax_value: basin-month median, then global median
      - elev_mean & slope_mean  : basin median, then global median
    """
    df = df.copy()

    for col in ["rainfall_mm", "tmax_value"]:
        if col not in df.columns:
            continue
        basin_month_med = df.groupby(["HYBAS_ID", "month"])[col].transform("median")
        df[col] = df[col].fillna(basin_month_med)
        df[col] = df[col].fillna(df[col].median())

    for col in ["elev_mean", "slope_mean"]:
        if col not in df.columns:
            continue
        basin_med = df.groupby("HYBAS_ID")[col].transform("median")
        df[col] = df[col].fillna(basin_med)
        df[col] = df[col].fillna(df[col].median())

    return df


def fit_preprocessing_stats(train_df: pd.DataFrame,
                             cols: list = None,
                             iqr_factor: float = 1.5) -> dict:
    """Fit imputation values and clipping bounds using training rows only."""
    cols = cols or ["rainfall_mm", "elev_mean", "slope_mean", "tmax_value"]
    stats = {"global_medians": {}, "basin_medians": {},
             "basin_month_medians": {}, "clip_bounds": {}}
    for col in cols:
        if col not in train_df:
            continue
        stats["global_medians"][col] = float(train_df[col].median())
        if col in ("rainfall_mm", "tmax_value") and "month" in train_df:
            stats["basin_month_medians"][col] = train_df.groupby(
                ["HYBAS_ID", "month"])[col].median().to_dict()
        if col in ("elev_mean", "slope_mean"):
            stats["basin_medians"][col] = train_df.groupby("HYBAS_ID")[col].median().to_dict()
        q1, q3 = train_df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        stats["clip_bounds"][col] = (float(q1 - iqr_factor * iqr),
                                     float(q3 + iqr_factor * iqr))
    return stats


def apply_preprocessing_stats(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Apply training-only imputation values and clipping bounds."""
    out = df.copy()
    for col, global_median in stats["global_medians"].items():
        if col not in out:
            continue
        if col in stats["basin_month_medians"] and "month" in out:
            lookup = stats["basin_month_medians"][col]
            keys = pd.MultiIndex.from_arrays([out["HYBAS_ID"], out["month"]])
            out[col] = out[col].fillna(pd.Series(keys.map(lookup), index=out.index))
        if col in stats["basin_medians"]:
            out[col] = out[col].fillna(out["HYBAS_ID"].map(stats["basin_medians"][col]))
        out[col] = out[col].fillna(global_median)
        if col in stats["clip_bounds"]:
            low, high = stats["clip_bounds"][col]
            out[col] = out[col].clip(low, high)
    return out


# ── Outlier Clipping ───────────────────────────────────────────────────────────

def clip_outliers(df: pd.DataFrame,
                  cols: list = None,
                  iqr_factor: float = 1.5) -> pd.DataFrame:
    """
    Winsorize continuous columns to [Q1 - k*IQR, Q3 + k*IQR].
    """
    df   = df.copy()
    cols = cols or ["rainfall_mm", "elev_mean", "slope_mean", "tmax_value"]

    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr    = q3 - q1
        lb, ub = q1 - iqr_factor * iqr, q3 + iqr_factor * iqr
        n_out  = ((df[col] < lb) | (df[col] > ub)).sum()
        df[col] = df[col].clip(lb, ub)
        print(f"  [clip] {col}: clipped {n_out} outliers ({n_out/len(df)*100:.2f}%)")

    return df


# ── Full Pipeline ──────────────────────────────────────────────────────────────

def preprocess_pipeline(master_with_floods_path: str,\n                        train_end_year: int = 2020) -> pd.DataFrame:
    """
    Run the complete preprocessing pipeline on a pre-merged CSV that already
    contains the Flood_Flag column for all years.

    Parameters
    ----------
    master_with_floods_path : path to master_with_floodflags.csv
    train_end_year : final year used to fit imputation and clipping statistics

    Returns
    -------
    Clean, outlier-clipped DataFrame ready for feature engineering
    """
    df = pd.read_csv(master_with_floods_path)
    print(f"[preprocess] Loaded {df.shape[0]:,} rows × {df.shape[1]} cols")
    validate_master_data(df)

    train_rows = df[df["year"] <= train_end_year]
    if train_rows.empty:
        raise ValueError(f"No training rows found through year {train_end_year}.")
    stats = fit_preprocessing_stats(train_rows)
    df = apply_preprocessing_stats(df, stats)

    # Derive flood thresholds from 2010–2018 and apply to 2019+
    historical = df[df["year"] <= 2018]
    thresholds = calculate_flood_thresholds(historical)
    df = apply_future_flood_flags(df, thresholds)

    df["Flood_Flag"] = df["Flood_Flag"].fillna(0).astype(int)
    print(f"[preprocess] Flood rate: {df['Flood_Flag'].mean()*100:.2f}%")
    print(f"[preprocess] Done. Shape: {df.shape}")
    return df
