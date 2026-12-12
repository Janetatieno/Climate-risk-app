import numpy as np
import pandas as pd


def create_features(df):
    df = df.copy()

    # Date features
    if "deathdate" in df.columns:
        df["deathdate"] = pd.to_datetime(df["deathdate"], errors="coerce")
        df["year"] = df["deathdate"].dt.year
        df["month"] = df["deathdate"].dt.month
        df["day"] = df["deathdate"].dt.day
        df["dayofyear"] = df["deathdate"].dt.dayofyear
        df["dayofweek"] = df["deathdate"].dt.dayofweek
        df["quarter"] = df["deathdate"].dt.quarter
        df["weekofyear"] = df["deathdate"].dt.isocalendar().week.astype(float)
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["dayofyear_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
        df["dayofyear_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)

    # Location features
    if "location" in df.columns:
        parts = df["location"].fillna("Unknown").astype(str).str.split(",")
        df["location_area"] = parts.str[0].fillna("Unknown").str.strip()
        df["district"] = parts.str[1].fillna("Unknown").str.strip()
        df["country"] = parts.str[2].fillna("Unknown").str.strip()

    # Age features
    if "age" in df.columns:
        df["age_squared"] = df["age"] ** 2
        df["age_log"] = np.log1p(np.maximum(df["age"], 0))
        df["is_under5"] = (df["age"] < 5).astype(int)
        df["is_child"] = (df["age"] < 15).astype(int)
        df["is_young_adult"] = ((df["age"] >= 15) & (df["age"] < 30)).astype(int)
        df["is_middle_age"] = ((df["age"] >= 30) & (df["age"] < 65)).astype(int)
        df["is_elderly"] = (df["age"] >= 65).astype(int)

    # Temperature features
    if {"max_temperature", "min_temperature"} <= set(df.columns):
        df["temperature_range"] = df["max_temperature"] - df["min_temperature"]
    if {"tmax_30d", "tmin_30d"} <= set(df.columns):
        df["climate_temperature_range"] = df["tmax_30d"] - df["tmin_30d"]
    if {"tavg_7d", "tavg_30d"} <= set(df.columns):
        df["recent_vs_30d_temp"] = df["tavg_7d"] - df["tavg_30d"]
    if {"tavg_7d", "tavg_90d"} <= set(df.columns):
        df["recent_vs_90d_temp"] = df["tavg_7d"] - df["tavg_90d"]
    if {"tavg_30d", "tavg_90d"} <= set(df.columns):
        df["temp_30d_vs_90d"] = df["tavg_30d"] - df["tavg_90d"]

    # Rainfall features
    if {"rain_sum_7d", "rain_sum_30d"} <= set(df.columns):
        df["rain_7d_fraction_of_30d"] = df["rain_sum_7d"] / (df["rain_sum_30d"] + 1e-6)
    if {"rain_sum_30d", "rain_sum_90d"} <= set(df.columns):
        df["rain_30d_fraction_of_90d"] = df["rain_sum_30d"] / (df["rain_sum_90d"] + 1e-6)
    if {"rain_sum_30d", "rain_days_30d"} <= set(df.columns):
        df["rain_per_rain_day"] = df["rain_sum_30d"] / (df["rain_days_30d"] + 1e-6)
    if "rain_sum_90d" in df.columns:
        df["rain_90d_per_day"] = df["rain_sum_90d"] / 90
    if "rain_sum_30d" in df.columns:
        df["rain_30d_per_day"] = df["rain_sum_30d"] / 30
    if "rain_sum_7d" in df.columns:
        df["rain_7d_per_day"] = df["rain_sum_7d"] / 7

    # Vegetation
    if {"ndvi_30d", "ndvi_90d"} <= set(df.columns):
        df["ndvi_change"] = df["ndvi_30d"] - df["ndvi_90d"]

    # Interactions
    if {"age", "tavg_30d"} <= set(df.columns):
        df["age_temp_interaction"] = df["age"] * df["tavg_30d"]
    if {"age", "hot_days_30d"} <= set(df.columns):
        df["age_heat_interaction"] = df["age"] * df["hot_days_30d"]
    if {"age", "rain_sum_30d"} <= set(df.columns):
        df["age_rain_interaction"] = df["age"] * df["rain_sum_30d"]
    if {"latitude", "longitude"} <= set(df.columns):
        df["lat_lon_interaction"] = df["latitude"] * df["longitude"]

    # Remove ID and raw date
    df = df.drop(columns=["ID", "deathdate"], errors="ignore")
    return df
