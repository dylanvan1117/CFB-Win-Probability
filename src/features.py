"""
features.py
Loads raw play-by-play data, engineers model features, attaches the binary
win label, and saves to data/features.csv.

Usage:
    python src/features.py
"""

import os
import numpy as np
import pandas as pd

RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "pbp_data.csv")
OUT_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "features.csv")

QUARTER_SECONDS = 15 * 60
GAME_SECONDS    = 4 * QUARTER_SECONDS


def _attach_win_label(df):
    last_play = (
        df.sort_values(["game_id", "period", "clock_seconds"], ascending=[True, False, True])
        .groupby("game_id")
        .last()[["home_score", "away_score"]]
        .reset_index()
    )
    last_play["did_home_team_win"] = (last_play["home_score"] > last_play["away_score"]).astype(int)
    last_play = last_play[last_play["home_score"] != last_play["away_score"]]
    return df.merge(last_play[["game_id", "did_home_team_win"]], on="game_id", how="inner")


def engineer_features(df):
    df["score_diff"] = df["home_score"].fillna(0) - df["away_score"].fillna(0)

    period = df["period"].clip(upper=4).fillna(4)
    clock  = df["clock_seconds"].fillna(0)
    seconds_elapsed = (period - 1) * QUARTER_SECONDS + (QUARTER_SECONDS - clock)
    df["seconds_remaining"] = (GAME_SECONDS - seconds_elapsed).clip(lower=0)

    df["down"]        = df["down"].fillna(0).clip(lower=0, upper=4).astype(int)
    df["yards_to_go"] = df["distance"].fillna(10).clip(lower=1, upper=99)
    df["yard_line"]   = df["yard_line"].fillna(50).clip(lower=1, upper=99)
    df["is_home_team"]= (df["offense"] == df["home"]).astype(int)
    df["quarter"]     = df["period"].clip(lower=1, upper=4).fillna(1).astype(int)
    df["score_diff_squared"] = df["score_diff"] ** 2
    df["time_x_score"] = df["score_diff"] * (GAME_SECONDS - df["seconds_remaining"])
    return df


FEATURE_COLS = [
    "game_id", "season", "score_diff", "seconds_remaining", "down",
    "yards_to_go", "yard_line", "is_home_team", "quarter",
    "score_diff_squared", "time_x_score", "did_home_team_win",
]

MODEL_FEATURES = [
    "score_diff", "seconds_remaining", "down", "yards_to_go", "yard_line",
    "is_home_team", "quarter", "score_diff_squared", "time_x_score",
]


def main():
    print(f"Loading raw data from {RAW_PATH} ...")
    df = pd.read_csv(RAW_PATH, low_memory=False)
    print(f"  Raw rows: {len(df):,}")
    df = df.dropna(subset=["period", "home_score", "away_score"])
    print("Attaching win labels ...")
    df = _attach_win_label(df)
    print("Engineering features ...")
    df = engineer_features(df)
    df = df[df["down"].between(1, 4)]
    df = df.dropna(subset=MODEL_FEATURES + ["did_home_team_win"])
    result = df[FEATURE_COLS].copy()
    print(f"  Feature rows: {len(result):,}")
    print(f"  Home win rate: {result['did_home_team_win'].mean():.3f}")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    result.to_csv(OUT_PATH, index=False)
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
