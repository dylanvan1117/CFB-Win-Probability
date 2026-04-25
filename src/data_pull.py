"""
data_pull.py
Pulls college football play-by-play data via the cfbd Python package
and saves it to data/pbp_data.csv.

Usage:
    python src/data_pull.py

The cfbd API is free; no key is required for the play-by-play endpoint
used here. Pulls Power 5 conferences for seasons 2015-2023.
"""

import os
import time
import cfbd
import pandas as pd
from tqdm import tqdm

SEASONS = list(range(2015, 2024))
POWER_5 = ["ACC", "Big 12", "Big Ten", "Pac-12", "SEC"]
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "pbp_data.csv")

KEEP_COLS = [
    "game_id", "home", "away", "offense", "defense",
    "home_score", "away_score", "period", "clock",
    "down", "distance", "yard_line", "yards_gained",
    "play_type", "scoring", "offense_conference", "defense_conference",
]


def _parse_clock(clock_str):
    if not clock_str:
        return None
    try:
        minutes, seconds = clock_str.split(":")
        return int(minutes) * 60 + int(seconds)
    except (ValueError, AttributeError):
        return None


def _play_to_dict(play):
    row = {col: getattr(play, col, None) for col in KEEP_COLS}
    row["clock_seconds"] = _parse_clock(row.get("clock"))
    return row


def pull_season(api, season):
    rows = []
    for conference in POWER_5:
        for week in range(1, 17):
            try:
                plays = api.get_plays(season=season, week=week, conference=conference)
                for play in plays:
                    rows.append(_play_to_dict(play))
            except Exception as exc:
                print(f"  Warning - season={season} week={week} conf={conference}: {exc}")
            time.sleep(0.05)
    return rows


def main():
    configuration = cfbd.Configuration()
    api_client = cfbd.ApiClient(configuration)
    plays_api = cfbd.PlaysApi(api_client)

    all_rows = []
    print(f"Pulling play-by-play data for seasons {SEASONS[0]}-{SEASONS[-1]}")
    for season in tqdm(SEASONS, desc="Seasons"):
        season_rows = pull_season(plays_api, season)
        for row in season_rows:
            row["season"] = season
        all_rows.extend(season_rows)
        print(f"  Season {season}: {len(season_rows):,} plays collected")

    df = pd.DataFrame(all_rows)
    print(f"\nTotal plays: {len(df):,}")
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
