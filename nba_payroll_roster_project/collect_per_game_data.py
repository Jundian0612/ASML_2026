"""Build a game-level NBA classification dataset from Basketball-Reference.

Each row represents one completed regular-season game. ``team_A`` is the
alphabetically first team name so the A/B orientation is deterministic;
``A_win`` equals 1 when team_A wins and 0 otherwise. Team-season payroll and
roster variables are joined to both teams, and A-minus-B differences are
created for modeling.

The script caches Basketball-Reference HTML under data/cache and only uses
the four complete seasons used by the main analysis: 2020-21 through 2023-24.
It does not use final season win_pct as a game-level predictor, avoiding a
direct post-season outcome leakage problem.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache" / "basketball_reference"
PROCESSED = ROOT / "data" / "processed"
OUTPUT = PROCESSED / "nba_per_game_classification.csv"

SEASON_END_YEARS = {
    "2020-21": 2021,
    "2021-22": 2022,
    "2022-23": 2023,
    "2023-24": 2024,
}

# The first season began in December; later seasons began in October.
SEASON_MONTHS = {
    "2020-21": ["december", "january", "february", "march", "april", "may"],
    "2021-22": ["october", "november", "december", "january", "february", "march", "april"],
    "2022-23": ["october", "november", "december", "january", "february", "march", "april"],
    "2023-24": ["october", "november", "december", "january", "february", "march", "april"],
}

# Basketball-Reference's monthly pages can include play-in and playoff games.
# Keep only the completed regular season for each season.
REGULAR_SEASON_END = {
    "2020-21": "2021-05-16",
    "2021-22": "2022-04-10",
    "2022-23": "2023-04-09",
    "2023-24": "2024-04-14",
}

# The 2023-24 NBA Cup championship was played during the regular-season
# schedule but is not included in regular-season standings. Exclude it so
# each team contributes exactly 82 regular-season games.
EXCLUDED_GAMES = {
    ("2023-24", "2023-12-09", "Indiana Pacers", "Los Angeles Lakers"),
}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ASML-course-project/1.0 (research notebook; respectful caching)"})


def cached_html(url: str, pause: float = 1.5) -> str | None:
    """Download one page once, with a local cache and conservative retries."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / (re.sub(r"[^A-Za-z0-9_.-]", "_", url) + ".html")
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    for attempt in range(5):
        response = SESSION.get(url, timeout=45)
        if response.status_code == 404:
            return None
        if response.status_code != 429:
            response.raise_for_status()
            cache_file.write_text(response.text, encoding="utf-8")
            time.sleep(pause)
            return response.text
        wait = min(60.0, 10.0 * (attempt + 1))
        print(f"Rate limited: waiting {wait:.0f}s before retrying {url}")
        time.sleep(wait)

    raise RuntimeError(f"Too many rate-limit responses for {url}")


def read_schedule(season: str, end_year: int, month: str) -> pd.DataFrame:
    """Read one month of the Basketball-Reference regular-season schedule."""
    url = f"https://www.basketball-reference.com/leagues/NBA_{end_year}_games-{month}.html"
    html = cached_html(url)
    if html is None:
        return pd.DataFrame()

    tables = pd.read_html(io.StringIO(html))
    if not tables:
        return pd.DataFrame()
    table = tables[0].copy()
    required = {"Date", "Visitor/Neutral", "Home/Neutral", "PTS", "PTS.1"}
    if not required.issubset(table.columns):
        raise ValueError(f"Unexpected schedule columns for {url}: {list(table.columns)}")

    table = table.rename(
        columns={
            "Visitor/Neutral": "visitor",
            "Home/Neutral": "home",
            "PTS": "visitor_pts",
            "PTS.1": "home_pts",
        }
    )
    table["season"] = season
    table["date"] = pd.to_datetime(table["Date"], errors="coerce")
    table["visitor_pts"] = pd.to_numeric(table["visitor_pts"], errors="coerce")
    table["home_pts"] = pd.to_numeric(table["home_pts"], errors="coerce")
    table = table.dropna(subset=["date", "visitor", "home", "visitor_pts", "home_pts"])
    table = table[table["visitor"] != table["home"]]
    return table[["season", "date", "visitor", "home", "visitor_pts", "home_pts"]]


def make_game_rows(schedule: pd.DataFrame, team_season: pd.DataFrame) -> pd.DataFrame:
    """Orient each game deterministically and attach team-season features."""
    games = schedule.copy()
    games["team_A"] = games[["visitor", "home"]].min(axis=1)
    games["team_B"] = games[["visitor", "home"]].max(axis=1)
    games["A_home"] = (games["team_A"] == games["home"]).astype(int)
    games["A_pts"] = games["visitor_pts"].where(games["team_A"] == games["visitor"], games["home_pts"])
    games["B_pts"] = games["home_pts"].where(games["team_A"] == games["visitor"], games["visitor_pts"])
    games["A_win"] = (games["A_pts"] > games["B_pts"]).astype(int)

    features = [
        "total_payroll", "salary_cap", "payroll_ratio",
        "guard_pct", "forward_pct", "center_pct",
        "guard_salary_pct", "forward_salary_pct", "center_salary_pct",
    ]
    team_features = team_season[["season", "team", *features]].copy()
    a_features = team_features.rename(columns={"team": "team_A", **{c: f"A_{c}" for c in features}})
    b_features = team_features.rename(columns={"team": "team_B", **{c: f"B_{c}" for c in features}})

    games = games.merge(a_features, on=["season", "team_A"], how="left")
    games = games.merge(b_features, on=["season", "team_B"], how="left")
    for feature in features:
        games[f"{feature}_diff"] = games[f"A_{feature}"] - games[f"B_{feature}"]

    columns = [
        "season", "date", "team_A", "team_B", "A_home", "A_pts", "B_pts", "A_win",
        *[f"A_{c}" for c in features],
        *[f"B_{c}" for c in features],
        *[f"{c}_diff" for c in features],
    ]
    return games[columns].sort_values(["season", "date", "team_A"]).reset_index(drop=True)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    team_season_path = PROCESSED / "team_season_complete_analysis.csv"
    if not team_season_path.exists():
        raise FileNotFoundError(team_season_path)

    team_season = pd.read_csv(team_season_path)
    team_season = team_season[team_season["season"].isin(SEASON_END_YEARS)].copy()
    team_season = team_season.drop_duplicates(["season", "team"])

    monthly = []
    for season, end_year in SEASON_END_YEARS.items():
        for month in SEASON_MONTHS[season]:
            print(f"Reading {season} {month} schedule...")
            monthly.append(read_schedule(season, end_year, month))

    schedule = pd.concat(monthly, ignore_index=True).drop_duplicates(
        ["season", "date", "visitor", "home"]
    )
    schedule["regular_season_end"] = pd.to_datetime(schedule["season"].map(REGULAR_SEASON_END))
    schedule = schedule[schedule["date"] <= schedule["regular_season_end"]].drop(
        columns="regular_season_end"
    )
    schedule["date_key"] = schedule["date"].dt.strftime("%Y-%m-%d")
    schedule["excluded"] = list(
        zip(schedule["season"], schedule["date_key"], schedule["visitor"], schedule["home"])
    )
    schedule = schedule[~schedule["excluded"].isin(EXCLUDED_GAMES)].drop(
        columns=["date_key", "excluded"]
    )
    games = make_game_rows(schedule, team_season)
    games.to_csv(OUTPUT, index=False)

    print(f"Saved: {OUTPUT}")
    print(f"Rows: {len(games)}")
    print(games.groupby("season").size().rename("games").to_string())
    print(f"Missing A/B feature values: {int(games.isna().any(axis=1).sum())}")
    print(f"A wins: {int(games['A_win'].sum())}; A losses: {int((1 - games['A_win']).sum())}")


if __name__ == "__main__":
    main()
