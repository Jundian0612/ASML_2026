"""Download NBA standings, roster positions, and salaries from Basketball-Reference.

This script is intentionally conservative: it caches every HTML response, waits
between uncached requests, and never substitutes invented values. Run it once from
the project directory, then inspect the CSV files before running the notebook.
"""

from __future__ import annotations

import io
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache" / "basketball_reference"
RAW.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

SEASONS = {
    "2019-20": 2020,
    "2020-21": 2021,
    "2021-22": 2022,
    "2022-23": 2023,
    "2023-24": 2024,
    "2024-25": 2025,
    "2025-26": 2026,
}
TEAM_ABBRS = {
    "ATL":"ATL", "BOS":"BOS", "BRK":"BRK", "CHO":"CHO", "CHI":"CHI",
    "CLE":"CLE", "DAL":"DAL", "DEN":"DEN", "DET":"DET", "GSW":"GSW",
    "HOU":"HOU", "IND":"IND", "LAC":"LAC", "LAL":"LAL", "MEM":"MEM",
    "MIA":"MIA", "MIL":"MIL", "MIN":"MIN", "NOP":"NOP", "NYK":"NYK",
    "OKC":"OKC", "ORL":"ORL", "PHI":"PHI", "PHO":"PHO", "POR":"POR",
    "SAC":"SAC", "SAS":"SAS", "TOR":"TOR", "UTA":"UTA", "WAS":"WAS",
}
TEAM_NAMES = {
    "ATL":"Atlanta Hawks", "BOS":"Boston Celtics", "BRK":"Brooklyn Nets", "CHO":"Charlotte Hornets", "CHI":"Chicago Bulls",
    "CLE":"Cleveland Cavaliers", "DAL":"Dallas Mavericks", "DEN":"Denver Nuggets", "DET":"Detroit Pistons", "GSW":"Golden State Warriors",
    "HOU":"Houston Rockets", "IND":"Indiana Pacers", "LAC":"Los Angeles Clippers", "LAL":"Los Angeles Lakers", "MEM":"Memphis Grizzlies",
    "MIA":"Miami Heat", "MIL":"Milwaukee Bucks", "MIN":"Minnesota Timberwolves", "NOP":"New Orleans Pelicans", "NYK":"New York Knicks",
    "OKC":"Oklahoma City Thunder", "ORL":"Orlando Magic", "PHI":"Philadelphia 76ers", "PHO":"Phoenix Suns", "POR":"Portland Trail Blazers",
    "SAC":"Sacramento Kings", "SAS":"San Antonio Spurs", "TOR":"Toronto Raptors", "UTA":"Utah Jazz", "WAS":"Washington Wizards",
}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ASML-course-project/1.0 (research notebook; respectful caching)"})

EXTERNAL_SALARY_URL = (
    "https://huggingface.co/datasets/Mr-Bridge/nba-salary-cap-contracts-2016-2026/"
    "resolve/main/player_salaries.csv"
)


def get_html(url: str, pause: float = 1.5, offline: bool = False) -> str:
    cache_file = CACHE / (re.sub(r"[^A-Za-z0-9_.-]", "_", url) + ".html")
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    if offline:
        raise FileNotFoundError(cache_file)
    for attempt in range(6):
        response = SESSION.get(url, timeout=30)
        if response.status_code != 429:
            response.raise_for_status()
            break
        retry_after = response.headers.get("Retry-After")
        wait = float(retry_after) if retry_after and retry_after.isdigit() else min(60.0, 10.0 * (attempt + 1))
        print(f"Rate limited for {url}; waiting {wait:.0f}s before retry {attempt + 1}/5.")
        time.sleep(wait)
    else:
        response.raise_for_status()
    cache_file.write_text(response.text, encoding="utf-8")
    time.sleep(pause)
    return response.text


def read_tables(url: str, offline: bool = False) -> list[pd.DataFrame]:
    html = get_html(url, offline=offline)
    # Basketball-Reference places some tables inside HTML comments.
    comments = re.findall(r"<!--(.*?)-->", html, flags=re.DOTALL)
    sources = [html, *comments]
    tables: list[pd.DataFrame] = []
    for source in sources:
        try:
            tables.extend(pd.read_html(io.StringIO(source)))
        except ValueError:
            pass
    return tables


def flat_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    def clean(col):
        if isinstance(col, tuple):
            return str(col[-1]).strip()
        text = str(col).strip()
        # html5lib can stringify a two-level header as "('Unnamed...', 'W')".
        match = re.match(r"^\('.*?',\s*'(.*?)'\)$", text)
        return match.group(1).strip() if match else text
    out.columns = [clean(col) for col in out.columns]
    return out


def find_table(tables: list[pd.DataFrame], required: set[str], preferred: str = "") -> pd.DataFrame:
    for table in tables:
        table = flat_columns(table)
        columns = {str(c).lower() for c in table.columns}
        if required.issubset(columns) and (not preferred or any(preferred in c for c in columns)):
            return table
    raise ValueError(f"Could not find table with columns {required}; inspect the cached HTML.")


def collect_standings(offline: bool = False) -> pd.DataFrame:
    rows = []
    for season, end_year in SEASONS.items():
        url = f"https://www.basketball-reference.com/leagues/NBA_{end_year}.html"
        try:
            tables = read_tables(url, offline=offline)
        except FileNotFoundError:
            continue
        for table in tables:
            table = flat_columns(table)
            lower = {str(c).lower() for c in table.columns}
            if {"w", "l", "w/l%"}.issubset(lower) and len(table.columns) >= 4:
                rename = {c: str(c).lower() for c in table.columns}
                table = table.rename(columns=rename)
                team_col = next(c for c in table.columns if c not in {"w", "l", "w/l%", "gb", "ps/g", "pa/g", "srs"})
                table = table.rename(columns={team_col: "team"})[["team", "w", "l", "w/l%"]].copy()
                table["team"] = table["team"].astype(str).str.replace(r"[*+]+$", "", regex=True).str.strip()
                # Division and conference subtotal rows also contain W/L columns.
                # Keep only the 30 canonical NBA team names so those rows cannot
                # become false team-season observations.
                table = table[table["team"].isin(TEAM_NAMES.values())]
                for _, row in table.iterrows():
                    rows.append({"season": season, "team": row["team"], "wins": row["w"], "losses": row["l"]})
    result = pd.DataFrame(rows).drop_duplicates(["season", "team"])
    result.to_csv(RAW / "team_season_results.csv", index=False)
    return result


def collect_rosters_and_salaries(offline: bool = False) -> pd.DataFrame:
    rows = []
    for season, end_year in SEASONS.items():
        for abbr in TEAM_ABBRS.values():
            url = f"https://www.basketball-reference.com/teams/{abbr}/{end_year}.html"
            try:
                tables = [flat_columns(t) for t in read_tables(url, offline=offline)]
            except FileNotFoundError:
                continue
            roster = next((t for t in tables if {"player", "pos"}.issubset({c.lower() for c in t.columns})), None)
            salary = next((t for t in tables if "salary" in {str(c).lower() for c in t.columns}), None)
            if roster is None or salary is None:
                raise ValueError(f"Missing roster or salary table for {abbr} {season}; inspect {url}.")
            roster = roster.rename(columns={c: str(c).lower() for c in roster.columns})
            salary = salary.rename(columns={c: str(c).lower() for c in salary.columns})
            roster = roster[["player", "pos"]].dropna().rename(columns={"pos": "position"})
            salary_col = next(c for c in salary.columns if str(c).lower() == "salary")
            salary_player_col = "player" if "player" in salary.columns else next(c for c in salary.columns if c not in {"rk", "salary"})
            salary = salary[[salary_player_col, salary_col]].dropna().rename(columns={salary_player_col: "player", salary_col: "salary"})
            merged = roster.merge(salary, on="player", how="inner")
            merged["season"] = season
            merged["team"] = TEAM_NAMES[abbr]
            rows.extend(merged[["season", "team", "player", "salary", "position"]].to_dict("records"))
    result = pd.DataFrame(rows)
    # Preserve the B-Ref result separately.  It may be incomplete if B-Ref
    # rate-limits a run; it must not overwrite a complete external salary file.
    result.to_csv(RAW / "player_salary_positions_bref.csv", index=False)
    return result


def collect_external_salaries(offline: bool = False) -> pd.DataFrame:
    """Download a complete player-salary table used for payroll totals.

    The dataset is a public CSV derived from the HoopsHype salary endpoint.
    It is used here because Basketball-Reference rate-limits repeated team-page
    requests.  Position labels are joined separately from the cached B-Ref
    roster extract when available.
    """
    source_target = RAW / "player_salaries_external_source.csv"
    target = RAW / "player_salaries_external.csv"
    if source_target.exists() or offline:
        if not source_target.exists():
            raise FileNotFoundError(source_target)
    else:
        response = requests.get(EXTERNAL_SALARY_URL, timeout=60)
        response.raise_for_status()
        source_target.write_bytes(response.content)

    salaries = pd.read_csv(source_target)
    required = {"season", "player", "salary", "team"}
    missing = required.difference(salaries.columns)
    if missing:
        raise ValueError(f"External salary file is missing columns: {sorted(missing)}")
    salaries["salary"] = pd.to_numeric(salaries["salary"], errors="coerce")
    salaries = salaries[salaries["season"].isin(SEASONS)].copy()
    salaries = salaries.dropna(subset=["season", "team", "player", "salary"])
    salaries.to_csv(target, index=False)

    # Attach B-Ref positions only where a cached roster match exists.  Salary
    # totals remain complete even when a position is unavailable.
    bref_path = RAW / "player_salary_positions_bref.csv"
    if bref_path.exists():
        positions = pd.read_csv(bref_path, usecols=["season", "team", "player", "position"])
        salaries = salaries.merge(positions, on=["season", "team", "player"], how="left")
    else:
        salaries["position"] = pd.NA
    salaries.to_csv(RAW / "player_salary_positions.csv", index=False)
    return salaries


if __name__ == "__main__":
    offline = "--offline" in sys.argv
    print("Collecting Basketball-Reference standings (offline cache only)..." if offline else "Collecting Basketball-Reference standings...")
    standings = collect_standings(offline=offline)
    print(f"Saved {len(standings)} team-season rows.")
    print("Collecting Basketball-Reference team roster and salary tables (offline cache only)..." if offline else "Collecting Basketball-Reference team roster and salary tables...")
    players = collect_rosters_and_salaries(offline=offline)
    print(f"Saved {len(players)} player-team-season rows.")
    print("Collecting complete external player salaries for payroll totals...")
    external = collect_external_salaries(offline=offline)
    print(f"Saved {len(external)} external salary rows across {external[['season','team']].drop_duplicates().shape[0]} team-seasons.")
    print("Salary-cap history remains a required input: save it as data/raw/salary_caps.csv using Basketball-Reference's salary-cap history table.")
