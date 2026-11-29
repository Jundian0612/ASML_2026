r"""Create new proposal EDA figures and audit game-level readiness; never fit models.

Run from ASML_2026:
  .\.venv-nba\Scripts\python.exe nba_payroll_roster_project/make_proposal_feedback_figures.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT.parent / ".venv-nba" / "mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SEASON = "2021-22"
COLORS = ["#4477AA", "#EE9944", "#228833"]
EXAMPLES = {
    "Denver Nuggets": "DEN",
    "Boston Celtics": "BOS",
    "Los Angeles Clippers": "LAC",
    "Toronto Raptors": "TOR",
    "Golden State Warriors": "GSW",
    "Phoenix Suns": "PHX",
    "Oklahoma City Thunder": "OKC",
}
SCATTER_TEAMS = ["Golden State Warriors", "Oklahoma City Thunder", "Phoenix Suns", "Boston Celtics", "Denver Nuggets"]
SHARES = ["guard_pct", "forward_pct", "center_pct"]
SALARY_SHARES = ["guard_salary_pct", "forward_salary_pct", "center_salary_pct"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def protect_baseline() -> dict:
    paths = [*ROOT.glob("data/raw/*"), *ROOT.glob("data/processed/*"),
             *ROOT.glob("figures/*.png"), *ROOT.glob("*.ipynb")]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths if path.is_file()}


def save(fig: plt.Figure, output: Path, name: str) -> None:
    with (output / f"{name}.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=180, facecolor="white")
    plt.close(fig)


def roster_plot(data: pd.DataFrame, output: Path, column: str) -> None:
    d = data[data.season.eq(SEASON)].sort_values([column, "team"], ascending=[False, True]).copy()
    assert d[column].is_monotonic_decreasing and len(d) == 30
    d.to_csv(output / f"figure_2_sorted_{column}_values.csv", index=False, mode="x")
    fig, ax = plt.subplots(figsize=(12, 11))
    left = np.zeros(len(d))
    for col, label, color in zip(SHARES, ("Guard", "Forward", "Center"), COLORS):
        ax.barh(d.team, d[col], left=left, color=color, label=label, height=0.76)
        for y, (team, value) in enumerate(zip(d.team, d[col])):
            if team in EXAMPLES:
                ax.text(left[y] + value / 2, y, f"{value:.1%}", ha="center", va="center",
                        fontsize=8.5, color="white" if col != "forward_pct" else "#202020")
        left += d[col].to_numpy()
    for tick in ax.get_yticklabels():
        if tick.get_text() in EXAMPLES:
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Share of players with an identified position", ylabel="",
           title=f"Figure 2. Roster composition ({SEASON}) | sorted by {column.split('_')[0].title()} share")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.title.set_fontsize(13)
    ax.title.set_position((0.5, 1.02))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper right", bbox_to_anchor=(0.98, 0.99), frameon=False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(0.02, 0.02, "Highest share at top; team name breaks ties only. Bold teams are discussion examples.\n"
             "Player-count shares are not playing-time shares or a five-player lineup. All 30 teams shown.", fontsize=9)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.91, bottom=0.10)
    save(fig, output, f"figure_2_sorted_{column}")


def label_examples(ax: plt.Axes, data: pd.DataFrame, column: str) -> None:
    offsets = [(10, -30), (8, 10), (8, 14), (-72, 15), (8, -18)]
    for team, offset in zip(SCATTER_TEAMS, offsets):
        row = data[(data.team == team) & (data.season == SEASON)].iloc[0]
        ax.scatter(row[column], row.win_pct, s=70, facecolors="none", edgecolors="#111111", linewidths=1.3, zorder=4)
        ax.annotate(f"{EXAMPLES[team]} 21-22", (row[column], row.win_pct), xytext=offset,
                    textcoords="offset points", fontsize=9,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#cccccc", "alpha": 0.92},
                    arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.7}, zorder=5)


def scatter_plots(data: pd.DataFrame, output: Path) -> None:
    specs = [
        ("figure_1_payroll_annotated", ["payroll_ratio"], ["Total payroll / salary cap"], "Figure 1. Payroll and winning percentage"),
        ("figure_3_positions_annotated", SHARES, ["Guard share", "Forward share", "Center share"], "Figure 3. Roster composition and winning percentage"),
        ("figure_4_salary_shares_annotated", SALARY_SHARES, ["Guard salary share", "Forward salary share", "Center salary share"], "Figure 4. Observed salary allocation and winning percentage"),
    ]
    season_colors = dict(zip(sorted(data.season.unique()), ["#4477AA", "#EE6677", "#228833", "#AA3377"]))
    for name, cols, labels, title in specs:
        multi = len(cols) > 1
        fig, axes = plt.subplots(1, len(cols), figsize=(17, 6.5) if multi else (11, 7), squeeze=False, sharey=True)
        for ax, column, label in zip(axes[0], cols, labels):
            for season, group in data.groupby("season", sort=True):
                ax.scatter(group[column], group.win_pct, color=season_colors[season], alpha=0.5, s=28, label=season)
            ax.set(xlabel=label, ylim=(0.12, 0.91), ylabel="Winning percentage" if ax is axes[0, 0] else "")
            ax.margins(x=0.23)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            if column != "payroll_ratio":
                ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=0.18)
            ax.set_axisbelow(True)
            label_examples(ax, data, column)
        handles, legends = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legends, loc="upper right", bbox_to_anchor=(0.98, 0.96), ncol=4, frameon=False)
        fig.suptitle(title, x=0.07, ha="left", fontsize=15)
        note = "120 team-seasons (2020-21 to 2023-24); labels identify selected 2021-22 examples; no new model fit.\n"
        note += "GSW: Golden State Warriors | OKC: Oklahoma City Thunder | PHX: Phoenix Suns | BOS: Boston Celtics | DEN: Denver Nuggets"
        if name.startswith("figure_4"):
            note += "\nPosition salary coverage is incomplete: the three shares do not necessarily sum to 100%."
        fig.text(0.02, 0.025, note, fontsize=9)
        fig.tight_layout(rect=(0.02, 0.15, 0.98, 0.88))
        save(fig, output, name)


def audit_games(games: pd.DataFrame, teams: pd.DataFrame) -> dict:
    expected = {"2020-21": 1080, "2021-22": 1230, "2022-23": 1230, "2023-24": 1230}
    assert games.groupby("season").size().to_dict() == expected
    assert not games.duplicated(["season", "date", "team_A", "team_B"]).any()
    assert not games.isna().any().any()
    assert games.A_home.isin([0, 1]).all() and games.A_win.isin([0, 1]).all()
    assert (games.team_A < games.team_B).all()
    assert (games.A_pts != games.B_pts).all()
    assert (games.A_win == (games.A_pts > games.B_pts).astype(int)).all()
    records = pd.concat([
        games[["season", "team_A", "A_win"]].rename(columns={"team_A": "team", "A_win": "win"}),
        games[["season", "team_B", "A_win"]].rename(columns={"team_B": "team", "A_win": "win"}).assign(win=lambda x: 1 - x.win),
    ])
    totals = records.groupby(["season", "team"]).agg(games=("win", "size"), observed_wins=("win", "sum")).reset_index()
    merged = teams.merge(totals, on=["season", "team"], validate="one_to_one", how="left")
    assert not merged.games.isna().any()
    assert (merged.games == merged.wins + merged.losses).all()
    assert (merged.observed_wins == merged.wins).all()
    features = ["total_payroll", "salary_cap", "payroll_ratio", *SHARES, *SALARY_SHARES]
    for side in ("A", "B"):
        joined = games.merge(teams[["season", "team", *features]], left_on=["season", f"team_{side}"],
                             right_on=["season", "team"], validate="many_to_one", how="left")
        for col in features:
            assert np.allclose(joined[f"{side}_{col}"], joined[col]), (side, col)
    for col in features:
        assert np.allclose(games[f"{col}_diff"], games[f"A_{col}"] - games[f"B_{col}"])
    return {"rows": len(games), "games_per_season": expected, "duplicate_games": 0, "missing_cells": 0,
            "score_target_consistent": True, "team_game_counts_and_wins_match_baseline": True,
            "team_season_features_and_differences_match_baseline": True,
            "research_unit": "one regular-season game per row",
            "existing_notebook_models": "team-season, not game-level",
            "game_level_model_trained": False, "as_of_feature_availability_verified": False,
            "leakage_warning": "Full-season payroll/roster repeated per game may contain future information; scores must not be predictors."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="proposal_feedback_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("run-id must be a single safe directory name")
    assert Path(sys.prefix).resolve() == (ROOT.parent / ".venv-nba").resolve(), "Use the NBA interpreter."
    baseline = protect_baseline()
    data = pd.read_csv(ROOT / "data/processed/team_season_complete_analysis.csv")
    games = pd.read_csv(ROOT / "data/processed/nba_per_game_classification.csv")
    assert len(data) == 120 and not data.duplicated(["season", "team"]).any()
    assert np.allclose(data[SHARES].sum(axis=1), 1)
    audit = audit_games(games, data)
    output = ROOT / "figures" / args.run_id
    output.mkdir(exist_ok=False)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    with threadpool_limits(limits=1):
        roster_plot(data, output, "guard_pct")
        roster_plot(data, output, "forward_pct")
        scatter_plots(data, output)
    cases = data[data.season.eq(SEASON) & data.team.isin(EXAMPLES)].copy()
    cases["abbreviation"] = cases.team.map(EXAMPLES)
    cases.to_csv(output / "discussion_examples_2021_22.csv", index=False, mode="x")
    write_json(output / "per_game_audit.json", audit)
    readme = f"""# Proposal 回饋圖表：{args.run_id}

## 做了什麼、怎麼做

讀取 [team-season baseline](../../data/processed/team_season_complete_analysis.csv)，
以四季 120 筆資料建立 Figure 1、3、4 的球隊標籤 scatter plots；Figure 2 依
{SEASON} 的 Guard／Forward share 降冪排序，比例相同時按隊名排序。
沒有訓練模型或重新 fit regression lines。

讀取 [per-game CSV](../../data/processed/nba_per_game_classification.csv)，查核
4,770 場的比賽數、勝場、比分標籤及 A/B features 是否對回 baseline。

## 修改與產出

本次採 PNG-only，不另產生 SVG。圖表、排序 CSV、球隊案例 CSV、
[per_game_audit.json](./per_game_audit.json) 與 [manifest.json](./manifest.json)
記錄數值、基本資料一致性及版本／hashes。這是新增結果，未覆寫先前版本。

## 如何重現

從 ASML_2026 根目錄執行以下命令，換成未使用的 run ID：

```powershell
.\\.venv-nba\\Scripts\\python.exe -B nba_payroll_roster_project\\make_proposal_feedback_figures.py --run-id NEW_UNIQUE_RUN_ID
```

使用 Windows NBA interpreter、單一 CPU worker；無隨機運算。程式與 requirements
hash 見 manifest；重現時核對原始碼及輸入版本，不覆寫既有 run 目錄。

## 限制

圖表仍是 team-season EDA，不是 per-game 模型結果。Position shares 是人數比例，
salary-position coverage 不完整；整季特徵的 as-of availability 尚未確認。
球隊案例是事後選出的示例，不代表因果效果。
完整解讀見 [研究狀態](../../docs/RESEARCH_STATUS.md)。
"""
    with (output / "README.md").open("x", encoding="utf-8") as stream:
        stream.write(readme)
    assert protect_baseline() == baseline, "Protected baseline changed during this run."
    git = lambda *cmd: subprocess.check_output(["git", *cmd], cwd=ROOT.parent, text=True).strip()
    write_json(output / "manifest.json", {
        "run_id": args.run_id, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
        "python": sys.version, "interpreter": sys.executable, "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"), "cpu_threads": 1, "models_fitted": False,
        "random_seed": None, "randomness": "No stochastic computations or model fits; deterministic sorting and selection.",
        "selection": "2021-22 Guard max/min (DEN/BOS), Forward max (LAC), near-max (TOR), high payroll (GSW), high wins (PHX), low payroll (OKC). Illustrations selected after inspecting data, not inference.",
        "original_figure_2_order": "Notebook cell 11 sorts win_pct descending, not team name.",
        "baseline_sha256": baseline, "baseline_unchanged": True,
        "script_sha256": sha256(Path(__file__)),
        "requirements_sha256": sha256(ROOT.parent / "requirements-nba.txt"),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "matplotlib", "threadpoolctl")},
        "outputs_sha256": {p.name: sha256(p) for p in output.iterdir() if p.is_file()},
    })
    print(output)
    print(json.dumps(audit, indent=2))
    print(cases[["team", *SHARES, "payroll_ratio", "wins", "losses", "win_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
