# Raw data instructions

The notebook expects these cached CSV files in this directory:

- `team_season_results.csv`: `season`, `team`, `wins`, `losses`
- `player_salary_positions.csv`: `season`, `team`, `player`, `salary`, `position`
- `salary_caps.csv`: `season`, `salary_cap`

Use Basketball-Reference for the data. The project includes `collect_bref_data.py`, which downloads and caches the standings, team roster positions, and team salary tables from URLs such as `https://www.basketball-reference.com/leagues/NBA_2025.html` and `https://www.basketball-reference.com/teams/BOS/2025.html`. It waits between uncached requests and does not overwrite cached HTML. Run it from the project directory after reviewing the site's access rules.

The current `salary_caps.csv` contains the five season salary-cap values transcribed from Basketball-Reference's salary-cap history. Keep the source URL and download date with any future refresh. Basketball-Reference notes that historical salary data can be inexact, so this definition must be reported as a limitation.

The default sample is 2020-21 through 2024-25. Change it only after confirming that every selected season is complete.
