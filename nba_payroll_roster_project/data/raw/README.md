# Raw data instructions

The notebook expects these cached CSV files in this directory:

- `team_season_results.csv`: `season`, `team`, `wins`, `losses`
- `player_salary_positions.csv`: external player salary rows joined to Basketball-Reference positions when available; `season`, `team`, `player`, `salary`, `position`
- `player_salary_positions_bref.csv`: the locally cached Basketball-Reference roster/salary extract. This is retained for auditability and may be incomplete when B-Ref rate-limits uncached requests.
- `player_salaries_external_source.csv`: downloaded source CSV containing the full public salary history.
- `player_salaries_external.csv`: filtered player salary rows for the seven analysis seasons. The public dataset reports HoopsHype salary snapshots and is used for payroll totals; it does not claim to be official tax accounting.
- `salary_caps.csv`: `season`, `salary_cap`

Basketball-Reference remains the primary source for standings and roster positions. The project includes `collect_bref_data.py`, which downloads and caches those pages and never overwrites cached HTML. Because B-Ref rate-limited repeated team-page requests during collection, complete player salary totals are obtained from the documented public HoopsHype-derived CSV at Hugging Face. This hybrid design prevents missing payrolls from being silently treated as zero or as complete B-Ref observations.

The current `salary_caps.csv` contains the six season salary-cap values. The 2025-26 value is the official $154,647,000 cap announced by the NBA. Keep the source URL and download date with any future refresh. Salary definitions can differ across public sources, so this must be reported as a limitation.

The default sample is 2020-21 through 2024-25. Change it only after confirming that every selected season is complete.
