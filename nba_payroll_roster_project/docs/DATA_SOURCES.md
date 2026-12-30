# Raw data instructions

This document was moved from data/raw during the 2026-11-28 folder organization. The notebook expects these cached CSV files in `data/raw/` (local-only), not in this documentation directory:

- `team_season_results.csv`: `season`, `team`, `wins`, `losses`
- `player_salary_positions.csv`: external player salary rows joined to Basketball-Reference positions when available; `season`, `team`, `player`, `salary`, `position`
- `player_salary_positions_bref.csv`: the locally cached Basketball-Reference roster/salary extract. This is retained for auditability and may be incomplete when B-Ref rate-limits uncached requests.
- `player_salaries_external_source.csv`: downloaded source CSV containing the full public salary history.
- `player_salaries_external.csv`: filtered player salary rows for the seven analysis seasons. The public dataset reports HoopsHype salary snapshots and is used for payroll totals; it does not claim to be official tax accounting.
- `salary_caps.csv`: `season`, `salary_cap`

Basketball-Reference remains the primary source for standings and roster positions. The project includes `collect_bref_data.py`, which downloads and caches those pages and never overwrites cached HTML. Because B-Ref rate-limited repeated team-page requests during collection, complete player salary totals are obtained from the documented public HoopsHype-derived CSV at Hugging Face. This hybrid design prevents missing payrolls from being silently treated as zero or as complete B-Ref observations.

The local `salary_caps.csv` has seven records including 2019-20, as recorded in the research status. The 2025-26 value is $154,647,000. Keep the source URL and download date with any future refresh. Salary definitions can differ across public sources, so this must be reported as a limitation.

The historical intended sample was 2020-21 through 2024-25; the actual complete-case baseline is 2020-21 through 2023-24. Later seasons require an audit before inclusion. See the [public research report](../RESEARCH_REPORT.md) and [replay guide](REPRODUCIBILITY.md).

## Current Publication Scope

The description above documents historical collection, not the final integrated design. Source and processed row CSVs are retained locally but not redistributed in the current tree. See the [final data dictionary](publication/data_dictionary.md) and [source/version manifest](publication/dataset_manifest.json). No data are downloaded again for this release. Public availability alone does not establish redistribution permission.
