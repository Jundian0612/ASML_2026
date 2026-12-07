# Public Research Documentation Package

This directory contains source/version metadata, definitions, course references, figure navigation and aggregate-publication verification metadata. It is a separate documentation derivative; original scientific manifests and outputs are unchanged.

Start with the [18-chapter report](../../RESEARCH_REPORT.md), [Documentation Index](../INDEX.md), [Results Index](../RESULTS_INDEX.md) and [Reproducibility Guide](../REPRODUCIBILITY.md).

No training, tuning, new predictions or slides were produced. Source/integrated datasets, individual predictions, models and private logs are not included. [Publication Scope](PUBLICATION_SCOPE.md) explains rights and replay limitations. [Artifact Manifest](artifact_manifest.json) hashes unchanged original results; [Publication Manifest](publication_manifest.json) hashes reviewed release files. Verification command from the Repository root:

```powershell
.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\verify_publication.py
```
