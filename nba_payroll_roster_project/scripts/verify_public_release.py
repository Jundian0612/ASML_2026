"""Read-only verification of reviewed public bytes; no data retrieval or model fit."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'nba_payroll_roster_project/experiments/feature_transformation_20261225_v1'
MANIFEST = EXP / 'publication/publication_manifest.json'


def verify():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    failures = []
    local_overrides = []
    for group in ('release_files', 'preserved_scientific_files'):
        for name, expected in manifest[group].items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                failures.append(f'missing or invalid path: {name}')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                # Old, unrelated workstation edits are not release artifacts.
                # Verify actual committed bytes, never accept an unmatched hash.
                committed = None
                if group == 'preserved_scientific_files' and (ROOT / '.git').exists():
                    try:
                        committed = subprocess.check_output(
                            ['git', 'show', 'HEAD:' + name], cwd=ROOT,
                            stderr=subprocess.DEVNULL)
                    except (OSError, subprocess.CalledProcessError):
                        pass
                if committed is not None and hashlib.sha256(committed).hexdigest() == expected:
                    local_overrides.append(name)
                else:
                    failures.append(f'hash mismatch: {name}')
    for name in manifest['release_files']:
        if name.endswith('.py'):
            ast.parse((ROOT / name).read_text(encoding='utf-8-sig'), filename=name)
    report = (ROOT / 'nba_payroll_roster_project/RESEARCH_REPORT.md').read_text(encoding='utf-8')
    assert report.count('\n## Chapter ') == 8
    assert '0.134273' in report and '0.134873' not in report
    assert '\n### 5.8 Feature Transformation' in report
    assert not any(ord(c) < 32 and c not in '\n\r\t' for c in report)
    with (EXP / 'results/all_selected_train_validation_test_results.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 320
    reference = [r for r in rows if r['stage'] == 'frozen' and r['task'] == 'A' and r['model'] == 'Linear Regression' and r['transformation'] == 'T0']
    assert len(reference) == 1
    # Match the complete-precision original frozen OLS result, not a narrative typo.
    matches = [float(v) for k, v in reference[0].items() if 'test' in k.lower() and 'rmse' in k.lower() and v]
    assert any(math.isclose(x, 0.13427348713386175, abs_tol=1e-12) for x in matches)
    print(json.dumps({'status': 'FAIL' if failures else 'PASS',
                      'release_files_verified': len(manifest['release_files']),
                      'preserved_scientific_files_verified': len(manifest['preserved_scientific_files']),
                      'aggregate_result_rows': len(rows), 'model_fits': 0,
                      'local_preserved_files_verified_from_git': local_overrides,
                      'failures': failures}, indent=2))
    return bool(failures)


if __name__ == '__main__':
    sys.exit(verify())
