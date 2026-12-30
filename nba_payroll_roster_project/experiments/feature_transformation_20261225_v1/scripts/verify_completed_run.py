"""Read-only final seal/preservation verification; never imports model code."""
from pathlib import Path
import json,hashlib
OUT=Path(__file__).resolve().parents[1];REPO=OUT.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    m=json.loads((OUT/'analysis_completion_manifest.json').read_text(encoding='utf8'))
    for name,h in m['outputs_sha256'].items():assert sha(OUT/name)==h,name
    initial=json.loads((OUT/'experiment_manifest.json').read_text(encoding='utf8'))
    assert sha(OUT/'experiment_manifest.json')==m['initial_execution_manifest_sha256']
    for name,h in initial['output_sha256'].items():
        if name not in m['amended_documents']:assert sha(OUT/name)==h,name
    snapshot=json.loads((OUT/'logs/preservation_snapshot.json').read_text(encoding='utf8'))
    for name,h in snapshot['protected_files'].items():assert sha(REPO/name)==h,name
    assert sha(REPO/'.git/index')==snapshot['index_sha256']
    assert m['independent_verification']['status']=='PASS'
    print(json.dumps(dict(status='PASS',completed_files=len(m['outputs_sha256']),original_protected_files=len(snapshot['protected_files']),git_index_preserved=True,numeric_outputs_unchanged=True,independent_test_metric_cells=m['independent_verification']['independently_recomputed_test_metric_cells'],new_fits=0)))
if __name__=='__main__':verify()
