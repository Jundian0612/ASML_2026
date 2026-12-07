"""Verify released documentation and frozen aggregates; never fit/predict/load models."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PUB=ROOT/'docs/publication'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frame(p):return pd.read_csv(p,float_precision='round_trip',low_memory=False)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--build-manifest',action='store_true');args=parser.parse_args()
    artifacts=json.loads((PUB/'artifact_manifest.json').read_text(encoding='utf-8'))
    for name,digest in artifacts['original_artifact_sha256'].items():
        assert sha(ROOT/name)==digest,name
    names=['../README.md','../.gitignore','../.gitattributes','../requirements-nba.txt','README.md','RESEARCH_REPORT.md','verify_publication.py','docs/INDEX.md','docs/README.md','docs/RESULTS_INDEX.md','docs/REPRODUCIBILITY.md']
    names+=['download_existing_nba_datasets.py','build_public_nba_research_dataset.py','audit_salary_public_sources.py','prepare_prediction_stage1.py','run_prediction_phase2.py','run_prediction_phase3.py','test_prediction_stage1.py','test_prediction_phase2.py','test_prediction_phase3.py','validate_prediction_phase2.py','validate_prediction_phase3.py']
    names+=['docs/reorganization_20261128.json','figures/proposal_feedback_20261128_v1/manifest.json','figures/proposal_feedback_20261128_v2/manifest.json']
    names+=[p.relative_to(ROOT).as_posix() for p in PUB.rglob('*') if p.is_file() and p.name not in {'publication_manifest.json','publication_checks.json'}]
    names+=list(artifacts['original_artifact_sha256'])
    files=sorted(set(names));missing=[n for n in files if not (ROOT/n).is_file()];assert not missing,missing
    # Never display matching private values; only a type/path if verification fails.
    private=re.compile(r'[A-Za-z]:[\\/]+(?:Users|Program Files|Windows)[\\/]+|\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')
    bad=[];private_files=[]
    for n in files:
        p=ROOT/n
        assert p.stat().st_size<100*1024*1024,n
        if p.suffix in {'.md','.py','.json','.csv','.bib'}:
            text=p.read_text(encoding='utf-8-sig')
            if private.search(text):private_files.append(n)
            if p.suffix=='.md':
                for ref in re.findall(r'\]\(([^)]+)\)',text):
                    ref=ref.strip('<>').split('#')[0]
                    pending_manifest=args.build_manifest and (p.parent/ref).resolve()==(PUB/'publication_manifest.json').resolve()
                    if ref and '://' not in ref and not (p.parent/ref).exists() and not pending_manifest:bad.append((n,ref))
                assert text.count('```')%2==0,n
    assert not private_files,('Private patterns',private_files)
    assert not bad,('Broken links',bad)
    report=(ROOT/'RESEARCH_REPORT.md').read_text(encoding='utf-8')
    assert len(re.findall(r'^## Chapter \d+\.',report,re.M))==18
    assert report.count('$$')%2==0 and report.count('$')%2==0
    assert '\\[' not in report and '\\]' not in report
    assert '\ufffd' not in report
    # Validate key numerical claims against unchanged frozen tables.
    results=frame(ROOT/'results/prediction_phase3_20261207_v2/final_feature_set_comparison.csv')
    for model,fs,column,expected in [('Linear Regression','F0','test_RMSE',.131047),('Linear Regression','F7','test_RMSE',.134273),('LDA','F0','test_Log_Loss',.626310),('LDA','F7','test_Log_Loss',.628417)]:
        d=results[(results.model==model)&(results.feature_set==fs)];assert len(d)==1
        assert abs(d.iloc[0][column]-expected)<.0000005
        assert f'{expected:.6f}' in report
    lda=results[(results.model=='LDA')&(results.feature_set=='F7')].iloc[0]
    assert [int(lda['test_'+c]) for c in ['TN','FP','FN','TP']]==[291,270,159,510]
    np.testing.assert_allclose(lda.test_Accuracy,(291+510)/1230,rtol=1e-12)
    np.testing.assert_allclose(lda.test_Recall,510/(510+159),rtol=1e-12)
    np.testing.assert_allclose(lda.test_Specificity,291/(291+270),rtol=1e-12)
    search=frame(ROOT/'results/prediction_phase2_20261206_v3/hyperparameter_search_results.csv')
    assert len(search)==300 and search.status.eq('ok').all()
    frozen=json.loads((ROOT/'results/prediction_phase2_20261206_v3/selected_models.json').read_text(encoding='utf-8'))
    assert sum(map(len,frozen['models'].values()))==132
    assert frozen['winners']['A']['overall']['model']=='Linear Regression'
    assert frozen['winners']['B']['overall']['model']=='LDA'
    inv=frame(PUB/'figure_inventory.csv');assert len(inv)==34
    for row in inv.itertuples():
        assert sha(ROOT/row.file_path)==row.png_sha256
        assert sha(ROOT/row.pdf_path)==row.pdf_sha256
    bib=(PUB/'references.bib').read_text(encoding='utf-8');assert bib.count('{')==bib.count('}')
    keys=re.findall(r'@\w+\{([^,]+),',bib);assert len(keys)==len(set(keys))
    publication=PUB/'publication_manifest.json'
    if args.build_manifest:
        value=dict(version='documentation_release_20261207_v1',files_sha256={n:sha(ROOT/n) for n in files},
          original_artifacts=len(artifacts['original_artifact_sha256']),no_training=True,no_new_predictions=True,
          scope='Reviewed additions only; not certification of pre-existing history or third-party redistribution rights.',
          byte_preservation='Scoped .gitattributes preserves reviewed source/artifact bytes across clones.')
        publication.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    else:
        value=json.loads(publication.read_text(encoding='utf-8'))
        for n,h in value['files_sha256'].items():assert sha(ROOT/n)==h,n
    check=dict(chapters=18,report_characters=len(report),reviewed_files=len(files),original_artifacts=len(artifacts['original_artifact_sha256']),formal_png=34,formal_pdf=34,
      candidates=300,frozen_configurations=132,broken_relative_links=bad,private_patterns_in_reviewed_text=private_files,
      math_delimiter_check='balanced',references=len(keys),no_model_fit=True,no_new_prediction=True,
      limitations='Static checks do not substitute for human visual review or license review; history gate is separate.')
    if args.build_manifest:(PUB/'publication_checks.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(check,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
