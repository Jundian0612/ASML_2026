"""Seal additive extension artifacts after independent no-fit verification."""
from complete_extension_verification import *
import importlib, importlib.metadata, io, contextlib, shutil
import verify_extension_completion as verifier

def main():
    if (OUT/'completion_manifest.json').exists():raise FileExistsError('Already sealed')
    imports={}
    for name in ['pandas','numpy','scipy','sklearn','statsmodels','matplotlib','seaborn','jupyter','ipykernel','xgboost','pyarrow']:
        module=importlib.import_module(name);imports[name]=dict(import_success=True,version=version('scikit-learn' if name=='sklearn' else name))
    assert Path(sys.executable).resolve()==ROOT.parent/'.venv-nba/Scripts/python.exe'
    dump('logs/import_tests.json',dict(interpreter_relative='.venv-nba/Scripts/python.exe',packages=imports,cpu_threads=1))
    for filename in ['complete_extension_verification.py','diagnose_external_auc_ties.py','document_extension_completion.py','verify_extension_completion.py','seal_extension_completion.py']:
        p=OUT/'logs'/filename
        if p.exists():raise FileExistsError(p)
        shutil.copyfile(ROOT/filename,p)
    shutil.copyfile(ROOT.parent/'requirements-nba.txt',OUT/'logs/requirements_after.txt')
    # Only a separate publication index is refreshed: no science manifest or
    # historical package/output hashes are rewritten.
    pub=ROOT/'docs/publication/publication_manifest.json'
    shutil.copyfile(pub,OUT/'logs/publication_manifest_before.json')
    d=json.loads(pub.read_text(encoding='utf8'));changes=[]
    for k in ['../requirements-nba.txt','RESEARCH_REPORT.md']:
        old=d['files_sha256'][k];new=sha(ROOT/k)
        d['files_sha256'][k]=new;changes.append(dict(file=k,old_sha256=old,new_sha256=new,reason='Authorized environment pin/documentation extension only'))
    pub.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    dump('logs/publication_index_documentation_changes.json',changes)
    output=io.StringIO()
    with contextlib.redirect_stdout(output):verifier.main(preflight=True)
    evidence=json.loads(output.getvalue());dump('logs/independent_verification.json',evidence)
    final=read(OUT/'external40_final_verification.csv')
    dump('completion_manifest.json',dict(version=OUT.name,analysis='Post-test Exploratory Extension',seed=42,cpu_threads=1,
      external_execution_rows=40,external_primary_loss_reproduced=int(final.primary_loss_reproduced_9dp.sum()),external_all_reported_metrics_reproduced=int(final.reproduced_9dp.sum()),
      supersedes_intermediate_count_in='experiment_manifest.json',original_injury_rows_reproduced=4,new_fits=46,old_financial_refits=0,T60_refits=0,
      hyperparameter_search=False,formal_main_models_unchanged=True,independent_verification=evidence,packages={p:version(p) for p in ['pyarrow','pandas','numpy','scipy','scikit-learn','statsmodels','matplotlib','seaborn','xgboost']},
      source_manifests=['../external_followup_audit_20261212_v1/input_manifest_verification.csv','corrected_injury_source_manifest.csv'],
      limitations=['One external retention AUC is not an exact match','Unknown availability and salary retained','No exact same-season 2024-25 minutes','Original seven-reference list not uniquely identifiable','ESPN BPI official method/historical scores inaccessible this run'],
      outputs_sha256={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in OUT.rglob('*') if p.is_file()}))
    verifier.main()

if __name__=='__main__':
    with threadpool_limits(1):main()
