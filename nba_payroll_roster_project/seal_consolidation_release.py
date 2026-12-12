"""Seal current reviewed documentation; no staging, model fitting or networking."""
from consolidate_completed_research import *
import finalize_consolidation_review as review

def main():
    if (OUT/'consolidation_manifest.json').exists():raise FileExistsError('Already sealed')
    # Clarifications affect draft narrative only, not a prior scientific artifact.
    p=OUT/'CONSOLIDATED_RESEARCH.md';s=p.read_text(encoding='utf8')
    s=s.replace('Top1/3/5在2024–25 A/B均惡化','Top1/3/5在2024–25 A/B的primary Loss均惡化')
    s=s.replace('這是已看Test後的探索結果，沒有獨立顯著性證據。','這是已看Test後的探索結果，沒有獨立顯著性證據。B Minutes在2024–25 Accuracy64.3089%低於同樣本F0的64.7154%，改善不代表每項指標都變好。')
    p.write_text(s,encoding='utf8')
    with (OUT/'README.md').open('a',encoding='utf8') as f:f.write('\nRead-only verification from repository root: `.venv-nba/Scripts/python.exe -B nba_payroll_roster_project/verify_consolidation_release.py`. Public hashes can be verified without private inputs; unavailable original source archives are reported, not silently reconstructed.\n')
    with (OUT/'PUBLICATION_REVIEW.md').open('a',encoding='utf8') as f:f.write('\n## Final Observations\n\n348 aggregate rows include all132 original frozen configurations at two evaluation stages and84 exploratory/status rows. Full core displayed tables are checked against the CSVs. Three older untracked JSON checks contained workstation paths: preserved locally and narrowly ignored, not proposed for commit. No new candidate credential, capability link or workstation-path finding was detected. Original figure moves/deletions remain separate user work.\n')
    with (ROOT/'docs/RESEARCH_STATUS.md').open('a',encoding='utf8') as f:f.write('\nFinal report prose was regenerated from the untouched frozen tables/backup after a draft-only numerical-literal check failed. All displayed core rows are now checked directly against aggregate CSV lines; no model or scientific result was edited. Read-only aggregate verification is provided by verify_consolidation_release.py.\n')
    # Use a fresh private log destination; never overwrite earlier audit evidence.
    import shutil
    private=PRIVATE/'seal_check';private.mkdir(exist_ok=False)
    shutil.copyfile(PRIVATE/'full_research_read_inventory.csv',private/'full_research_read_inventory.csv')
    review.PRIVATE=private
    candidates,summary,sizes=review.audit()
    additions=[ROOT/n for n in ['verify_final_consolidation.py','verify_consolidation_release.py','seal_consolidation_release.py']]+[OUT/'repository_review_summary.json']
    candidates=list(dict.fromkeys(candidates+additions))
    summary.update(aggregate_rows=348,regression_rows=151,classification_rows=197,original_frozen_configurations=132,known_ignored_legacy_path_documents=3,formal_model_development_reopened=False,candidate_files=len(candidates)+1)
    (OUT/'repository_review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    # Additions were not in the older audit helper's explicit code list. Check
    # their text too, without logging any matched value.
    pattern=re.compile(r'[A-Za-z]:[\\/]+(?:Users|Windows|Program Files)[\\/]+|\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')
    for p in additions:assert not pattern.search(p.read_text(encoding='utf8')),p.name
    entries=[dict(path=os.path.relpath(p,ROOT.parent).replace('\\','/'),bytes=p.stat().st_size,reason='Explicit reviewed candidate only; not staged') for p in candidates]
    entries.append(dict(path=os.path.relpath(OUT/'consolidation_manifest.json',ROOT.parent).replace('\\','/'),bytes=None,reason='Own public hash manifest; not staged'))
    for _ in range(3):
        pd.DataFrame(entries).to_csv(OUT/'recommended_commit_files.csv',index=False)
        for r in entries:
            p=ROOT.parent/r['path']
            if p.exists():r['bytes']=p.stat().st_size
    subprocess.run([str(ROOT.parent/'.venv-nba/Scripts/python.exe'),'-X','utf8','-B',str(ROOT/'verify_publication.py'),'--build-manifest'],check=True,cwd=ROOT.parent)
    m=dict(version=OUT.name,analysis='Documentation only: original frozen results and post-test exploratory extension remain distinct',models_fit=0,new_prediction=False,hyperparameter_search=False,commit=False,push=False,aggregate_rows=348,source_dataset_version='course_research_20261206_v6',source_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [P2/'selected_models.json',P3/'final_feature_set_comparison.csv',P3/'final_model_comparison.csv',E2/'completion_manifest.json']},outputs_sha256={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in OUT.rglob('*') if p.is_file()},candidate_sha256={os.path.relpath(p,ROOT.parent).replace('\\','/'):sha(p) for p in candidates})
    with (OUT/'consolidation_manifest.json').open('x',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False,indent=2)
    import verify_consolidation_release as verifier
    verifier.main()
    print('Reviewed candidate files including manifest:',len(candidates)+1)

if __name__=='__main__':
    with threadpool_limits(1):main()
