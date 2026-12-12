"""Final no-fit checks and draft corrections; preserves all prior science outputs."""
from consolidate_completed_research import *
import finalize_consolidation_review as review

def main():
    if (OUT/'consolidation_manifest.json').exists():raise FileExistsError('Completed consolidation is immutable')
    old=read(OUT/'all_research_results.csv')
    # Feature-set comparisons omit the three no-feature baselines. Restore their
    # six season rows from the already-frozen family table, never by retraining.
    d=pd.concat([pd.DataFrame(formal()),old[old.research_positioning.eq('Post-test Exploratory Extension')]],ignore_index=True)
    assert len(d)==348
    d.to_csv(OUT/'all_research_results.csv',index=False)
    d[d.task.eq('A')].to_csv(OUT/'complete_regression_results.csv',index=False)
    d[d.task.eq('B')].to_csv(OUT/'complete_classification_results.csv',index=False)
    for task,expected in [('A',58),('B',74)]:
        for year in [2024,2025]:assert len(d[d.task.eq(task)&d.evaluation_season_end.eq(year)&d.research_positioning.str.startswith('Original')])==expected
    scored=d.RMSE.notna()|d.Log_Loss.notna()
    for r in d[scored].itertuples():
        loss='RMSE' if r.task=='A' else 'Log_Loss';v=getattr(r,loss);b=getattr(r,'baseline_'+loss)
        assert abs(r.absolute_improvement-(b-v))<1e-12
        assert abs(r.relative_improvement-(b-v)/b)<1e-12
    for p in [ROOT/'RESEARCH_REPORT.md',ROOT/'docs/INDEX.md',ROOT/'docs/publication/RESEARCH_STATUS_PUBLIC.md',ROOT/'docs/RESEARCH_STATUS.md']+list(OUT.glob('*.md')):
        s=p.read_text(encoding='utf8');s=s.replace('342-row','348-row').replace('342列','348列').replace('342 result','348 result');p.write_text(s,encoding='utf8')
    # Keep authoring program documentation consistent for later lawful replays.
    for name in ['prepare_consolidated_documentation.py','finalize_consolidation_review.py']:
        p=ROOT/name;s=p.read_text(encoding='utf8').replace('342列','348列').replace('342 rows','348 rows');p.write_text(s,encoding='utf8')
    rows=[]
    for block in list(FSETS)+['top1_salary_share','top3_salary_share','top5_salary_share','hhi','normalized_hhi','gini','position_salary_concentration','minutes','historical_retention','injury','salary_weighted_availability']:
        rows.append(dict(feature_block=block,formula=FORMS[block],EDA='Completed' if block!='salary_weighted_availability' else 'Reference bounds only',statistical_analysis='Descriptive; not established causal/significant effect',regression_ML='Not performed: game-specific status not an annual lagged predictor' if block=='injury' else 'Not performed: insufficient status/membership evidence' if block=='salary_weighted_availability' else 'Completed',classification_ML='Not performed: unreliable point feature' if block=='salary_weighted_availability' else 'Completed',research_positioning='Original frozen protocol' if block in FSETS else 'Post-test Exploratory Extension',source='complete_regression_results.csv / complete_classification_results.csv'))
    with (OUT/'feature_block_completion_matrix.csv').open('x',encoding='utf8',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)
    # Publish independently recalculated reproduction verdicts, never the supplied
    # six originals or their complete original data tables.
    e=read(E2/'external40_final_verification.csv')
    verdict=e[['task','model','evaluation_season_end','primary_loss_reproduced_9dp','reproduced_9dp']].copy()
    save('external_reproduction_verdicts.csv',verdict)
    with (OUT/'README.md').open('a',encoding='utf8') as f:f.write('\n- [Feature completion matrix](feature_block_completion_matrix.csv): Injury regression and incomplete availability explicitly not fitted.\n- [40-row reproduction verdicts](external_reproduction_verdicts.csv): 40 primary,39 all metrics; not the supplied original data.\n- [No-feature baselines](complete_regression_results.csv) include original mean/persistence/prior configurations; the feature-set table alone does not contain these baselines.\n')
    with (ROOT/'docs/RESEARCH_STATUS.md').open('a',encoding='utf8') as f:f.write('\nFinal table completeness check corrected the current consolidation draft from342 to348 rows: restored six already-frozen season rows for Mean, Previous-WP and Majority/Prior baselines omitted by the feature-set-only table. No scientific result changed and no experiment reran. Three older untracked check JSON files contain workstation paths; originals preserved and narrowly ignored, never added to candidates.\n')
    # Recheck candidate scope after these edits. The original privacy findings stay
    # private and unchanged; a new private snapshot records final review results.
    old_open=Path.open
    # review.audit intentionally uses exclusive creation for its private logs;
    # give this final pass distinct log filenames instead of overwriting them.
    original_private=review.PRIVATE
    final_private=PRIVATE/'final_check';final_private.mkdir(exist_ok=False)
    # Its read inventory is needed at the new location as well; no extra data copy.
    import shutil
    shutil.copyfile(PRIVATE/'full_research_read_inventory.csv',final_private/'full_research_read_inventory.csv')
    review.PRIVATE=final_private
    candidates,summary,sizes=review.audit()
    summary.update(aggregate_rows=348,regression_rows=int(d.task.eq('A').sum()),classification_rows=int(d.task.eq('B').sum()),original_frozen_configurations=132,known_ignored_legacy_path_documents=3,formal_model_development_reopened=False)
    review.PRIVATE=original_private
    # Include the check program and generated review summary in the explicit list.
    candidates.extend([Path(__file__).resolve(),OUT/'repository_review_summary.json'])
    candidates=list(dict.fromkeys(candidates))
    summary['candidate_files']=len(candidates)+1 # plus the public manifest itself
    (OUT/'repository_review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    paths=[dict(path=os.path.relpath(p,ROOT.parent).replace('\\','/'),bytes=p.stat().st_size,reason='Reviewed candidate only; not staged') for p in candidates]
    paths.append(dict(path=os.path.relpath(OUT/'consolidation_manifest.json',ROOT.parent).replace('\\','/'),bytes=None,reason='Final public hash manifest; not staged'))
    pd.DataFrame(paths).to_csv(OUT/'recommended_commit_files.csv',index=False)
    # Public index maintenance is separate from frozen scientific manifests.
    # Original unchanged-artifact hashes must still pass the existing verifier.
    subprocess.run([str(ROOT.parent/'.venv-nba/Scripts/python.exe'),'-X','utf8','-B',str(ROOT/'verify_publication.py'),'--build-manifest'],check=True,cwd=ROOT.parent,capture_output=True)
    manifest=dict(version=OUT.name,analysis='Documentation consolidation only; original formal and post-test exploratory results remain distinct',models_fit=0,new_prediction=False,hyperparameter_search=False,commit=False,push=False,aggregate_rows=348,source_dataset_version='course_research_20261206_v6',source_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [P2/'selected_models.json',P3/'final_feature_set_comparison.csv',P3/'final_model_comparison.csv',E2/'completion_manifest.json']},outputs_sha256={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in OUT.rglob('*') if p.is_file()},candidate_sha256={os.path.relpath(p,ROOT.parent).replace('\\','/'):sha(p) for p in candidates})
    with (OUT/'consolidation_manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    with threadpool_limits(1):main()
