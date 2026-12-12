"""Read-only verification of the aggregate consolidation. Never fit or predict."""
from consolidate_completed_research import *

def main():
    p=OUT/'consolidation_manifest.json';m=json.loads(p.read_text(encoding='utf8'))
    for path,h in m['outputs_sha256'].items():assert sha(OUT/path)==h,path
    for path,h in m['candidate_sha256'].items():assert sha(ROOT.parent/path)==h,path
    available=[];unavailable=[]
    for path,h in m['source_sha256'].items():
        if (ROOT/path).exists():assert sha(ROOT/path)==h,path;available.append(path)
        else:unavailable.append(path)
    d=read(OUT/'all_research_results.csv');assert len(d)==348
    for task,n in [('A',58),('B',74)]:
        for year in [2024,2025]:assert len(d[d.task.eq(task)&d.evaluation_season_end.eq(year)&d.research_positioning.str.startswith('Original')])==n
    for r in d[d.RMSE.notna()|d.Log_Loss.notna()].itertuples():
        k='RMSE' if r.task=='A' else 'Log_Loss';v=getattr(r,k);b=getattr(r,'baseline_'+k)
        assert abs(r.absolute_improvement-(b-v))<1e-12
    assert len(read(OUT/'verified_seven_references.csv'))==7
    assert len(read(OUT/'complete_figure_inventory.csv'))==53
    report=(ROOT/'RESEARCH_REPORT.md').read_text(encoding='utf8')
    assert len(re.findall(r'^## Chapter \d+\.',report,re.M))==18
    assert report.count('$')%2==0 and report.count('$$')%2==0
    for expected in ['0.134273','0.131047','0.628417','0.626310']:assert expected in report
    # Verify that every displayed full core-result row agrees with its CSV.
    core=read(OUT/'core_feature_block_results.csv')
    for task,cols in [('A',['RMSE','MAE','R_squared']),('B',['Log_Loss','Accuracy','ROC_AUC','Brier_Score','Precision','Recall','F1_score'])]:
        for year in [2024,2025]:
            q=core[core.task.eq(task)&core.evaluation_season_end.eq(year)]
            t=table(q[['feature_block','n_training','n_evaluation']+cols+['absolute_improvement','relative_improvement']])
            for line in t.splitlines()[2:]:assert line in report,('Report row not equal to aggregate CSV',task,year,line)
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT.parent).strip()
    print(json.dumps(dict(status='PASS',aggregate_rows=len(d),full_core_rows=len(core),figure_entries=53,verified_doi_records=7,source_hashes_available=len(available),source_hashes_unavailable=unavailable,models_fit=0,new_prediction=False,staged_files=0),ensure_ascii=False,indent=2))

if __name__=='__main__':
    with threadpool_limits(1):main()
