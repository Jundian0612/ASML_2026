"""Verify the public package hashes and science, without model/data access."""
from pathlib import Path
import hashlib,json,csv,re

BASE=Path(__file__).resolve().parents[1]
REPO=BASE.parents[2]

def verify():
    manifest=json.loads((BASE/'publication_manifest.json').read_text(encoding='utf8'))
    for name,h in manifest['public_files_sha256'].items():
        path=REPO/name
        assert path.is_file(),name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==h,name
    assert manifest['primary_version']=='v2'
    checks=json.loads((BASE/'public_results/scientific_verification_summary.json').read_text(encoding='utf8'))
    assert set(checks['paired_prediction_max_errors'].values())=={0.0}
    assert checks['analysis_test_feature_label_reads']==0
    assert checks['analytical_max_error']<1e-10
    def rows(name):
        with (BASE/'public_results'/name).open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
    scenarios=rows('aggregate_scenario_results.csv');assert len(scenarios)==854
    forbidden={'game_id','row_id','actual','actual_outcome','target_value','game_date'}
    assert not forbidden.intersection(scenarios[0])
    for row in scenarios:
        q=[float(row[p]) for p in ['g','f','c']]
        assert min(q)>=0 and abs(sum(q)-1)<1e-10
        assert abs(float(row['difference_pp'])-100*float(row['difference']))<1e-10
        if row['task']=='B':assert 0<=float(row['prediction'])<=1
    for task,model,expected in [('A','Linear Regression',[.4845757911102842,.5360502278430115,.4331013543775569,.517171113636819]),('B','LDA',[.602560,.639402,.564518,.629031])]:
        d={r['scenario_id']:float(r['prediction']) for r in scenarios if r['task']==task and r['model']==model and r['profile_id']=='reference'}
        for sid,value in zip('ABCD',expected):assert abs(d[sid]-value)<1e-6,(model,sid)
    report=(REPO/'nba_payroll_roster_project/RESEARCH_REPORT.md').read_text(encoding='utf8')
    assert len(re.findall(r'^## Chapter \d+\.',report,re.M))==8
    assert '### 5.7 Experiment C' in report and '0.134273' in report and '0.134873' not in report
    assert report.count('$$')%2==0 and report.count('$`')==report.count('`$')
    print(json.dumps({'status':'PASS','public_files_verified':len(manifest['public_files_sha256']),'abstract_scenarios_verified':len(scenarios),'chapters':8,'fits':0,'pointwise_data_required':False}))

if __name__=='__main__':verify()
