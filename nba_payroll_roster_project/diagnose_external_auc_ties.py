"""Two fixed F0 retention rows: test raw-input vs saved-CSV numeric ordering.

Reconstructs exact documented upstream transformations, not an outcome-driven
feature/sample/parameter change. External CLI/downloader/writers stay disabled.
"""
from complete_extension_verification import *
import build_public_nba_research_dataset as original
import prepare_prediction_stage1 as stage1

def main():
    manifest=read(PRIOR/'input_manifest_verification.csv')
    paths={r.file:ROOT/r.matching_local_paths.split(';')[0] for r in manifest.itertuples()}
    for r in manifest.itertuples():assert sha(paths[r.file])==r.expected_sha256
    class Cache:
        def __truediv__(self,name):
            return paths.get(name.removeprefix('A_json/'),OLD/'sources'/('absent_'+name.replace('/','_')))
    tree=ast.parse((EXT/'nba_feature_followup.py').read_text(encoding='utf8'))
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['load_tables','salary_features','build_features']]
    env=dict(pd=pd,np=np,TEAM=TEAM,GROUPS=GROUPS,YEARS=range(2021,2026))
    exec(compile(ast.Module(body=functions,type_ignores=[]),'reviewed_pure_upstream','exec'),env)
    roster,games,standings=env['load_tables'](Cache(),original)
    shares=read(OUT/'exact_position_minute_shares.csv',dtype={'team_id':str})
    history=read(OUT/'historical_retention.csv',dtype={'team_id':str})
    salary,_=env['salary_features'](Cache(),roster,original)
    a,b=env['build_features'](roster,games,standings,shares,history,salary,stage1)
    supplied=read(EXT/'nba_followup_metrics.csv');rows=[];pred=[];f0=stage1.feature_sets()['B']['F0']
    for year in [2024,2025]:
        tr=b[b.season_end_year.between(2023,year-1)].copy();te=b[b.season_end_year.eq(year)].copy()
        tr['target']=tr.home_win;te['target']=te.home_win
        m,p=fit('B',tr,te,f0)
        old=supplied[(supplied.task=='B')&(supplied.model=='F0_retention_matched')&(supplied.evaluation_season_end==year)].iloc[0]
        rows.append(dict(task='B',model='F0_retention_matched',evaluation_season_end=year,n_training=len(tr),n_evaluation=len(te),**m,**{'supplied_'+k:old[k] for k in ['log_loss','auc','accuracy']},reproduced_9dp=all(abs(m[k]-old[k])<=5.1e-10 for k in ['log_loss','auc','accuracy']),upstream='exact original raw transformations; unchanged rule and estimator'))
        pred.extend(dict(task='B',model='F0_retention_matched',evaluation_season_end=year,row_id='B:'+gid,actual=y,prediction=z) for gid,y,z in zip(te.game_id,te.target,p))
    save('exact_upstream_retention_diagnostic.csv',pd.DataFrame(rows));save('exact_upstream_retention_predictions.csv',pd.DataFrame(pred))
    print(pd.DataFrame(rows)[['evaluation_season_end','log_loss','auc','reproduced_9dp']].to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):main()
