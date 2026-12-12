"""Offline, single-thread extension completion. Never modifies previous run outputs.

Only two reviewed pure data functions are extracted from the immutable external
script AST; its imports, downloader, main and writer are never executed.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import ast, gzip, json, hashlib, time, sys
from importlib.metadata import version
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (log_loss, roc_auc_score, brier_score_loss, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix, mean_squared_error, mean_absolute_error)
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/os.environ.get('NBA_EXTENSION_RUN_ID','extension_completion_20261212_v2')
PRIOR=ROOT/'results/external_followup_audit_20261212_v1'
OLD=ROOT/'results/external_followup_audit_20261211_v1'
DATA=ROOT/'data/datasets/course_research_20261206_v6'
S1=ROOT/'results/prediction_stage1_20261206_v2'
EXT=ROOT/'data/nba_followup'
TEAM=['season_end_year','team_id']
GROUPS=['guard','forward','center','unknown_position']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,**kw): return pd.read_csv(p,float_precision='round_trip',**kw)
def save(name,df):
    p=OUT/name
    if p.exists():
        assert p.read_bytes()==df.to_csv(index=False).encode('utf8'),'Existing incomplete output differs: '+name
        return
    df.to_csv(p,index=False)
def dump(name,v):
    if (OUT/name).exists():
        assert json.loads((OUT/name).read_text(encoding='utf8'))==v
        return
    with (OUT/name).open('x',encoding='utf8') as f: json.dump(v,f,ensure_ascii=False,indent=2,default=str)
def md(name,s):
    if (OUT/name).exists():
        assert (OUT/name).read_text(encoding='utf8')==s
        return
    with (OUT/name).open('x',encoding='utf8') as f:f.write(s)
def tab(df):
    d=df.copy().fillna('NA')
    return '| '+' | '.join(d.columns)+' |\n|'+ '|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in d.itertuples(index=False,name=None))

def cmetrics(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float);c=p>=.5
    tn,fp,fn,tp=confusion_matrix(y,c,labels=[0,1]).ravel()
    return dict(log_loss=log_loss(y,p),auc=roc_auc_score(y,p),accuracy=accuracy_score(y,c),
        brier=brier_score_loss(y,p),precision=precision_score(y,c,zero_division=0),
        recall=recall_score(y,c,zero_division=0),f1=f1_score(y,c,zero_division=0),
        specificity=tn/(tn+fp),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def frames():
    dfs={}
    for task in ['A','B']:
        parts=[]
        for split in ['train','validation','test']:
            d=read(S1/f'splits/{task}/{split}_features.csv',dtype={'game_id':str,'team_id':str,'home_team_id':str,'away_team_id':str})
            y=read(S1/(f'sealed_test_labels/{task}/test_labels.csv' if split=='test' else f'splits/{task}/{split}_labels.csv'))
            assert d.row_id.tolist()==y.row_id.tolist()
            d['target']=y.iloc[:,-1].to_numpy();parts.append(d)
        dfs[task]=pd.concat(parts,ignore_index=True)
    return dfs,json.loads((S1/'feature_sets.json').read_text())

def merge_annual(dfs,annual,cols):
    annual=annual[TEAM+cols].copy();annual.season_end_year+=1
    annual=annual.rename(columns={'season_end_year':'target_season_end_year',**{c:'lag_'+c for c in cols}})
    for task,d in dfs.items():
        if task=='A':d=d.merge(annual,on=['target_season_end_year','team_id'],how='left',validate='one_to_one')
        else:
            for side in ['home','away']:
                z=annual.rename(columns={'team_id':side+'_team_id',**{'lag_'+c:side+'_lag_'+c for c in cols}})
                d=d.merge(z,on=['target_season_end_year',side+'_team_id'],how='left',validate='many_to_one')
            for c in cols:d['lag_'+c+'_difference']=d['home_lag_'+c]-d['away_lag_'+c]
        dfs[task]=d

def safe_external(manifest):
    paths={r.file:ROOT/r.matching_local_paths.split(';')[0] for r in manifest.itertuples()}
    class Cache:
        def __truediv__(self,name):return paths[name]
    tree=ast.parse((EXT/'nba_feature_followup.py').read_text(encoding='utf8'))
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['playing_time','add_availability']]
    assert len(functions)==2
    env=dict(pd=pd,np=np,gzip=gzip,json=json,TEAM=TEAM,GROUPS=GROUPS)
    exec(compile(ast.Module(body=functions,type_ignores=[]),'reviewed_external_pure_functions','exec'),env)
    md('logs/EXTERNAL_CODE_REVIEW.md', '# Restricted External Code Execution\n\nOnly reviewed AST functions `playing_time` and `add_availability` are evaluated. They read verified local files, validate joins, aggregate data and return DataFrames. No imports, network downloader, CLI, writer, dynamic module import or file mutation is executed. Cache resolution maps exact manifest names to SHA-verified local paths.\n')
    return env,Cache(),paths

def fit(task,tr,te,cols):
    assert len(te)>0 and not tr[cols].isna().all().any()
    est=LinearRegression() if task=='A' else LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est)
    pipe.fit(tr[cols],tr.target)
    p=pipe.predict(te[cols]) if task=='A' else pipe.predict_proba(te[cols])[:,1]
    m=dict(rmse=float(np.sqrt(mean_squared_error(te.target,p))),mae=mean_absolute_error(te.target,p)) if task=='A' else cmetrics(te.target,p)
    return m,p

def reproduce(dfs,sets,shares,history,inj):
    merge_annual(dfs,shares,['guard_minute_share','forward_minute_share','unknown_position_minute_share'])
    merge_annual(dfs,history,['historical_retention'])
    dfs['B']=dfs['B'].merge(inj[['game_id','both_teams_listed','report_out_or_doubtful_difference','report_questionable_difference']],on='game_id',how='left',validate='one_to_one')
    external=read(EXT/'nba_followup_metrics.csv');new=[];pred=[]
    for task,d in dfs.items():
        suffix='' if task=='A' else '_difference';f0=sets[task]['F0']
        specs={'F0_plus_minutes':(f0+['lag_guard_minute_share'+suffix,'lag_forward_minute_share'+suffix],2022),
          'F0_retention_matched':(f0,2023),
          'F0_plus_historical_retention':(f0+['lag_historical_retention'+suffix],2023)}
        if task=='B':specs.update({'F0_availability_matched':(f0,2022),'F0_plus_pregame_availability':(f0+['report_out_or_doubtful_difference','report_questionable_difference'],2022)})
        for year in [2024,2025]:
            for name,(cols,start) in specs.items():
                mask=d.target_season_end_year.ge(start)
                if 'availability' in name:mask &= d.both_teams_listed.eq(True)
                tr=d[mask & d.target_season_end_year.lt(year)];te=d[mask & d.target_season_end_year.eq(year)]
                begin=time.perf_counter();m,p=fit(task,tr,te,cols)
                o=external[(external.task==task)&(external.model==name)&(external.evaluation_season_end==year)].iloc[0]
                keys=['rmse'] if task=='A' else ['log_loss','auc','accuracy']
                ok=len(tr)==o.n_training and len(te)==o.n_evaluation and all(abs(m[k]-o[k])<=5.1e-10 for k in keys)
                new.append(dict(task=task,model=name,evaluation_season_end=year,n_training=len(tr),n_evaluation=len(te),reproduced_9dp=ok,execution_seconds=time.perf_counter()-begin,features=json.dumps(cols),**m,**{'supplied_'+k:o[k] for k in keys}))
                pred.extend(dict(task=task,model=name,evaluation_season_end=year,row_id=r,actual=y,prediction=z) for r,y,z in zip(te.row_id,te.target,p))
    save('remaining16_reproduction.csv',pd.DataFrame(new));save('remaining16_predictions.csv',pd.DataFrame(pred))
    old=read(PRIOR/'external_financial_metrics_reproduction.csv')
    allrows=pd.concat([old,pd.DataFrame(new)],ignore_index=True)
    assert len(allrows)==40 and not allrows.duplicated(['task','model','evaluation_season_end']).any()
    save('external40_reproduction.csv',allrows)
    return pd.DataFrame(new),allrows

def t60_metrics():
    p=read(PRIOR/'exploratory_model_predictions.csv');p=p[(p.task=='B') & p.model.str.startswith('T60_')]
    rows=[];bins=[]
    for (year,name),g in p.groupby(['evaluation_season_end','model']):
        m=cmetrics(g.actual,g.prediction);q=g.copy();q['bin']=np.minimum((q.prediction*10).astype(int),9)
        ece=0
        for k,h in q.groupby('bin'):
            confidence=h.prediction.mean();observed=h.actual.mean();ece+=len(h)/len(q)*abs(confidence-observed)
            bins.append(dict(evaluation_season_end=year,model=name,bin=int(k),n=len(h),mean_prediction=confidence,observed_win_fraction=observed))
        rows.append(dict(evaluation_season_end=year,model=name,n_evaluation=len(g),ece_10_equal_width=ece,**m))
    save('T60_full_metrics.csv',pd.DataFrame(rows));save('T60_calibration_bins.csv',pd.DataFrame(bins))
    b=pd.DataFrame(bins);fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,year in zip(axs,[2024,2025]):
        for name in ['T60_F0_matched','T60_F0_plus_separate_status_counts']:
            z=b[(b.evaluation_season_end==year)&(b.model==name)]
            ax.plot(z.mean_prediction,z.observed_win_fraction,'o-',label='F0' if name.endswith('matched') else 'F0 + Injury')
        ax.plot([0,1],[0,1],'k--',alpha=.4);ax.set(title=f'{year-1}-{str(year)[-2:]} (Exploratory)',xlabel='Mean predicted home win probability',ylabel='Observed home win fraction');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'figures/T60_calibration.png',dpi=240);plt.close(fig)
    return pd.DataFrame(rows)

def minutes_cases(annual,players,paths):
    m=pd.concat([pd.read_parquet(paths[f'{y}_player_game_logs.parquet'],columns=['game_id','team_id','player_id','min']).assign(season_end_year=y) for y in range(2021,2025)])
    for c in ['game_id','team_id','player_id']:m[c]=m[c].astype(str)
    m=m[m.game_id.str.startswith('002')]
    by=m.groupby(TEAM+['player_id'],as_index=False)['min'].sum()
    den=by.groupby(TEAM)['min'].sum().rename('team_total_minutes').reset_index()
    q=players.merge(by,on=TEAM+['player_id'],how='left',validate='one_to_one').merge(den,on=TEAM,how='left',validate='many_to_one')
    q['minutes_share']=q['min']/q.team_total_minutes
    q=q.merge(annual[TEAM+['payroll_reference_subtotal','top3_salary_share','hhi','normalized_hhi','gini','winning_percentage']],on=TEAM,validate='many_to_one')
    q['player_team_salary_share']=q.player_salary/q.payroll_reference_subtotal
    for pos in GROUPS[:3]:
        z=players.assign(position_salary=players.player_salary*players[pos+'_weight']).groupby(TEAM).position_salary.sum(min_count=1)
        q=q.merge(z.rename(pos+'_total_salary').reset_index(),on=TEAM,validate='many_to_one')
        q['player_'+pos+'_salary_share']=(q.player_salary*q[pos+'_weight'])/q[pos+'_total_salary'].replace(0,np.nan)
    save('player_salary_exact_minutes.csv',q)
    names=['Stephen Curry','Devin Booker','Kevin Durant','Shai Gilgeous-Alexander','Jayson Tatum','LeBron James']
    save('nba_player_case_studies.csv',q[q.player_name.isin(names)].copy())
    # Same current-year reference membership; traded stints missing are not zero.
    corr=[]
    for year,g in q.groupby('season_end_year'):
        h=g[['player_salary','minutes_share','player_team_salary_share']].dropna()
        corr.append(dict(season_end_year=year,n=len(h),salary_vs_minutes_spearman=h.player_salary.corr(h.minutes_share,method='spearman'),salary_share_vs_minutes_share_spearman=h.player_team_salary_share.corr(h.minutes_share,method='spearman'),note='Final-roster reference joined to actual same-team regular-season minutes; missing stints not zero; 2025 unavailable'))
    save('salary_minutes_exact_correlations.csv',pd.DataFrame(corr))
    paired=[]
    for year,g in annual.groupby('season_end_year'):
        for i,a in g.iterrows():
            for j,b in g.loc[g.index>i].iterrows():
                rel=abs(a.payroll_reference_subtotal-b.payroll_reference_subtotal)/((a.payroll_reference_subtotal+b.payroll_reference_subtotal)/2)
                if rel<=.05:
                    paired.append(dict(season_end_year=year,team_a=a.team_name,team_b=b.team_name,payroll_a=a.payroll_reference_subtotal,payroll_b=b.payroll_reference_subtotal,payroll_relative_difference=rel,top3_a=a.top3_salary_share,top3_b=b.top3_salary_share,hhi_a=a.hhi,hhi_b=b.hhi,hhi_difference=abs(a.hhi-b.hhi),winning_percentage_a=a.winning_percentage,winning_percentage_b=b.winning_percentage,coverage_a=a.salary_player_coverage,coverage_b=b.salary_player_coverage))
    save('similar_payroll_different_concentration.csv',pd.DataFrame(paired).sort_values('hhi_difference',ascending=False))
    save('nba_team_case_studies.csv',annual[annual.team_name.isin(['Golden State Warriors','Phoenix Suns','Oklahoma City Thunder','Boston Celtics','Los Angeles Lakers'])])
    h=q[q.season_end_year.eq(2024)&q.player_salary.notna()&q.minutes_share.notna()]
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(h.player_team_salary_share,h.minutes_share,alpha=.4,s=15)
    for r in h[h.player_name.isin(names)].itertuples():ax.annotate(r.player_name,(r.player_team_salary_share,r.minutes_share),fontsize=7)
    ax.set(title='Salary Share vs. Exact Minutes Share (2023-24, Descriptive)',xlabel='Known final-roster salary share',ylabel='Actual same-team regular-season minutes / team minutes')
    fig.tight_layout();fig.savefig(OUT/'figures/salary_vs_minutes_share.png',dpi=240);plt.close(fig)
    return q

def blocks(dfs,sets,annual):
    cols=['top1_salary_share','top3_salary_share','top5_salary_share','hhi','normalized_hhi','gini','guard_salary_hhi','forward_salary_hhi','center_salary_hhi']
    merge_annual(dfs,annual,cols);metrics=[];pred=[]
    for task,d in dfs.items():
        suffix='' if task=='A' else '_difference'
        blocks={c:['lag_'+c+suffix] for c in cols[:6]}
        blocks['position_salary_concentration']=['lag_'+p+'_salary_hhi'+suffix for p in GROUPS[:3]]
        for year in [2024,2025]:
            tr=d[d.target_season_end_year.lt(year)];te=d[d.target_season_end_year.eq(year)]
            for name,extra in blocks.items():
                features=sets[task]['F0']+extra;t0=time.perf_counter();m,p=fit(task,tr,te,features)
                metrics.append(dict(task=task,evaluation_season_end=year,model='F0_plus_'+name,n_training=len(tr),n_evaluation=len(te),features=json.dumps(features),execution_seconds=time.perf_counter()-t0,seed=42,cpu_threads=1,analysis='Post-test Exploratory Extension',**m))
                pred.extend(dict(task=task,evaluation_season_end=year,model='F0_plus_'+name,row_id=r,actual=y,prediction=z) for r,y,z in zip(te.row_id,te.target,p))
    save('feature_block_metrics.csv',pd.DataFrame(metrics));save('feature_block_predictions.csv',pd.DataFrame(pred))
    return pd.DataFrame(metrics)

def main():
    if (OUT/'experiment_manifest.json').exists():raise FileExistsError('Completed output immutable; use a new version')
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    (OUT/'figures').mkdir(exist_ok=True);pa.set_cpu_count(1);pa.set_io_thread_count(1);np.random.seed(42)
    protected={str(p.relative_to(ROOT)):sha(p) for folder in [PRIOR,OLD,EXT] for p in folder.rglob('*') if p.is_file()}
    for f in ['prediction_stage1_20261206_v2','prediction_phase2_20261206_v3','prediction_phase3_20261207_v2']:
        for p in (ROOT/'results'/f).rglob('*'):
            if p.is_file():protected[str(p.relative_to(ROOT))]=sha(p)
    dump('logs/protected_inputs_before.json',protected)
    manifest=read(PRIOR/'input_manifest_verification.csv');env,cache,paths=safe_external(manifest)
    for r in manifest.itertuples():assert sha(paths[r.file])==r.expected_sha256
    parquet=[]
    for name,path in paths.items():
        if path.suffix=='.parquet':
            t=pq.read_table(path,use_threads=False);parquet.append(dict(file=name,rows=t.num_rows,columns=t.num_columns,sha256=sha(path),read_success=True))
    save('parquet_read_tests.csv',pd.DataFrame(parquet))
    players=read(DATA/'player_salary_position.csv',dtype={'player_id':str,'team_id':str})
    roster=players[TEAM+['player_id']+[p+'_weight' for p in GROUPS]].rename(columns={p+'_weight':p for p in GROUPS})
    games=read(PRIOR/'regular_games_and_tipoffs.csv',dtype={'game_id':str,'home_team_id':str,'away_team_id':str})
    shares,history=env['playing_time'](cache,roster,games)
    save('exact_position_minute_shares.csv',shares);save('historical_retention.csv',history)
    inj=env['add_availability'](cache,games[games.season_end_year.ge(2022)])
    save('original_T0_injury_features.csv',inj)
    coverage=inj.groupby('season_end_year').both_teams_listed.agg(games='size',games_both_teams_listed='sum').reset_index()
    save('original_T0_coverage_recomputed.csv',coverage)
    expected=read(EXT/'nba_availability_coverage.csv');assert coverage.equals(expected)
    diagnostic=shares.assign(known_minutes=shares['min']*(1-shares.unknown_position_minute_share)).groupby('season_end_year').agg(total_minutes=('min','sum'),known_minutes=('known_minutes','sum'),worst_team_unknown_share=('unknown_position_minute_share','max')).reset_index()
    diagnostic['known_minute_share']=diagnostic.known_minutes/diagnostic.total_minutes
    supplied=read(EXT/'nba_followup_coverage.csv');cov=diagnostic.merge(supplied,on='season_end_year',suffixes=('_actual','_supplied'))
    for c in ['total_minutes','known_minutes','worst_team_unknown_share','known_minute_share']:assert np.allclose(cov[c+'_actual'],cov[c+'_supplied'],atol=5.1e-10,rtol=0)
    save('minute_coverage_reconciliation.csv',cov)
    dfs,sets=frames();remaining,all40=reproduce(dfs,sets,shares,history,inj)
    full=t60_metrics()
    annual=read(PRIOR/'salary_concentration_team_season.csv',dtype={'team_id':str})
    annual['normalized_hhi']=(annual.hhi-1/annual.known_salary_players)/(1-1/annual.known_salary_players)
    save('salary_concentration_enriched.csv',annual)
    features=['top1_salary_share','top3_salary_share','top5_salary_share','hhi','normalized_hhi','gini','guard_salary_hhi','forward_salary_hhi','center_salary_hhi']
    stats=[];cor=[]
    for year,g in annual.groupby('season_end_year'):
        for c in features:
            s=g[c];stats.append(dict(season_end_year=year,feature=c,n=s.count(),mean=s.mean(),std=s.std(),minimum=s.min(),median=s.median(),maximum=s.max()))
            cor.append(dict(season_end_year=year,feature=c,n=len(g),pearson=s.corr(g.winning_percentage),spearman=s.corr(g.winning_percentage,method='spearman')))
    save('concentration_descriptive_statistics.csv',pd.DataFrame(stats));save('concentration_win_correlations.csv',pd.DataFrame(cor))
    minutes_cases(annual,players,paths);block=blocks(dfs,sets,annual)
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    packages={p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','pyarrow','matplotlib','xgboost']}
    dump('experiment_manifest.json',dict(version=OUT.name,analysis='Post-test Exploratory Extension',seed=42,cpu_threads=1,packages=packages,python=sys.version,external_rows_reproduced=int(all40.reproduced_9dp.sum()),external_total=40,new_fits=len(remaining)+len(block),t60_refits=0,hyperparameter_search=False,original_frozen_models_changed=False,protected_files_verified=len(protected),script_sha256=sha(Path(__file__)),outputs_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}))
    print('Reproduced',all40.reproduced_9dp.sum(),'/40; new fits',len(remaining)+len(block),'protected',len(protected))

if __name__=='__main__':
    with threadpool_limits(1):main()
