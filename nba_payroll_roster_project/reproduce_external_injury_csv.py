"""Check whether a cached alternate CSV reproduces the external T-0 rule.

This is not an exact Parquet replay and never asserts source equivalence.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import log_loss,roc_auc_score
from audit_external_followup_v2 import ROOT,OUT,OLD,S1,EXTERNAL,csv,save,dump
import json

def main():
    if (OUT/'audit_manifest.json').exists():raise FileExistsError('Completed run is immutable; choose a new NBA_FOLLOWUP_RUN_ID')
    games=csv(OUT/'regular_games_and_tipoffs.csv',dtype={'game_id':str,'home_team_id':str,'away_team_id':str})
    games.scheduled_tipoff_utc=pd.to_datetime(games.scheduled_tipoff_utc,utc=True)
    frames=[];counts=[]
    for year in range(2022,2026):
        d=csv(OLD/'sources'/f'hoopr_injury_report_{year}.csv',dtype={'game_id':str,'team_id':str,'person_id':str}).drop_duplicates()
        d=d[d.game_id.isin(games.loc[games.season_end_year.eq(year),'game_id']) & d.report_player_name.notna()].copy()
        d=d[~d.report_player_name.str.contains('NOT YET SUBMITTED',case=False,na=False)]
        d['report_timestamp_utc']=pd.to_datetime(d.report_datetime).dt.tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
        d=d.merge(games[['game_id','scheduled_tipoff_utc']],on='game_id',validate='many_to_one')
        d=d[d.report_timestamp_utc.lt(d.scheduled_tipoff_utc)]
        d=d[d.report_timestamp_utc.eq(d.groupby('game_id').report_timestamp_utc.transform('max'))]
        d['out_or_doubtful']=d.current_status.isin(['Out','Doubtful']).astype(int);d['questionable']=d.current_status.eq('Questionable').astype(int)
        c=d.groupby(['game_id','team_id'])[['out_or_doubtful','questionable']].sum().reset_index()
        g=games[games.season_end_year.eq(year)].copy()
        for side in ['home','away']:
            g=g.merge(c.rename(columns={'team_id':side+'_team_id','out_or_doubtful':side+'_od','questionable':side+'_q'}),on=['game_id',side+'_team_id'],how='left',validate='one_to_one')
        g['od_difference']=g.home_od-g.away_od;g['q_difference']=g.home_q-g.away_q;g['both_listed']=g.od_difference.notna()
        frames.append(g);counts.append(dict(season_end_year=year,csv_global_T0_both_listed=int(g.both_listed.sum())))
    c=pd.DataFrame(counts).merge(csv(EXTERNAL/'nba_availability_coverage.csv'),on='season_end_year',validate='one_to_one')
    c['difference']=c.csv_global_T0_both_listed-c.games_both_teams_listed;save('external_injury_alternate_csv_coverage_check.csv',c)
    features=[]
    for sp in ['train','validation','test']:
        x=csv(S1/f'splits/B/{sp}_features.csv',dtype={'game_id':str});y=csv(S1/(f'sealed_test_labels/B/test_labels.csv' if sp=='test' else f'splits/B/{sp}_labels.csv'));assert x.row_id.tolist()==y.row_id.tolist()
        x['actual']=y['target'].to_numpy() if 'target' in y else y.iloc[:,-1].to_numpy();features.append(x)
    x=pd.concat(features).merge(pd.concat(frames)[['game_id','both_listed','od_difference','q_difference']],on='game_id',validate='one_to_one')
    f0=json.loads((S1/'feature_sets.json').read_text())['B']['F0'];external=csv(EXTERNAL/'nba_followup_metrics.csv');rows=[]
    for year in [2024,2025]:
        for name,cols in [('F0_availability_matched',f0),('F0_plus_pregame_availability',f0+['od_difference','q_difference'])]:
            tr=x[x.target_season_end_year.lt(year)&x.both_listed];te=x[x.target_season_end_year.eq(year)&x.both_listed]
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
            model.fit(tr[cols],tr.actual);p=model.predict_proba(te[cols])[:,1]
            old=external[(external.evaluation_season_end==year)&(external.model==name)].iloc[0]
            score=log_loss(te.actual,p)
            rows.append(dict(evaluation_season_end=year,model=name,n_training=len(tr),n_evaluation=len(te),external_n_training=int(old.n_training),external_n_evaluation=int(old.n_evaluation),log_loss=score,supplied_log_loss=old.log_loss,difference=score-old.log_loss,auc=roc_auc_score(te.actual,p),score_matches_9dp=abs(score-old.log_loss)<=5.1e-10,source='hoopR CSV alternate source; same high-level rule but not exact Parquet byte replay',analysis='Post-test Exploratory Reproduction Attempt'))
    save('external_injury_alternate_csv_reproduction.csv',pd.DataFrame(rows))
    print(c.to_string(index=False));print(pd.DataFrame(rows)[['evaluation_season_end','model','n_training','n_evaluation','log_loss','difference','score_matches_9dp']].to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):main()
