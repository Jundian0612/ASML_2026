"""Fixed-specification post-test exploration and partial independent reproduction.

No original external code is imported or executed. No tuning, GPU or network.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,time
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import log_loss,roc_auc_score,mean_squared_error,mean_absolute_error,brier_score_loss
from threadpoolctl import threadpool_limits
from audit_external_followup_v2 import ROOT,OUT,DATA,S1,EXTERNAL,csv,save,dump,norm,table

def annual_features():
    players=csv(DATA/'player_salary_position.csv',dtype={'player_id':str,'team_id':str})
    teams=csv(DATA/'team_season_dataset.csv',dtype={'team_id':str});rows=[]
    for (year,tid),g in players.groupby(['season_end_year','team_id']):
        known=g[g.player_salary.notna()].copy();s=np.sort(known.player_salary.to_numpy());n=len(s);total=s.sum()
        assert n>0 and total>0
        row=dict(season_end_year=year,team_id=tid,known_salary_players=n,unknown_salary_players=int(g.player_salary.isna().sum()),payroll_reference_subtotal=total,
          top1_salary_share=s[-1]/total,top3_salary_share=s[-3:].sum()/total,top5_salary_share=s[-5:].sum()/total,hhi=float(np.sum((s/total)**2)),gini=float(2*np.dot(np.arange(1,n+1),s)/(n*total)-(n+1)/n))
        for pos in ['guard','forward','center']:
            allocated=known.player_salary*known[pos+'_weight'];allocated=allocated[allocated>0].sort_values().to_numpy();nn=len(allocated);ss=allocated.sum()
            row[pos+'_salary_hhi']=float(np.sum((allocated/ss)**2)) if ss else np.nan
            row[pos+'_top1_share']=allocated[-1]/ss if nn else np.nan
            row[pos+'_top3_share']=allocated[-3:].sum()/ss if nn else np.nan
        rows.append(row)
    annual=pd.DataFrame(rows).merge(teams[['season_end_year','team_id','season','team_name','winning_percentage','payroll_ratio','salary_player_coverage']],on=['season_end_year','team_id'],validate='one_to_one')
    save('salary_concentration_team_season.csv',annual)
    ranking=players[players.player_salary.notna()].sort_values(['season_end_year','team_id','player_salary','player_id'],ascending=[True,True,False,True])
    ranking['salary_rank_within_team']=ranking.groupby(['season_end_year','team_id']).cumcount()+1
    save('high_paid_player_reference_ranking.csv',ranking)
    cor=[]
    for year,g in annual.groupby('season_end_year'):
        for feature in ['payroll_ratio','top1_salary_share','top3_salary_share','hhi','gini','guard_salary_hhi','forward_salary_hhi','center_salary_hhi']:
            cor.append(dict(season_end_year=year,feature=feature,n=int(g[[feature,'winning_percentage']].dropna().shape[0]),spearman=g[feature].corr(g.winning_percentage,method='spearman'),analysis='same-season descriptive; no causal or independent confirmatory interpretation'))
    save('salary_concentration_descriptive_correlations.csv',pd.DataFrame(cor))
    # Salary/minutes uses an existing merged season table, never game-time predictors.
    stats_path=ROOT/'data/datasets/public_dataset_20261206_v1/sources/edwinjeon_NBA-Salary-Prediction/data/NBA Player Stats and Salaries_2000-2025.csv'
    stats=csv(stats_path);stats=stats[stats.Year.between(2021,2025)].copy();stats['name_key']=stats.Player.map(norm)
    stats=stats[~stats.duplicated(['Year','Team','name_key'],keep=False)]
    pair=players.assign(name_key=players.player_name.map(norm)).merge(stats[['Year','Team','name_key','G','MP']],left_on=['season_end_year','team_abbreviation','name_key'],right_on=['Year','Team','name_key'],how='left',validate='many_to_one')
    pair['approximate_season_minutes']=pair.G*pair.MP
    pair['salary_to_approximate_minute']=pair.player_salary.div(pair.approximate_season_minutes.where(pair.approximate_season_minutes.gt(0)))
    save('salary_minutes_descriptive.csv',pair)
    mc=[]
    for year,g in pair.groupby('season_end_year'):
        h=g[['player_salary','MP','approximate_season_minutes']].dropna()
        mc.append(dict(season_end_year=year,roster_records=len(g),salary_and_minutes_matched=len(h),salary_vs_mp_spearman=h.player_salary.corr(h.MP,method='spearman'),salary_vs_approx_total_minutes_spearman=h.player_salary.corr(h.approximate_season_minutes,method='spearman'),note='Contemporaneous descriptive only; MP is rounded season per-game statistic; excludes nonunique/TOT/other-team joins; not exact traded-player stint minutes'))
    save('salary_minutes_coverage.csv',pd.DataFrame(mc))
    return annual,players,ranking

def high_paid(players,ranking):
    listings=csv(OUT/'standardized_injury_listings_T60.csv',dtype={'game_id':str,'player_id':str,'team_id':str})
    games=csv(OUT/'regular_games_and_tipoffs.csv',dtype={'game_id':str,'home_team_id':str,'away_team_id':str})
    valid_names=listings.player_name_identity_agrees.eq(True)
    status=listings[listings.named_player & listings.player_id.notna() & valid_names][['game_id','team_id','player_id','injury_status']]
    assert not status.duplicated(['game_id','team_id','player_id']).any()
    status_groups={k:g.set_index('player_id').injury_status.to_dict() for k,g in status.groupby(['game_id','team_id'])}
    listing_groups=dict(tuple(listings[listings.named_player].groupby(['game_id','team_id'])))
    reference_groups=dict(tuple(players.groupby(['season_end_year','team_id'])))
    result=[]
    for g in games.itertuples():
        for side in ['home','away']:
            tid=getattr(g,side+'_team_id')
            ref=reference_groups[g.season_end_year,tid]
            known=ref[ref.player_salary.notna()].sort_values(['player_salary','player_id'],ascending=[False,True])
            observed=status_groups.get((g.game_id,tid),{})
            st=known.player_id.map(observed).fillna('Unknown');den=known.player_salary.sum()
            top=st.iloc[:3];highest=st.iloc[0];outmask=st.eq('Out');available=st.eq('Available')
            all_listed=listing_groups.get((g.game_id,tid),listings.iloc[:0])
            unresolved_out=all_listed[all_listed.injury_status.eq('Out') & (~all_listed.player_id.isin(known.player_id)|~all_listed.player_name_identity_agrees.eq(True))]
            outsubtotal=known.player_salary[outmask].sum()
            row=dict(game_id=g.game_id,season_end_year=g.season_end_year,team_id=tid,team_name=getattr(g,side+'_team'),side=side,team_win=int(g.home_win if side=='home' else 1-g.home_win),
              reference_cohort='same-season final-roster known annual salary; post-test descriptive ONLY, not pregame membership/payroll',reference_known_players=len(known),reference_unknown_salary_players=int(ref.player_salary.isna().sum()),highest_paid_player_id=known.player_id.iloc[0],highest_paid_player_status=highest,
              highest_paid_player_definite_out=True if highest=='Out' else False if highest=='Available' else None,
              top3_explicit_out_count_lower_bound=int(top.eq('Out').sum()),top3_uncertain_count=int(top.isin(['Doubtful','Questionable','Probable']).sum()),top3_unknown_status_count=int(top.eq('Unknown').sum()),
              top3_out_count_point_estimate=int(top.eq('Out').sum()) if top.isin(['Out','Available']).all() else None,
              known_reference_out_salary_share_lower_bound=outsubtotal/den,
              unavailable_salary_share_point_estimate=outsubtotal/den if len(unresolved_out)==0 and ref.player_salary.notna().all() and st.isin(['Out','Available']).all() else None,
              salary_weighted_availability_lower_bound=float(known.player_salary[available].sum()/den),salary_weighted_availability_upper_bound=1-outsubtotal/den,salary_weighted_availability_point_estimate=None,
              unmapped_reported_out_players=len(unresolved_out),unlisted_reference_player_count=int(st.eq('Unknown').sum()))
            for pos in ['guard','forward','center']:
                row[pos+'_unavailable_reference_salary_share_lower_bound']=float((known.player_salary[outmask]*known.loc[outmask,pos+'_weight']).sum()/den)
            result.append(row)
    df=pd.DataFrame(result);save('high_paid_player_availability_T60.csv',df)
    desc=df[df.season_end_year.isin([2024,2025])].groupby(['season_end_year','highest_paid_player_status'],dropna=False).agg(team_games=('team_win','size'),observed_team_win_rate=('team_win','mean')).reset_index()
    save('high_paid_status_win_descriptive.csv',desc)
    return df

def frames(annual):
    sets=json.loads((S1/'feature_sets.json').read_text())
    dfs={}
    for e in ['A','B']:
        parts=[]
        for sp in ['train','validation','test']:
            d=csv(S1/f'splits/{e}/{sp}_features.csv',dtype={'game_id':str,'team_id':str,'home_team_id':str,'away_team_id':str})
            path=S1/(f'sealed_test_labels/{e}/test_labels.csv' if sp=='test' else f'splits/{e}/{sp}_labels.csv')
            y=csv(path);assert d.row_id.tolist()==y.row_id.tolist()
            d['target']=y['target'].to_numpy() if 'target' in y else y.iloc[:,-1].to_numpy();parts.append(d)
        d=pd.concat(parts,ignore_index=True)
        extra=annual[['season_end_year','team_id','top1_salary_share','top3_salary_share','top5_salary_share','hhi','gini']].copy();extra.season_end_year+=1
        extra=extra.rename(columns={'season_end_year':'target_season_end_year',**{c:'lag_'+c for c in ['top1_salary_share','top3_salary_share','top5_salary_share','hhi','gini']}})
        if e=='A':d=d.merge(extra,on=['target_season_end_year','team_id'],how='left',validate='one_to_one')
        else:
            for side in ['home','away']:
                z=extra.rename(columns={'team_id':side+'_team_id',**{c:side+'_'+c for c in extra if c.startswith('lag_')}})
                d=d.merge(z,on=['target_season_end_year',side+'_team_id'],how='left',validate='many_to_one')
            for c in ['top1_salary_share','top3_salary_share','top5_salary_share','hhi','gini']:d['lag_'+c+'_difference']=d['home_lag_'+c]-d['away_lag_'+c]
            inj=csv(OUT/'standardized_injury_game_features.csv',dtype={'game_id':str});inj=inj[inj.prediction_mode.eq('T60')]
            cols=['game_id','both_valid_reports','out_count_difference','doubtful_count_difference','questionable_count_difference','out_or_doubtful_difference','home_report_age_minutes','away_report_age_minutes']
            d=d.merge(inj[cols],on='game_id',how='left',validate='one_to_one')
        dfs[e]=d
    return dfs,sets

def fit_models(dfs,sets):
    metrics=[];predictions=[];reproduction=[];external=csv(EXTERNAL/'nba_followup_metrics.csv');counter=0
    for e,d in dfs.items():
        suffix='' if e=='A' else '_difference'
        specs={
          'F0':(sets[e]['F0'],'all'),
          'F2_headcount':(sets[e]['F2'],'all'),
          'F1_payroll':(sets[e]['F1'],'all'),
          'F1_plus_top3_known_salary':(sets[e]['F1']+['lag_top3_salary_share'+suffix],'all'),
          'F1_complete_salary':(sets[e]['F1'],'complete'),
          'F1_plus_top3_complete_salary':(sets[e]['F1']+['lag_top3_salary_share'+suffix],'complete'),
          'F1_plus_HHI_Gini_exploratory':(sets[e]['F1']+['lag_hhi'+suffix,'lag_gini'+suffix],'all'),
        }
        if e=='B':
            specs.update({'T60_F0_matched':(sets[e]['F0'],'injury'),
              'T60_F0_plus_separate_status_counts':(sets[e]['F0']+['out_count_difference','doubtful_count_difference','questionable_count_difference'],'injury'),
              'T60_F0_plus_legacy_OD_Q':(sets[e]['F0']+['out_or_doubtful_difference','questionable_count_difference'],'injury'),
              'T60_F0_matched_report_age_180':(sets[e]['F0'],'fresh'),
              'T60_F0_plus_status_report_age_180':(sets[e]['F0']+['out_count_difference','doubtful_count_difference','questionable_count_difference'],'fresh')})
        for end in [2024,2025]:
            for name,(cols,scope) in specs.items():
                mask=pd.Series(True,index=d.index)
                if scope=='complete':mask=d.lag_complete_salary_sample
                if scope in ['injury','fresh']:mask=d.both_valid_reports.eq(True)
                if scope=='fresh':mask &= d.home_report_age_minutes.le(180)&d.away_report_age_minutes.le(180)
                tr=d[mask & d.target_season_end_year.between(2022,end-1)];te=d[mask & d.target_season_end_year.eq(end)]
                assert not te.empty and not tr[cols].isna().all().any()
                est=LinearRegression() if e=='A' else LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
                model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est)
                begin=time.perf_counter();model.fit(tr[cols],tr.target);p=model.predict(te[cols]) if e=='A' else model.predict_proba(te[cols])[:,1];counter+=1
                m=dict(task=e,evaluation_season_end=end,model=name,scope=scope,n_training=len(tr),n_evaluation=len(te),features=json.dumps(cols),hyperparameters='OLS default' if e=='A' else 'LDA lsqr/shrinkage auto',seed=42,cpu_threads=1,classification_threshold=.5,analysis='Post-test Exploratory Extension',execution_seconds=time.perf_counter()-begin)
                if e=='A':m.update(rmse=float(np.sqrt(mean_squared_error(te.target,p))),mae=mean_absolute_error(te.target,p))
                else:m.update(log_loss=log_loss(te.target,p),auc=roc_auc_score(te.target,p),accuracy=np.mean(te.target.eq(p>=.5)),brier=brier_score_loss(te.target,p))
                metrics.append(m)
                predictions.extend(dict(task=e,evaluation_season_end=end,model=name,row_id=rid,actual=y,prediction=phat) for rid,y,phat in zip(te.row_id,te.target,p))
                match=external[(external.task==e)&(external.evaluation_season_end==end)&(external.model==name)]
                if len(match)==1:
                    old=match.iloc[0];key='rmse' if e=='A' else 'log_loss'
                    reproduction.append(dict(task=e,evaluation_season_end=end,model=name,metric=key,supplied_value=old[key],recomputed_value=m[key],difference=m[key]-old[key],train_count_matches=len(tr)==old.n_training,evaluation_count_matches=len(te)==old.n_evaluation,reproduced_9dp=abs(m[key]-old[key])<=5.1e-10))
    save('exploratory_model_metrics.csv',pd.DataFrame(metrics));save('exploratory_model_predictions.csv',pd.DataFrame(predictions));save('external_financial_metrics_reproduction.csv',pd.DataFrame(reproduction))
    dump(OUT/'logs/model_execution.json',dict(fits=counter,hyperparameter_search=False,formal_models_modified=False,cpu_threads=1,seed=42,source_program='independent implementation; external CLI not executed',test_status='2024-25 already examined: post-test exploratory, not new confirmatory Test'))
    print('Completed',counter,'small fixed-specification fits; reproduced',sum(x['reproduced_9dp'] for x in reproduction),'of',len(reproduction),'eligible external score cells.')

def main():
    if (OUT/'audit_manifest.json').exists():raise FileExistsError('Completed run is immutable; choose a new NBA_FOLLOWUP_RUN_ID')
    np.random.seed(42)
    with threadpool_limits(1):
        annual,players,ranking=annual_features();high_paid(players,ranking);dfs,sets=frames(annual);fit_models(dfs,sets)

if __name__=='__main__':main()
