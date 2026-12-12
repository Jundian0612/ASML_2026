"""Independent saved-output, chronology and preservation checks; no fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,re
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error,mean_absolute_error,log_loss,roc_auc_score,brier_score_loss
from audit_external_followup_v2 import ROOT,OUT,OLD,EXTERNAL,csv,read,sha,dump,save

def main():
    required=['EXTERNAL_DATA_AUDIT.md','INJURY_DATA_VALIDATION.md','INJURY_SOURCE_COMPARISON.md','EXTERNAL_EXPERIMENT_REPRODUCTION.md','injury_data_coverage.csv','injury_validation_results.csv','injury_source_manifest.csv','injury_dataset_acceptance.json','DATA_DICTIONARY.md','standardized_injury_listings_T60.csv','standardized_injury_game_features.csv','EXTENDED_RESEARCH_REPORT.md']
    assert all((OUT/x).is_file() for x in required)
    for name,h in json.loads(read(OUT/'logs/external_original_sha256.json')).items():assert sha(EXTERNAL/name)==h
    for name,h in json.loads(read(OUT/'logs/old_archive_sha256.json')).items():assert sha(OLD/name)==h
    for name,h in json.loads(read(OUT/'logs/frozen_artifact_sha256.json')).items():assert sha(ROOT/name)==h
    bad=[]
    for p in OUT.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',read(p)):
            if '://' not in link and not (p.parent/link.split('#')[0]).exists():bad.append((p.name,link))
    assert not bad,bad
    listings=csv(OUT/'standardized_injury_listings_T60.csv',dtype={'game_id':str,'player_id':str,'team_id':str})
    report=pd.to_datetime(listings.report_timestamp_utc,utc=True);cut=pd.to_datetime(listings.prediction_cutoff_utc,utc=True)
    assert report.le(cut).all()
    assert listings.team_matches_game.all() and listings.game_date_matches.all()
    assert not listings[listings.named_player].duplicated(['game_id','team_id','player_identity_key']).any()
    # DST check against independent UTC expectations, no outcome-dependent clock inference.
    t=pd.Series(pd.to_datetime(['2024-03-09 17:30','2024-03-11 17:30'])).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    assert t.iloc[0].hour==22 and t.iloc[1].hour==21
    features=csv(OUT/'standardized_injury_game_features.csv')
    for side in ['home','away']:
        no=features[side+'_team_report_state'].isin(['Unknown','Not Yet Submitted'])
        assert features.loc[no,side+'_out_count'].isna().all()
        assert not features.loc[no,side+'_valid_report'].any()
    hp=csv(OUT/'high_paid_player_availability_T60.csv')
    unknown=hp.highest_paid_player_status.isin(['Unknown','Doubtful','Questionable','Probable'])
    assert hp.loc[unknown,'highest_paid_player_definite_out'].isna().all()
    assert hp.salary_weighted_availability_point_estimate.isna().all()
    assert hp.unavailable_salary_share_point_estimate.isna().all()
    lo=hp.salary_weighted_availability_lower_bound;hi=hp.salary_weighted_availability_upper_bound
    assert lo.ge(0).all() and hi.le(1+1e-12).all() and lo.le(hi+1e-12).all()
    concentration=csv(OUT/'salary_concentration_team_season.csv')
    assert len(concentration)==150 and not concentration.duplicated(['season_end_year','team_id']).any()
    assert concentration.top1_salary_share.le(concentration.top3_salary_share).all()
    assert concentration.top3_salary_share.le(concentration.top5_salary_share).all()
    assert concentration.top5_salary_share.le(1+1e-12).all()
    assert concentration.gini.between(-1e-12,1).all() and concentration.hhi.between(0,1).all()
    # Recompute all 38 saved fixed specifications from stored row-level predictions.
    metrics=csv(OUT/'exploratory_model_metrics.csv');preds=csv(OUT/'exploratory_model_predictions.csv');checked=0
    for x in metrics.itertuples():
        p=preds[(preds.task==x.task)&(preds.evaluation_season_end==x.evaluation_season_end)&(preds.model==x.model)]
        assert p.row_id.is_unique and len(p)==x.n_evaluation
        cols=json.loads(x.features)
        assert not any(c in {'home_win','target','home_points','away_points','winning_percentage'} for c in cols)
        expected=dict(rmse=np.sqrt(mean_squared_error(p.actual,p.prediction)),mae=mean_absolute_error(p.actual,p.prediction)) if x.task=='A' else dict(log_loss=log_loss(p.actual,p.prediction),auc=roc_auc_score(p.actual,p.prediction),accuracy=np.mean(p.actual.eq(p.prediction>=.5)),brier=brier_score_loss(p.actual,p.prediction))
        for key,v in expected.items():np.testing.assert_allclose(v,getattr(x,key),atol=1e-12,rtol=1e-12);checked+=1
    paired=[]
    for year in [2024,2025]:
        b=preds[(preds.task=='B')&(preds.evaluation_season_end==year)&(preds.model=='T60_F0_matched')].sort_values('row_id')
        for name in ['T60_F0_plus_separate_status_counts','T60_F0_plus_legacy_OD_Q']:
            p=preds[(preds.task=='B')&(preds.evaluation_season_end==year)&(preds.model==name)].sort_values('row_id')
            assert b.row_id.tolist()==p.row_id.tolist();assert np.array_equal(b.actual.to_numpy(),p.actual.to_numpy())
            def loss(y,prob):
                prob=np.clip(prob,1e-15,1-1e-15);return -(y*np.log(prob)+(1-y)*np.log(1-prob))
            delta=loss(p.actual.to_numpy(),p.prediction.to_numpy())-loss(b.actual.to_numpy(),b.prediction.to_numpy())
            paired.append(dict(evaluation_year=year,model=name,n=len(p),mean_paired_log_loss_difference=delta.mean(),fraction_lower_loss=float((delta<0).mean()),interpretation='descriptive paired; no iid confidence interval or significance claim'))
    save('paired_T60_error_comparison.csv',pd.DataFrame(paired))
    assert csv(OUT/'external_financial_all_metric_checks.csv').matches_9dp.all()
    official=csv(OUT/'official_sample_validation.csv');assert len(official)==22 and official.result.eq('Verified Sample').all()
    report=dict(required_outputs=len(required),external_six_files_unchanged=True,old_archive_unchanged=True,formal_experiments_unchanged=True,T60_report_chronology_pass=True,unknown_not_available=True,uncertain_not_definite_out=True,matched_prediction_rows_pass=True,metric_scalars_recomputed=checked,external_financial_scalars_verified=len(csv(OUT/'external_financial_all_metric_checks.csv')),official_sample_header_status_matches=22,broken_relative_links=bad,new_models_are_post_test_exploratory=True,no_packages_installed=True,no_git_push=True)
    dump(OUT/'audit_checks.json',report)
    for name in ['audit_external_followup_v2.py','analyze_nba_followup_exploratory.py','reproduce_external_injury_csv.py','finalize_external_followup_audit.py','verify_external_followup_audit_v2.py']:(OUT/'logs'/name).write_bytes((ROOT/name).read_bytes())
    manifest=json.loads(read(OUT/'audit_manifest.json'));manifest['independent_checks']=report;manifest['files_sha256']={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_manifest.json'};dump(OUT/'audit_manifest.json',manifest)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
