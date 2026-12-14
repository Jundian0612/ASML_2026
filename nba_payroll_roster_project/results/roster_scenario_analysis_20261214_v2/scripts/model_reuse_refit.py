import json,joblib,numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from common import *

def load_formal_models(dev):
    frozen=json.loads((S2/'selected_models.json').read_text(encoding='utf8'))
    manifest=json.loads((S3/'final_experiment_manifest.json').read_text(encoding='utf8'))
    hashes={k.replace('\\','/'):v for k,v in manifest['outputs_sha256'].items()}
    models={};audits=[]
    for task in ['A','B']:
        models[task]=[];expected=frozen['features'][task]['F7']
        for row in frozen['models'][task]:
            if row['feature_set']!='F7':continue
            path=S3/'models'/(row['candidate_id']+'.joblib');relative=path.relative_to(S3).as_posix()
            assert relative in hashes and sha(path)==hashes[relative],relative
            v=joblib.load(path);assert v['features']==expected
            conf=v['frozen_configuration'];assert conf['candidate_id']==row['candidate_id']
            assert json.loads(conf['hyperparameters'])==json.loads(row['hyperparameters'])
            assert conf['random_seed']==42
            est=v['estimator'];base=base_pipeline(est);params=base[-1].get_params()
            for key,value in json.loads(row['hyperparameters']).items():assert params[key]==value,(row['model'],key)
            if 'n_jobs' in params:assert params['n_jobs'] in [None,1]
            fit=dev[task]
            calibrated='SVM' in row['model']
            if calibrated:
                fit=fit[fit.target_season_end_year.isin([2022,2023])]
                assert len(est.calibrated_classifiers_)==1 and est.method=='sigmoid'
            median=np.nanmedian(fit[expected].to_numpy(float),axis=0)
            np.testing.assert_allclose(base[0].statistics_,median,rtol=1e-12,atol=1e-12)
            z=np.where(fit[expected].isna(),median,fit[expected].to_numpy(float))
            np.testing.assert_allclose(base[1].mean_,z.mean(axis=0),rtol=1e-12,atol=1e-12)
            assert int(base[1].n_samples_seen_)==len(fit)
            record=dict(task=task,name=row['model'],estimator=est,features=expected,candidate_id=row['candidate_id'],hyperparameters=json.loads(row['hyperparameters']),model_source=path.relative_to(ROOT).as_posix(),source_sha256=sha(path),reuse=True,calibrated=calibrated)
            models[task].append(record)
            audits.append(dict(task=task,model=row['model'],feature_set='F7',candidate_id=row['candidate_id'],status='Reused frozen Phase3 artifact',fit_n=len(fit),preprocessing_years='2021-22;2022-23' if calibrated else '2021-22;2022-23;2023-24',calibration_n=1230 if calibrated else 0,calibration_year='2023-24' if calibrated else '',features=json.dumps(expected),hyperparameters=row['hyperparameters'],source_file=record['model_source'],sha256=record['source_sha256'],hash_pass=True,imputer_scaler_check=True))
    assert len(models['A'])==7 and len(models['B'])==9
    save('model_reuse_audit.csv',pd.DataFrame(audits));return models,frozen

def add_minutes(dev,frozen):
    annual=read(E2/'exact_position_minute_shares.csv')
    expected=json.loads((E2/'experiment_manifest.json').read_text(encoding='utf8'))['outputs_sha256']
    h={k.replace('\\','/'):v for k,v in expected.items()}
    assert sha(E2/'exact_position_minute_shares.csv')==h['exact_position_minute_shares.csv']
    assert not annual.duplicated(['season_end_year','team_id']).any()
    np.testing.assert_allclose(annual[['guard_minute_share','forward_minute_share','center_minute_share','unknown_position_minute_share']].sum(axis=1),1,atol=1e-12)
    a=annual.copy();a['feature_season_end_year']=a.season_end_year
    a=a.rename(columns={c:'lag_'+c for c in ['guard_minute_share','forward_minute_share','center_minute_share','unknown_position_minute_share']})
    cols=['lag_'+c+'_minute_share' for c in ['guard','forward','center','unknown_position']]
    a=a[['feature_season_end_year','team_id']+cols]
    enriched={};models={};audits=[]
    for task,d0 in dev.items():
        d=d0.copy()
        if task=='A':d=d.merge(a,on=['feature_season_end_year','team_id'],how='left',validate='one_to_one')
        else:
            for side in ['home','away']:
                aa=a.rename(columns={'team_id':side+'_team_id',**{c:side+'_'+c for c in cols}})
                d=d.merge(aa,on=['feature_season_end_year',side+'_team_id'],how='left',validate='many_to_one')
            for c in cols:d[c+'_difference']=d['home_'+c]-d['away_'+c]
        names=frozen['features'][task]['F0']+['lag_guard_minute_share'+('' if task=='A' else '_difference'),'lag_forward_minute_share'+('' if task=='A' else '_difference')]
        assert len(d)==len(d0) and d[names[-2:]].notna().all().all()
        est=LinearRegression() if task=='A' else LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
        source=ROOT/'results/roster_scenario_analysis_20261214_v1'
        source_path=source/'models'/(task+'_minutes_development.joblib')
        prior=json.loads((source/'experiment_manifest.json').read_text(encoding='utf8'))
        assert sha(source_path)==prior['outputs_sha256']['models/'+task+'_minutes_development.joblib']
        bundle=joblib.load(source_path)
        assert bundle['features']==names and bundle['fit_target_years']==[2022,2023,2024]
        pipe=bundle['estimator']
        assert int(pipe[1].n_samples_seen_)==len(d)
        name='Minutes Linear Regression' if task=='A' else 'Minutes LDA'
        r=dict(task=task,name=name,estimator=pipe,features=names,candidate_id=task+'_F0_plus_minutes_development',hyperparameters={} if task=='A' else {'solver':'lsqr','shrinkage':'auto'},reuse=True,model_source=source_path.relative_to(ROOT).as_posix(),calibrated=False)
        target=source_path
        models[task]=r;enriched[task]=d
        audits.append(dict(task=task,model=name,feature_set='Original F0 + lagged G/F minute shares',fit_n=len(d),fit_target_years='2021-22;2022-23;2023-24',hyperparameter_search=False,payroll_controlled=False,unknown_share_definition='Preserved; G+F+C+U=1',status='Reused verified v1 necessary original-specification refit; no additional fitting',new_artifact=r['model_source'],sha256=sha(target),features=json.dumps(names)))
    save('minute_model_refit_audit.csv',pd.DataFrame(audits));return enriched,models
