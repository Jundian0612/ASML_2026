"""Phase 3: immutable Phase 2 specifications -> development refit -> final assessment."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV,calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import confusion_matrix,roc_curve
from threadpoolctl import threadpool_info,threadpool_limits
import run_prediction_phase2 as p2

ROOT=Path(__file__).resolve().parent
S1=ROOT/'results/prediction_stage1_20261206_v2'
S2=ROOT/'results/prediction_phase2_20261206_v3'
READY=False
READS=[]
TEST_PATHS={S1/f'splits/{e}/test_features.csv' for e in ('A','B')}|{S1/f'sealed_test_labels/{e}/test_labels.csv' for e in ('A','B')}
BASE_INPUTS=[S1/x for x in ('manifest.json','feature_sets.json','classification_lag_only_feature_sets.json','experiment_design.md',
                           'dataset_split_manifest.csv','feature_availability_audit.csv','course_material_mapping.md')]
BASE_INPUTS += [S1/f'splits/{e}/{s}_{k}.csv' for e in ('A','B') for s in ('train','validation') for k in ('features','labels')]
BASE_INPUTS += [ROOT/x for x in ('AGENTS.md','docs/RESEARCH_RULES.md','docs/RESEARCH_STATUS.md','docs/prediction_phase3_protocol.md',
                                'run_prediction_phase2.py','run_prediction_phase3.py','test_prediction_phase3.py','validate_prediction_phase3.py')]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def csv(path):return pd.read_csv(path,float_precision='round_trip',low_memory=False,dtype={'game_id':str,'row_id':str})


def check_access(path,ready,out=None):
    p=Path(path).resolve()
    if p in TEST_PATHS and not ready:raise PermissionError('Test locked until ALL development fits complete')
    if p.is_relative_to(ROOT) and not (p in BASE_INPUTS or p in TEST_PATHS or p.is_relative_to(S2) or (out and p.is_relative_to(out))):
        raise PermissionError(f'Input not allowlisted: {p}')
    return p


def guard(out):
    def hook(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            mode,flags=args[1],args[2] or 0
            reading=(isinstance(mode,str) and ('r' in mode or '+' in mode)) or (mode is None and not flags&(os.O_WRONLY|os.O_RDWR))
            if reading:
                path=check_access(os.fsdecode(args[0]),READY,out)
                if path.is_relative_to(ROOT):READS.append(dict(path=path.relative_to(ROOT).as_posix(),test_unlocked=READY))
    sys.addaudithook(hook)


def preaudit():
    m=json.loads((S2/'experiment_manifest.json').read_text(encoding='utf-8'))
    for name,h in m['outputs_sha256'].items():assert sha(S2/name)==h,('Phase 2 output modified',name)
    assert sha(ROOT/'run_prediction_phase2.py')==m['inputs_sha256']['run_prediction_phase2.py']
    read=json.loads((S2/'logs/project_read_audit.json').read_text())
    assert read['test_feature_label_reads']==0 and not m['test_features_read'] and not m['test_labels_read']
    assert not any('test_features.csv' in s or 'test_labels.csv' in s for s in read['unique_project_reads'])
    fit=json.loads((S2/'logs/fit_scope_audit.json').read_text())
    assert all(set(r.get('years',[]))<={2022,2023} for f in fit for r in f['roles'])
    frozen=json.loads((S2/'selected_models.json').read_text(encoding='utf-8'))
    features=json.loads((S1/'feature_sets.json').read_text())
    assert frozen['features']==features and frozen['seed']==42 and frozen['threshold']==.5 and frozen['test_accessed']==False
    assert frozen['winners']['A']['overall']['candidate_id']=='A_Linear_Regression_F7_0'
    assert frozen['winners']['B']['overall']['candidate_id']=='B_LDA_F7_0'
    search=csv(S2/'hyperparameter_search_results.csv')
    assert (len(frozen['models']['A']),len(frozen['models']['B']))==(58,74)
    for e,rows in frozen['models'].items():
        for r in rows:
            ref=search[search.candidate_id==r['candidate_id']].iloc[0]
            assert ref.selected_within_model_feature_set and r['hyperparameters']==ref.hyperparameters
            assert r['feature_set']==ref.feature_set and r['random_seed']==42 and r['cpu_threads']==1
    representatives={}
    for e,rows in frozen['models'].items():
        for model in sorted({r['model'] for r in rows}):
            representatives[e,model]=p2.choose([r for r in rows if r['model']==model],e)['candidate_id']
    split=csv(S1/'dataset_split_manifest.csv');audit=csv(S1/'feature_availability_audit.csv')
    assert len(split)==5040 and len(audit)==80
    return frozen,features,representatives,dict(status='passed',phase2_hashes=len(m['outputs_sha256']),phase2_Test_training_tuning_selection=False,
        frozen_sha256=sha(S2/'selected_models.json'),historical_Test_outcomes_seen_in_earlier_work=True,refit_started=False,Test_opened=False)


def load_part(e,split):
    x=csv(S1/f'splits/{e}/{split}_features.csv')
    y=csv(S1/(f'sealed_test_labels/{e}/test_labels.csv' if split=='test' else f'splits/{e}/{split}_labels.csv'))
    assert x.row_id.tolist()==y.row_id.tolist() and x.row_id.is_unique
    assert set(x.split)=={split}
    assert set(x.target_season_end_year)==({'train':{2022,2023},'validation':{2024},'test':{2025}}[split])
    assert len(x)=={'A':{'train':60,'validation':30,'test':30},'B':{'train':2460,'validation':1230,'test':1230}}[e][split]
    sm=json.loads((S1/'manifest.json').read_text())['outputs_sha256']
    sm={k.replace('\\','/'):v for k,v in sm.items()}
    for kind in ('features','labels'):
        path=f'sealed_test_labels/{e}/test_labels.csv' if split=='test' and kind=='labels' else f'splits/{e}/{split}_{kind}.csv'
        assert sha(S1/path)==sm[path]
    assert (x.feature_season_end_year==x.target_season_end_year-1).all()
    if e=='A':assert (x.source_regular_season_last_game<x.forecast_origin).all()
    else:
        for side in ('home','away'):
            a=x[f'{side}_history_max_date'];valid=a.notna()
            assert (a[valid]<x.loc[valid,'game_date']).all()
        for col in [c for c in x if c.endswith('_difference')]:
            raw=col.removesuffix('_difference')
            if 'home_'+raw in x:
                np.testing.assert_allclose(x[col],x['home_'+raw]-x['away_'+raw],atol=1e-13,rtol=1e-13,equal_nan=True)
    return x,y[p2.TARGET[e]].to_numpy()


def fit_final(e,row,cols,x,y):
    assert set(x.target_season_end_year)<={2022,2023,2024} and len(x)==len(y)
    name=row['model'];params=json.loads(row['hyperparameters'])
    roles=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if 'Baseline' in name and name!='Historical Performance Baseline':
            model=dict(previous=name.startswith('Previous'),constant=float(y.mean()))
            roles=[dict(role='constant_or_persistence',n=len(y),years=[2022,2023,2024])]
        else:
            base=p2.pipeline(e,name,params)
            if 'SVM' in name:
                early=x.target_season_end_year.to_numpy()<2024;late=~early
                assert early.any() and late.any()
                base.fit(x.loc[early,cols],y[early])
                model=CalibratedClassifierCV(FrozenEstimator(base),method='sigmoid',n_jobs=1)
                model.fit(x.loc[late,cols],y[late])
                roles=[dict(role='base_and_preprocessing',n=int(early.sum()),years=[2022,2023]),
                       dict(role='sigmoid_calibration_only',n=int(late.sum()),years=[2024])]
            else:
                if name=='QDA':
                    z=base[:-1].fit_transform(x[cols],y)
                    ok,details=p2.qda_gate(z,y)
                    assert ok,('QDA development gate failed; stop, do not change specification',details)
                    roles.append(dict(role='development_covariance_gate',details=details))
                base.fit(x[cols],y);model=base
                roles.append(dict(role='model_and_preprocessing',n=len(y),years=[2022,2023,2024]))
    return model,dict(candidate_id=row['candidate_id'],roles=roles,warnings=[str(w.message) for w in caught],fitted_before_Test=True)


def raw_scores(model,cols,x):
    if isinstance(model,dict):return np.full(len(x),np.nan)
    base=model.estimator.estimator if isinstance(model,CalibratedClassifierCV) else model
    return base.decision_function(x[cols]) if hasattr(base,'decision_function') else np.full(len(x),np.nan)


def metric(e,y,p):
    result=p2.metrics(e,y,p)
    if e=='A':result['Mean_Prediction_Error']=float(np.mean(p-y))
    return result


def history_check(x,y):
    """Reconstruct each predictor from strict same-season outcome prefixes, no builder reuse."""
    states={};rows=[];outcomes=dict(zip(x.row_id,y))
    order=x.sort_values(['game_date','game_id'])
    for date,g in order.groupby('game_date',sort=True):
        teams=list(g.home_team_id)+list(g.away_team_id)
        assert len(teams)==len(set(teams)),'same-team same-day ambiguity'
        for r in g.itertuples():
            for side in ('home','away'):
                team=getattr(r,side+'_team_id');prior=states.get(team,[])
                n=len(prior);wins=[z[1] for z in prior]
                expected=dict(prior_games=n,no_current_season_history=int(n==0),
                              pregame_cumulative_wp=np.mean(wins) if n else np.nan,
                              pregame_recent5_wp=np.mean(wins[-5:]) if n else np.nan,
                              pregame_recent10_wp=np.mean(wins[-10:]) if n else np.nan,
                              rest_days=(pd.Timestamp(date)-pd.Timestamp(prior[-1][0])).days-1 if n else np.nan)
                for col,value in expected.items():
                    np.testing.assert_allclose(float(getattr(r,side+'_'+col)),value,atol=1e-13,rtol=1e-13,equal_nan=True)
                if n:assert prior[-1][0]<date
                rows.append(dict(row_id=r.row_id,side=side,team_id=team,game_date=date,prior_games=n,maximum_outcome_date=prior[-1][0] if n else None,strict_prefix_pass=True))
        # Update only after every same-day game feature is checked.
        for r in g.itertuples():
            states.setdefault(r.home_team_id,[]).append((date,int(outcomes[r.row_id])))
            states.setdefault(r.away_team_id,[]).append((date,1-int(outcomes[r.row_id])))
    assert len(states)==30
    return pd.DataFrame(rows)


def predictions(e,row,model,cols,x,y):
    p=p2.predict(e,model,cols,x)
    meta=['row_id','team_id','team_name','game_id','game_date','home_team_id','away_team_id','neutral_site','feature_season','target_season','lag_complete_salary_sample']
    d=x[[k for k in meta if k in x]].copy()
    d['candidate_id']=row['candidate_id'];d['model']=row['model'];d['feature_set']=row['feature_set'];d['actual']=y;d['prediction']=p
    if e=='A':
        d['Residual']=y-p;d['Absolute_Error']=abs(y-p);d['Squared_Error']=(y-p)**2;d['outside_0_1']=(p<0)|(p>1)
        for c in [c for c in x if c.startswith('lag_')]:d[c]=x[c].to_numpy()
    else:
        d['predicted_class']=(p>=.5).astype(int);d['predicted_probability']=p;d['decision_score']=raw_scores(model,cols,x)
        clipped=np.clip(p,1e-15,1-1e-15)
        d['Log_Loss_per_game']=-(y*np.log(clipped)+(1-y)*np.log1p(-clipped));d['Brier_per_game']=(p-y)**2
    return d


def evaluate(frozen,sets,reps,models,dev,tests,out):
    scores=[];preds={};allpred={'A':[],'B':[]}
    for e,rows in frozen['models'].items():
        for row in rows:
            cid=row['candidate_id'];model,cols=models[cid];x,y=tests[e]
            pred=predictions(e,row,model,cols,x,y);allpred[e].append(pred);preds[cid]=pred
            if e=='B':
                names=dict(zip(tests['A'][0].team_id,tests['A'][0].team_name))
                pred['home_team_name']=pred.home_team_id.map(names);pred['away_team_name']=pred.away_team_id.map(names)
            if cid==frozen['winners'][e]['overall']['candidate_id']:
                pred.to_csv(out/('primary_regression_test_predictions.csv' if e=='A' else 'primary_classification_test_predictions.csv'),index=False)
            d=dict(experiment=e,candidate_id=cid,model=row['model'],feature_set=row['feature_set'],hyperparameters=row['hyperparameters'],seed=42,
                   primary_selected=cid==frozen['winners'][e]['overall']['candidate_id'],family_representative=cid==reps[e,row['model']])
            d.update({'test_'+k:v for k,v in metric(e,y,pred.prediction.to_numpy()).items()})
            xd,yd=dev[e]
            d.update({'development_apparent_'+k:v for k,v in metric(e,yd,p2.predict(e,model,cols,xd)).items()})
            for k,v in row.items():
                if k.startswith(('train_','validation_')):d['phase2_'+k]=v
            scores.append(d)
    scores=pd.DataFrame(scores)
    for e,label in (('A','regression'),('B','classification')):
        scores[scores.experiment==e].to_csv(out/f'final_{label}_results.csv',index=False)
        pd.concat(allpred[e],ignore_index=True).to_csv(out/f'{label}_test_predictions.csv',index=False)
    scores[scores.family_representative].to_csv(out/'final_model_comparison.csv',index=False)
    fs=[];gaps=[]
    for e in ('A','B'):
        loss=p2.primary(e)
        for model,g in scores[(scores.experiment==e)&scores.feature_set.str.startswith('F')].groupby('model'):
            f0=g[g.feature_set=='F0']
            for row in g.to_dict('records'):
                row['test_loss_difference_vs_F0']=row['test_'+loss]-float(f0.iloc[0]['test_'+loss])
                row['phase2_validation_loss_difference_vs_F0']=row['phase2_validation_'+loss]-float(f0.iloc[0]['phase2_validation_'+loss])
                row['same_hyperparameters_as_F0']=row['hyperparameters']==f0.iloc[0].hyperparameters
                fs.append(row)
        for row in scores[scores.experiment==e].to_dict('records'):
            gaps.append(dict(experiment=e,candidate_id=row['candidate_id'],model=row['model'],feature_set=row['feature_set'],metric=loss,
                             phase2_training=row['phase2_train_'+loss],phase2_validation=row['phase2_validation_'+loss],
                             phase3_development_apparent=row['development_apparent_'+loss],phase3_test=row['test_'+loss],
                             phase2_validation_minus_training=row['phase2_validation_'+loss]-row['phase2_train_'+loss],
                             test_minus_phase2_validation=row['test_'+loss]-row['phase2_validation_'+loss],
                             test_minus_development_apparent=row['test_'+loss]-row['development_apparent_'+loss]))
    pd.DataFrame(fs).to_csv(out/'final_feature_set_comparison.csv',index=False)
    pd.DataFrame(gaps).to_csv(out/'generalization_gap.csv',index=False)
    return scores,preds


def loss_vector(e,d):return d.Squared_Error.to_numpy() if e=='A' else d.Log_Loss_per_game.to_numpy()


def paired_analysis(frozen,preds,tests,out):
    summary=[];detail=[];influence=[]
    for e in ('A','B'):
        rows=frozen['models'][e];main=frozen['winners'][e]['overall']['candidate_id']
        baseline_ids=[r['candidate_id'] for r in rows if 'Baseline' in r['model']]
        pairs=[(main,b,'selected_vs_baseline') for b in baseline_ids]
        for r in rows:
            if r['feature_set']=='F7':
                f0=next(z for z in rows if z['model']==r['model'] and z['feature_set']=='F0')
                pairs.append((r['candidate_id'],f0['candidate_id'],'same_family_F7_vs_F0'))
        for cid,bid,kind in pairs:
            a=preds[cid];b=preds[bid];assert a.row_id.tolist()==b.row_id.tolist()
            delta=loss_vector(e,a)-loss_vector(e,b)
            summary.append(dict(experiment=e,candidate_id=cid,reference_id=bid,comparison=kind,n=len(delta),mean_paired_loss_difference=delta.mean(),median_paired_loss_difference=np.median(delta),fraction_lower_loss=float((delta<0).mean()),inference='descriptive paired; no iid significance claim'))
            for rid,val in zip(a.row_id,delta):detail.append(dict(experiment=e,candidate_id=cid,reference_id=bid,row_id=rid,paired_loss_difference=val))
            if kind=='selected_vs_baseline':
                x,_=tests[e]
                teams=sorted(x.team_id.unique()) if e=='A' else sorted(set(x.home_team_id)|set(x.away_team_id))
                for team in teams:
                    touched=x.team_id.to_numpy()==team if e=='A' else (x.home_team_id.to_numpy()==team)|(x.away_team_id.to_numpy()==team)
                    influence.append(dict(experiment=e,candidate_id=cid,reference_id=bid,team_id=team,n_games_or_rows=int(touched.sum()),team_mean_paired_loss=float(delta[touched].mean()),leave_team_out_mean_difference=float(delta[~touched].mean()),method='descriptive overlapping-team influence, NOT cluster CI'))
                if e=='B':
                    for month in sorted(x.game_date.str[:7].unique()):
                        mask=x.game_date.str[:7].to_numpy()==month
                        influence.append(dict(experiment=e,candidate_id=cid,reference_id=bid,month=month,n_games_or_rows=int(mask.sum()),team_mean_paired_loss=float(delta[mask].mean()),method='calendar-month paired descriptive mean'))
    pd.DataFrame(summary).to_csv(out/'baseline_comparison.csv',index=False)
    pd.DataFrame(detail).to_csv(out/'paired_prediction_loss_differences.csv',index=False)
    pd.DataFrame(influence).to_csv(out/'dependence_aware_descriptive_influence.csv',index=False)
    return pd.DataFrame(summary)


def sensitivity_specs(frozen,sets):
    specs=[]
    for e in ('A','B'):
        main=frozen['winners'][e]['overall']
        rows=[main]
        if e=='B':rows += [r for r in frozen['models'][e] if r['model']=='Logistic Regression' and r['feature_set']=='F7']
        for row in rows:specs.append((e,'complete_source_salary_development',row,sets[e][row['feature_set']]))
    row=next(r for r in frozen['models']['B'] if r['model']=='Logistic Regression' and r['feature_set']=='F0')
    specs.append(('B','prespecified_season_start_lag_only',row,['lag_winning_percentage_difference']))
    return specs


def sensitivity_evaluate(specs,smodels,tests,preds,frozen,out):
    rows=[];detailed=[]
    for i,(e,scenario,row,cols) in enumerate(specs):
        x,y=tests[e];fitted,train_n=smodels[i];p=p2.predict(e,fitted,cols,x)
        for scope,mask in [('same_full_Test',np.ones(len(x),dtype=bool)),('complete_source_salary_Test',x.lag_complete_salary_sample.to_numpy(dtype=bool))]:
            loss=p2.primary(e)
            rows.append(dict(experiment=e,candidate_id=row['candidate_id'],scenario=scenario,scope=scope,development_n=train_n,test_n=int(mask.sum()),
                             primary_loss=metric(e,y[mask],p[mask])[loss],main_same_rows_loss=metric(e,y[mask],preds[row['candidate_id']].prediction.to_numpy()[mask])[loss],prespecified=True))
        for rid,actual,pp in zip(x.row_id,y,p):detailed.append(dict(experiment=e,scenario=scenario,candidate_id=row['candidate_id'],row_id=rid,actual=actual,prediction=pp))
    e='B';x,y=tests[e];row=frozen['winners'][e]['overall'];p=preds[row['candidate_id']].prediction.to_numpy()
    known_neutral=x.neutral_site.astype(str).str.lower().isin(['true','1']).to_numpy()
    mask=~known_neutral
    rows.append(dict(experiment=e,candidate_id=row['candidate_id'],scenario='exclude_known_neutral_games',scope='nonneutral_Test',development_n=3690,test_n=int(mask.sum()),primary_loss=metric(e,y[mask],p[mask])['Log_Loss'],main_same_rows_loss=metric(e,y,p)['Log_Loss'],prespecified=True))
    pd.DataFrame(rows).to_csv(out/'sensitivity_results.csv',index=False)
    pd.DataFrame(detailed).to_csv(out/'sensitivity_test_predictions.csv',index=False)
    return pd.DataFrame(rows)


def importance(frozen,sets,models,tests,out):
    rng=np.random.default_rng(42);rows=[];coefs=[]
    for e in ('A','B'):
        main=frozen['winners'][e]['overall'];cid=main['candidate_id'];fitted,cols=models[cid];x,y=tests[e];loss=p2.primary(e)
        initial=metric(e,y,p2.predict(e,fitted,cols,x))[loss]
        blocks={'Historical Performance':sets[e]['F0'],'Team Payroll':[c for c in cols if 'payroll' in c],
                'Roster Composition':[c for c in cols if 'roster' in c],'Position Salary Share':[c for c in cols if 'salary_share' in c]}
        for block,bc in blocks.items():
            for repeat in range(10):
                changed=x.copy()
                if e=='B' and block!='Historical Performance':
                    team=tests['A'][0].sort_values('team_id');perm=rng.permutation(len(team))
                    for col in bc:
                        annual=col.removesuffix('_difference');lookup=dict(zip(team.team_id,team[annual].to_numpy()[perm]))
                        changed[col]=changed.home_team_id.map(lookup)-changed.away_team_id.map(lookup)
                    method='joint team-season block permutation then rebuild home-away differences'
                else:
                    changed[bc]=x[bc].to_numpy()[rng.permutation(len(x))];method='joint row-block descriptive permutation'
                rows.append(dict(experiment=e,candidate_id=cid,split='Test_post_assessment_exploratory',block=block,repeat=repeat,
                                 loss_increase=metric(e,y,p2.predict(e,fitted,cols,changed))[loss]-initial,method=method))
        beta=fitted['model'].coef_.ravel()
        for c,b in zip(cols,beta):coefs.append(dict(experiment=e,candidate_id=cid,feature=c,standardized_coefficient=float(b),interpretation='noncausal conditional linear association; correlated/compositional predictors'))
    pd.DataFrame(rows).to_csv(out/'final_block_permutation_importance.csv',index=False)
    pd.DataFrame(coefs).to_csv(out/'final_standardized_coefficients.csv',index=False)
    return pd.DataFrame(rows)


def savefig(out,name,fig):
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/'figures'/f'{name}.{ext}',dpi=300,bbox_inches='tight',metadata={'Creator':'ASML NBA Phase 3'})
    plt.close(fig)


def figures(frozen,scores,preds,tests,paired,sens,imp,out):
    fig,ax=plt.subplots(figsize=(12,3));ax.set_xlim(-.7,4.7);ax.set_ylim(-.7,1.3)
    for i,(season,role,color) in enumerate(zip(['2020-21','2021-22','2022-23','2023-24','2024-25'],['Initial history','Training','Training','Validation','Final Test'],['#bbbbbb','#4078aa','#4078aa','#dd9944','#44aa88'])):
        ax.barh(0, .85,left=i-.425,height=.5,color=color);ax.text(i,.45,season,ha='center');ax.text(i,0,role,ha='center',color='white' if i else 'black',fontsize=10)
    ax.text(2,-.48,'Phase 3 Development Refit: 2021-22 to 2023-24 (SVM calibration separated)',ha='center');ax.axis('off');ax.set_title('Temporal Design: Lagged Features -> Next-season Targets')
    savefig(out,'01_train_validation_test_timeline',fig)
    fig,ax=plt.subplots(figsize=(12,3.5));ax.axis('off')
    for i,text in enumerate(['Prior-season Salary / Roster\n+ Strict Pregame History','Frozen Phase 2 Features\n+ Fixed Model Parameters','Development Refit\nA:90 / B:3690','Final Test 2024-25\nA:30 / B:1230']):
        ax.text(.12+i*.25,.5,text,ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',facecolor='#e2edf5'),transform=ax.transAxes,fontsize=10)
        if i<3:ax.annotate('',xy=(.245+i*.25,.5),xytext=(.21+i*.25,.5),xycoords='axes fraction',arrowprops=dict(arrowstyle='->'))
    ax.set_title('Research Framework: Retrospective Out-of-sample Prediction (No Test Reselection)')
    savefig(out,'02_research_framework',fig)
    for e in ('A','B'):
        loss=p2.primary(e);fam=scores[(scores.experiment==e)&scores.family_representative].sort_values('phase2_validation_'+loss)
        fig,ax=plt.subplots(figsize=(10,5));colors=['#c96a38' if b else '#437ca0' for b in fam.primary_selected]
        ax.barh(range(len(fam)),fam['test_'+loss],color=colors);ax.set(yticks=range(len(fam)),yticklabels=fam.model+' / '+fam.feature_set,xlabel='Final Test '+loss,title=f'{e} Frozen Family Representatives: Final Testing');savefig(out,f'{e}_final_model_comparison',fig)
        fig,ax=plt.subplots(figsize=(12,5));pos=np.arange(len(fam))
        for offset,field,label in [(-.25,'phase2_train_','Phase 2 Training'),(0,'phase2_validation_','Phase 2 Validation'),(.25,'test_','Phase 3 Final Test (refit)')]:
            ax.bar(pos+offset,fam[field+loss],width=.24,label=label)
        ax.set(xticks=pos,xticklabels=fam.model+' / '+fam.feature_set,ylabel=loss,title=f'{e} Training / Validation / Test Error (Different Fit Pools)');plt.setp(ax.get_xticklabels(),rotation=45,ha='right');ax.legend(fontsize=8);savefig(out,f'{e}_train_validation_test_error',fig)
        pivot=scores[(scores.experiment==e)&scores.feature_set.str.startswith('F')].pivot(index='model',columns='feature_set',values='test_'+loss)
        fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(pivot,cmap='viridis_r',aspect='auto');ax.set(xticks=range(len(pivot.columns)),xticklabels=pivot.columns,yticks=range(len(pivot)),yticklabels=pivot.index,title=f'{e} Frozen Feature Sets: Final Test {loss}');fig.colorbar(im,ax=ax);savefig(out,f'{e}_final_feature_set_comparison',fig)
        fig,ax=plt.subplots(figsize=(6,5));ax.scatter(pivot.F0,pivot.F7)
        for name,r in pivot.iterrows():ax.annotate(name,(r.F0,r.F7),fontsize=7,xytext=(3,2),textcoords='offset points')
        lo=min(pivot.F0.min(),pivot.F7.min());hi=max(pivot.F0.max(),pivot.F7.max());ax.plot([lo,hi],[lo,hi],'k--');ax.set(xlabel='F0 Final Test '+loss,ylabel='F7 Final Test '+loss,title=f'{e} Same-family F0 vs F7 (Below Line = F7 Better)');savefig(out,f'{e}_F0_vs_F7',fig)
    main=frozen['winners']['A']['overall']['candidate_id'];d=preds[main]
    fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].scatter(d.actual,d.prediction);axes[0].plot([0,1],[0,1],'k--');axes[0].set(xlabel='Actual Winning Percentage',ylabel='Predicted Winning Percentage',title='Final Test: Linear Regression / F7')
    axes[1].scatter(d.prediction,d.Residual);axes[1].axhline(0,color='black',ls='--');axes[1].set(xlabel='Predicted Winning Percentage',ylabel='Residual (Actual - Predicted)',title='Final Test Residuals');savefig(out,'A_actual_predicted_residual',fig)
    d=d.sort_values('Absolute_Error');fig,ax=plt.subplots(figsize=(9,8));ax.barh(range(len(d)),d.Residual,color=np.where(d.Residual>=0,'#447faa','#c96a38'));ax.set(yticks=range(len(d)),yticklabels=d.team_name,xlabel='Actual - Predicted Winning Percentage',title='A Final Test: Team-level Prediction Error / Frozen Linear F7');savefig(out,'A_team_prediction_error',fig)
    fam=scores[(scores.experiment=='B')&scores.family_representative];fig,ax=plt.subplots(figsize=(8,6))
    for r in fam.itertuples():
        d=preds[r.candidate_id];fpr,tpr,_=roc_curve(d.actual,d.prediction);ax.plot(fpr,tpr,label=f'{r.model}/{r.feature_set}: {r.test_ROC_AUC:.3f}',lw=2.5 if r.primary_selected else 1)
    ax.plot([0,1],[0,1],'k--');ax.set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='B Final Test: Frozen Family ROC Curves');ax.legend(fontsize=7);savefig(out,'B_final_ROC',fig)
    ids=[frozen['winners']['B']['overall']['candidate_id'],next(r['candidate_id'] for r in frozen['models']['B'] if r['model']=='Historical Performance Baseline')]
    fig,axes=plt.subplots(1,2,figsize=(10,4));bins=[]
    for ax,cid in zip(axes,ids):
        d=preds[cid];cm=confusion_matrix(d.actual,d.predicted_class,labels=[0,1]);ax.imshow(cm,cmap='Blues')
        for (i,j),n in np.ndenumerate(cm):ax.text(j,i,str(n),ha='center',va='center')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted Home Win',ylabel='Actual Home Win',title=cid.replace('B_','').replace('_',' '),xticklabels=['Loss','Win'],yticklabels=['Loss','Win'])
    fig.suptitle('B Final Test: Confusion Matrices / Threshold 0.5');savefig(out,'B_final_confusion_matrices',fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for cid in ids:
        d=preds[cid];yy,xx=calibration_curve(d.actual,d.prediction,n_bins=5,strategy='uniform');ax.plot(xx,yy,'o-',label=cid.replace('B_','').replace('_',' '));ix=np.minimum((d.prediction.to_numpy()*5).astype(int),4)
        for b in range(5):
            mask=ix==b;bins.append(dict(candidate_id=cid,bin=b,n=int(mask.sum()),predicted_probability=d.prediction[mask].mean(),observed_frequency=d.actual[mask].mean()))
    ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Mean Predicted Probability',ylabel='Observed Home Win Rate',title='B Final Test: Calibration (5 Fixed Bins)');ax.legend(fontsize=8);savefig(out,'B_final_calibration',fig);pd.DataFrame(bins).to_csv(out/'final_calibration_bins.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for e,ax in zip(('A','B'),axes):
        g=imp[imp.experiment==e].groupby('block').loss_increase.agg(['mean','std']);ax.barh(range(len(g)),g['mean'],xerr=g['std']);ax.set(yticks=range(len(g)),yticklabels=g.index,xlabel=f'Final Test {p2.primary(e)} increase',title=f'{e} Exploratory Block Permutation (Frozen Model)')
    savefig(out,'final_exploratory_block_importance',fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for e,ax in zip(('A','B'),axes):
        g=sens[(sens.experiment==e)&(sens.scenario=='complete_source_salary_development')&(sens.scope=='same_full_Test')];xx=np.arange(len(g));ax.bar(xx-.18,g.main_same_rows_loss,width=.36,label='All Development');ax.bar(xx+.18,g.primary_loss,width=.36,label='Complete Source Salary Development');ax.set(xticks=xx,xticklabels=['Primary' if c==frozen['winners'][e]['overall']['candidate_id'] else 'Logistic F7' for c in g.candidate_id],ylabel='Final Test '+p2.primary(e),title=f'{e} Prespecified Missing Salary Sensitivity');ax.legend(fontsize=7)
    savefig(out,'final_missing_salary_sensitivity',fig)


def reports(frozen,scores,preds,paired,sens,out,audit):
    main={e:scores[scores.candidate_id==frozen['winners'][e]['overall']['candidate_id']].iloc[0] for e in ('A','B')}
    representatives=scores[scores.family_representative].copy()
    overview=[]
    for e in ('A','B'):
        loss=p2.primary(e)
        for r in representatives[representatives.experiment==e].to_dict('records'):
            overview.append(dict(experiment=e,model=r['model'],features=r['feature_set'],primary_selected=r['primary_selected'],
                                 phase2_training=r['phase2_train_'+loss],phase2_validation=r['phase2_validation_'+loss],
                                 development_apparent=r['development_apparent_'+loss],final_Test=r['test_'+loss]))
    overview=pd.DataFrame(overview)
    for e in ('A','B'):
        q=overview[overview.experiment==e].copy();q['posthoc_Test_rank_not_selection']=q.final_Test.rank(method='min').astype(int)
        q.to_csv(out/f'{e}_frozen_family_summary.csv',index=False)
    selected_summary=pd.DataFrame([dict(experiment=e,model=main[e]['model'],features='F7',metric=p2.primary(e),Test=main[e]['test_'+p2.primary(e)],phase2_validation=main[e]['phase2_validation_'+p2.primary(e)]) for e in ('A','B')])
    intro="""# ASML 2026 — Phase 3 Final Research Report

## 定位與執行稽核

Retrospective Out-of-sample Prediction；不是同季描述分析、不是因果推論，也不是已證實的真實歷史賽前部署。薪資是季末名單已知年度薪資參考小計；historical publication-vintage未證，Unknown Salary未填0。Phase 2使用的Train／Validation、132組設定及207個輸出hashes已核對，沒有發現重大流程錯誤；Phase 2未讀Test features/labels作訓練、調參、選模。更早的研究曾檢視2024–25 outcomes，所以不宣稱整個專案的pristine untouched Test。

## 固定研究設計

2021–22／2022–23為原Training、2023–24為原Validation。Phase 3一般模型重新fit development A90／B3690；SVM base/imputer/scaler fit前兩季2460、sigmoid calibration fit2023–24的1230，角色分開。所有132個main設定與4個原定sensitivity fit在Test解鎖前完成。2024–25 Test A30隊／B1230場，不因目標季薪資coverage排除球隊；source-season缺漏與首場dynamic NA保留，median/scaler只從development估計。

主模型永久保留 **A Linear Regression/F7、B LDA/F7**。其他設定及家族代表均由Phase 2 Validation決定，不因Test結果改名或調參。沒有新hyperparameter search、early stopping、threshold tuning、feature selection或Test期間模型更新。B是rolling game-day forecast；同季已完成結果可更新狀態，並由strict outcome prefix獨立核對，不能說成季初一次預測全季。

## 主要選定模型的 Final Test

"""
    text=intro+p2.table(selected_summary)+'\n\n'
    for e in ('A','B'):
        text+=f'## Experiment {e}：預先凍結的家族代表\n\n'+p2.table(overview[overview.experiment==e])+'\n\n'
    text+="## 指標與差距的正確解讀\n\n原Training／Validation是Phase 2估計器的分數；development apparent是本輪重新fit後的in-sample分數。Test−Validation同時混合了refit及新季分布，不能解釋成同一模型的純generalization gap。Test−development apparent也只是本季描述，不能從單一切分分解bias/variance或估計Bayes risk。A RMSE是勝率單位、R²以Test target mean作分母；Mean Prediction Error=mean(predicted−actual)，Residual=actual−predicted，主預測不clip。B threshold=.5，probability及decision score分開，Log Loss epsilon=1e-15，Precision/Recall/F1零分母為0，Specificity無分母留NA。\n\n"
    for e in ('A','B'):
        r=main[e]
        if e=='A':text+=f"A選定模型：MSE={r.test_MSE:.6f}、RMSE={r.test_RMSE:.6f}、MAE={r.test_MAE:.6f}、R²={r.test_R_squared:.6f}、Mean Prediction Error={r.test_Mean_Prediction_Error:.6f}、[0,1]外預測={int(r.test_outside_0_1)}。\n\n"
        else:text+=f"B選定模型：Accuracy={r.test_Accuracy:.6f}、Precision={r.test_Precision:.6f}、Recall={r.test_Recall:.6f}、Specificity={r.test_Specificity:.6f}、F1={r.test_F1_score:.6f}、ROC AUC={r.test_ROC_AUC:.6f}、Log Loss={r.test_Log_Loss:.6f}、Brier={r.test_Brier_Score:.6f}。Confusion rows actual／cols predicted：[ [{int(r.test_TN)},{int(r.test_FP)}], [{int(r.test_FN)},{int(r.test_TP)}] ]。\n\n"
    text+="## 配對誤差比較\n\n"+p2.table(paired)+"\n\nA配對loss差為squared error，B為Log Loss；負值表示candidate較reference好。不能把A的MSE差當成RMSE差。逐列差、每隊及calendar-month摘要另存；它們不是iid-game significance tests。\n\n## 主要結論與報告導航\n\n請連同[八項研究問題](./final_research_findings.md)、[敏感度](./sensitivity_analysis_report.md)、[不確定性](./prediction_uncertainty_report.md)、[理論與模型解讀](./model_interpretation.md)閱讀，不能只看Test排名。[圖表索引](./figures/README.md)包含PNG及PDF。所有模型已停止開發，不用本Test修改設定。\n\n## Reproducibility / AI usage\n\nWindows .venv-nba、CPU1、seed42，無安裝、WSL、GPU或Git Push；原始與既有結果不覆寫。輸入、凍結設定、來源程式／文件快照、final模型及輸出SHA-256、packages、fit scopes、Test開鎖事件與讀取路徑均保存。OpenAI Codex協助實作、核對、理論整理與草稿；數值由本地程式產生，研究者負責審查與最終主張。[課程與ESL已讀範圍／references](./course_material_mapping.md)沿用第一階段，不假稱全書／全部影片或XGBoost全文已讀。\n"
    (out/'phase3_final_report.md').write_text(text,encoding='utf-8')
    uncertainty="""# Prediction Uncertainty and Dependence

本研究不提供p-values、iid-game Confidence Intervals或名義95% prediction intervals。A只有單一Test season的30隊；勝率來自互相對戰、全聯盟平均受到賽程約束，不能假定30個獨立抽樣隊伍。B1230場每場連結兩隊、每隊重複82場，時間及對手相依，簡單逐場bootstrap／binomial SE／DeLong iid套用不足以證明獨立泛化。

baseline_comparison.csv使用完全相同rows的paired loss，另保存逐列差與leave-one-team-out influence、B per-team／calendar-month均值。B的team cohorts彼此重疊、一場出現兩個team summaries；這些不是獨立clusters，也不是正式two-way/dyadic robust variance估計。leave-team-out均值只描述單隊影響，不是重新fit、CV或jackknife confidence interval。首場資料缺漏、Unknown Salary金額、historical snapshot revisions及future season shift仍是未被這些點估計量涵蓋的不確定性。

Predicted win probability是估計的conditional posterior，不是已知真實概率或模型參數信賴區間；calibration curve僅五個固定bins且同樣有相依性。Permutation10次的SD是擾動間變異，不是EPE的CI。使用者可報改善幅度與一致性，但本樣本不支持強行宣稱統計顯著、Bayes-optimal或薪資因果效果。

未來研究若另行授權，可預先設計更多獨立season、dyadic/team與time dependence的推論或rolling-origin評估；不能在本Test上反覆改方法直到顯著。本輪模型開發已停止。
"""
    (out/'prediction_uncertainty_report.md').write_text(uncertainty,encoding='utf-8')
    sens_text="# Prespecified Sensitivity Analysis\n\n"+p2.table(sens)+"\n\n所有sensitivity models在Test解鎖前以原固定參數fit。complete_source_salary_development不補個別薪資，只排除source t有缺薪資的development rows；同full Test與同complete-source Test subset比較，不能將不同Test樣本的分數直接當改善。main_same_rows_loss對complete情境是主模型在相同rows的分數；neutral情境的該欄為全Test參考，因此差異同時包含樣本改變，不是模型改善。lag-only與rolling的資訊時點不同，固定同一Logistic F0 C、不作新選模。\n\n## 未擴張的敏感度範圍\n\n已凍結的F0/F1比較有無Payroll Ratio；F2/F3及F4–F7比較Roster／Position Salary Share，Linear／Nonlinear比較仍限原設定。不存在已凍結的不同Base/Cap/Cash口徑、Salary Cap Ratio或完全無Historical Performance的配置；本輪不臨時造新features或新模型，因此不能回答這些全新ablation。已知薪資小計不冒充完整Payroll。無新增資料查核／抓取。\n\nTest block importance、team error排序及Test排名屬post-assessment descriptive／exploratory解讀，並非額外獨立驗證；不得據此再開發模型。\n"
    (out/'sensitivity_analysis_report.md').write_text(sens_text,encoding='utf-8')
    theory=(S2/'model_theory_summary.md').read_text(encoding='utf-8')
    interpretation="# Final Model Interpretation\n\n"
    for e in ('A','B'):
        loss=p2.primary(e);r=main[e]
        ens=representatives[(representatives.experiment==e)&representatives.model.str.contains('Forest|XGBoost')]
        interpretation+=f"## {e}：實際選定模型與Ensembles\n\n主模型{r['model']}/F7的Final Test {loss}={r['test_'+loss]:.6f}；Phase 2 Validation={r['phase2_validation_'+loss]:.6f}。\n\n"+p2.table(ens,['model','feature_set','phase2_train_'+loss,'phase2_validation_'+loss,'development_apparent_'+loss,'test_'+loss])+"\n\n"
        if (ens['test_'+loss]>r['test_'+loss]).all():interpretation+="在這個Test季，原選定簡單模型的主要loss也低於兩個ensemble代表。這與小樣本、弱增量訊號和variance控制的解釋相容，但不是已識別bias–variance分解或普遍定理。\n\n"
        else:interpretation+="至少有一個已凍結ensemble代表的Test loss低於原主模型，因此不能宣稱簡單模型在Test仍一律較好。仍保留原主模型；差異可能來自season shift、refit與有限樣本，不能依此Test重新選模。\n\n"
    interpretation+="## Importance與係數\n\nfinal_standardized_coefficients.csv保留development標準化後的Linear/LDA係數。它們不是causal effect，也不是位置資金互相獨立的效果。Final Test block permutation僅post-assessment exploratory，B annual blocks先在30個team-season一致置換再重建全部home−away；historical block joint-row擾動含年度/逐場成分，可能生成不自然組合。相關features可能分攤importance，不能把小importance等同沒有訊息。另保留Phase 2 Validation importance，避免只展示Test中較有利的一種圖。\n\n## Bias–Variance與Loss\n\n較低Training error不保證較低EPE；深樹／小k容易擬合局部雜訊，regularization、minimum leaf、shrinkage及弱boosting限制複雜度。Linear conditional mean與Gaussian shared-covariance LDA在訊號近似平滑／線性、小樣本時可能較穩定，但是否勝出只能看本表實際分數。RF是bagging加隨機features的平均、boosting是逐步沿loss gradient改善，兩者都沒有必勝保證。ROC AUC只量排序，Log Loss/Brier是整體機率品質，不是純calibration；三者排序可能不同。\n\n## 沿用的課程方法原理與已讀References\n\n以下保存Phase 2理論文件原文。其中參數候選表與校準年份是Phase 2選模時的歷史protocol，**不是本輪重新調參**；Phase 3已使用每組凍結設定，且SVM明確改用原設計的前兩季base／2023–24 calibration。當前fit roles及實際Test結果以上方正文與final manifest為準。\n\n"+theory
    (out/'model_interpretation.md').write_text(interpretation,encoding='utf-8')
    findings="# Final Research Findings — No Test Reselection\n\n"
    labels=[('F1','球隊薪資／Payroll Ratio'),('F2','Roster Position Composition'),('F3','Position Salary Share')]
    for n,(fs,label) in enumerate(labels,1):
        findings+=f'## {n}. {label}是否有額外預測價值？\n\n'
        for e,model in (('A','Linear Regression'),('B','LDA')):
            g=scores[(scores.experiment==e)&(scores.model==model)].set_index('feature_set');loss=p2.primary(e)
            a,b=g.loc['F0','test_'+loss],g.loc[fs,'test_'+loss]
            findings+=f"{e}同模型F0→{fs}：Test {loss} {a:.6f}→{b:.6f}，差={b-a:+.6f}，本季{'改善' if b<a else '沒有改善'}。這是與歷史表現搭配時的操作性feature比較，不是薪資的因果效果或所有未來season的保證。\n\n"
    findings+='## 4. 加入全部薪資與陣容是否優於Historical Performance？\n\n'
    for e,model in (('A','Linear Regression'),('B','LDA')):
        g=scores[(scores.experiment==e)&(scores.model==model)].set_index('feature_set');loss=p2.primary(e)
        a,b=g.loc['F0','test_'+loss],g.loc['F7','test_'+loss]
        reference=next(r for r in frozen['models'][e] if r['model']==('Previous-season WP Baseline' if e=='A' else 'Historical Performance Baseline'))
        ref=scores[scores.candidate_id==reference['candidate_id']].iloc[0]['test_'+loss]
        findings+=f"{e}主模型F7={b:.6f}，同家族F0={a:.6f}（差{b-a:+.6f}）；預定簡單歷史基準={ref:.6f}（差{b-ref:+.6f}）。{'對兩者皆改善' if b<a and b<ref else '不是對所有歷史基準都有一致改善'}，不得把某個比較的優勢擴大成全面有效。\n\n"
    findings+='## 5. 哪些模型有較好Generalization？\n\n'+p2.table(overview)+"\n\n原主模型維持不變。Test後的排名差異只能描述；模型誤差包含有限sample與季節變動，不能從一季宣告普遍最佳。Train／Validation／Test不是完全同一fit pool，解釋gap時須區分。\n\n"
    effects=[]
    for e,model in (('A','Linear Regression'),('B','LDA')):
        g=scores[(scores.experiment==e)&(scores.model==model)].set_index('feature_set');key='test_'+p2.primary(e)
        effects.append(float(g.loc['F7',key]-g.loc['F0',key]))
    direction='一致（兩者皆改善）' if all(v<0 for v in effects) else ('一致（兩者皆未改善）' if all(v>=0 for v in effects) else '不一致')
    findings+='## 6. Regression與Classification是否一致？\n\n'+f"同主模型家族F7−F0：A={effects[0]:+.6f} RMSE、B={effects[1]:+.6f} Log Loss，誤差變化方向{direction}。兩者target、loss與forecast origin不同，不直接比較數值大小；B額外有當季已完成比賽歷史。\n\n"
    findings+='## 7. 改善是否具實際意義？\n\n'
    for e,model in (('A','Linear Regression'),('B','LDA')):
        g=scores[(scores.experiment==e)&(scores.model==model)].set_index('feature_set');key='test_'+p2.primary(e);a,b=g.loc['F0',key],g.loc['F7',key]
        findings+=f"{e}相對同家族F0的loss下降比例={(a-b)/a*100:.2f}%；"+(f"A RMSE差換成82場賽季尺度約{(a-b)*82:.2f}場（只是誤差尺度換算，非額外贏球或因果效益）。" if e=='A' else "Log Loss差不直接等同可增加多少勝場、決策收益或投注獲利。")+'\n\n'
    findings+="只報觀測幅度，未事先定義外部決策成本／效益門檻；沒有可靠獨立CI／p-value，不宣稱顯著或具部署經濟價值。\n\n## 8. 資料與方法限制\n\n五季資料僅得到三個development targets及一個Test季；A90/30、B隊伍與時間相依。Salary來源口徑非完整Cap/Cash/Dead Cap，年度final-roster snapshot非逐場實際在隊或available payroll，位置為粗分類／混合權重。Unknown Salary未補0但已知小計仍可能有偏差，coverage sensitivity不代表全部金額不確定性。歷史發布版本未證、原Test outcomes曾在更早工作被檢視，不能冒稱pristine prospective deployment。多模型／F sets Validation selection有optimism，Final Test不再改模型；相關feature importance及非隨機資料不能支持因果推論。\n\n## 期末報告／Beamer建議\n\n用10–12頁：問題與prediction定位→資料／財務定義與vintage→時間線／refit與SVM校準→F0–F7／baselines→原Validation選模→Final Regression→Final Classification→同模型F0/F7與paired losses→sensitivity／importance→誠實結論與限制。優先展示固定主模型，不把Test排名第一改稱事前選定；以英文PNG/PDF圖嵌入，將完整參數表及AI usage/references置附錄。後續僅整理文字／簡報，不再模型開發或重新使用本Test調參。\n"
    (out/'final_research_findings.md').write_text(findings,encoding='utf-8')
    (out/'course_material_mapping.md').write_text('# Phase 3 Course / ESLII Mapping\n\n本輪模型已完成final refit/testing；下方保留第一階段的教材閱讀範圍與當時AI disclosure，不將其「沒有訓練」敘述當成本階段狀態。實際模型與結果對照見 [model interpretation](./model_interpretation.md)，本輪未宣稱新增閱讀全部教材。\n\n'+(S1/'course_material_mapping.md').read_text(encoding='utf-8'),encoding='utf-8')
    for folder in (out,out/'models',out/'logs',out/'figures'):
        target='./phase3_final_report.md' if folder==out else '../phase3_final_report.md'
        txt=f'# Phase 3 Final Testing\n\n目的：依凍結設定development refit與固定2024–25 Final Testing，完成後停止模型開發。方法、結果、修改與限制見[完整報告]({target})。本輪獨立版本，不覆寫Phase 1/2與原始資料；models為final development-fitted，SVM時間校準分段。\n\n重現只准同設定technical replay，使用新run ID，不得用Test調參：\n\n```powershell\n.\\.venv-nba\\Scripts\\python.exe -B nba_payroll_roster_project\\run_prediction_phase3.py --run-id NEW_UNIQUE_RUN_ID\n```\n'
        if folder==out/'figures':txt+='\n## Figures\n\n'+'\n'.join(f'- [{p.stem} PNG](./{p.name}) / [PDF](./{p.stem}.pdf)' for p in sorted(folder.glob('*.png')))+'\n'
        (folder/'README.md').write_text(txt,encoding='utf-8')


def main():
    global READY
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);args=parser.parse_args()
    assert args.run_id.replace('_','').replace('-','').isalnum()
    out=ROOT/'results'/args.run_id;out.mkdir(exist_ok=False)
    for name in ('models','figures','logs'):(out/name).mkdir()
    guard(out);start=time.perf_counter()
    frozen,sets,reps,audit=preaudit()
    p2.write_json(out/'logs/pre_execution_audit.json',audit)
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in BASE_INPUTS}
    inputs.update({p.relative_to(ROOT).as_posix():sha(p) for p in S2.rglob('*') if p.is_file()})
    for path in BASE_INPUTS:
        if path.suffix in ('.md','.py'):
            target=out/'logs/input_snapshots'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    p2.write_json(out/'logs/frozen_selection_copy.json',frozen)
    registry=[]
    for e,rows in frozen['models'].items():
        for row in rows:registry.append(dict(experiment=e,candidate_id=row['candidate_id'],model=row['model'],feature_set=row['feature_set'],hyperparameters=row['hyperparameters'],primary_selected=row['candidate_id']==frozen['winners'][e]['overall']['candidate_id'],family_representative=row['candidate_id']==reps[e,row['model']]))
    pd.DataFrame(registry).to_csv(out/'frozen_evaluation_registry.csv',index=False)
    np.random.seed(42);fits=[];models={};smodels={}
    with threadpool_limits(1):
        dev={}
        for e in ('A','B'):
            xt,yt=load_part(e,'train');xv,yv=load_part(e,'validation')
            dev[e]=(pd.concat([xt,xv],ignore_index=True),np.r_[yt,yv])
            assert len(dev[e][0])=={'A':90,'B':3690}[e]
        for e,rows in frozen['models'].items():
            x,y=dev[e]
            for row in rows:
                cols=sets[e][row['feature_set']] if row['feature_set']!='none' else []
                model,record=fit_final(e,row,cols,x,y);record['fit_finished_utc']=now();record['scope']='main';fits.append(record)
                models[row['candidate_id']]=(model,cols)
                joblib.dump(dict(estimator=model,features=cols,frozen_configuration=row),out/'models'/(row['candidate_id']+'.joblib'))
                print('REFIT',row['candidate_id'],flush=True)
        specs=sensitivity_specs(frozen,sets)
        for i,(e,scenario,row,cols) in enumerate(specs):
            x,y=dev[e];mask=x.lag_complete_salary_sample.to_numpy(dtype=bool) if scenario.startswith('complete') else np.ones(len(x),dtype=bool)
            fitted,record=fit_final(e,row,cols,x[mask],y[mask]);record.update(scope=scenario,fit_finished_utc=now());fits.append(record)
            smodels[i]=(fitted,int(mask.sum()));joblib.dump(dict(estimator=fitted,features=cols,scenario=scenario),out/'models'/f'sensitivity_{i}.joblib')
        p2.write_json(out/'logs/final_fit_scope_audit.json',fits)
        model_hashes={p.relative_to(out).as_posix():sha(p) for p in (out/'models').glob('*.joblib')}
        p2.write_json(out/'logs/Test_unlock_event.json',dict(event='ALL_MAIN_AND_SENSITIVITY_DEVELOPMENT_FITS_COMPLETE',time_utc=now(),main_configurations=len(models),sensitivity_configurations=len(smodels),frozen_selection_sha256=sha(S2/'selected_models.json'),model_sha256_before_Test=model_hashes))
        READY=True
        tests={e:load_part(e,'test') for e in ('A','B')}
        history_check(*tests['B']).to_csv(out/'logs/Test_pregame_prefix_audit.csv',index=False)
        for path in TEST_PATHS:inputs[path.relative_to(ROOT).as_posix()]=sha(path)
        scores,preds=evaluate(frozen,sets,reps,models,dev,tests,out)
        paired=paired_analysis(frozen,preds,tests,out)
        sens=sensitivity_evaluate(specs,smodels,tests,preds,frozen,out)
        imp=importance(frozen,sets,models,tests,out)
        figures(frozen,scores,preds,tests,paired,sens,imp,out)
        reports(frozen,scores,preds,paired,sens,out,audit)
        pools=threadpool_info()
        assert all(sha(out/k)==v for k,v in model_hashes.items()),'Model artifact changed after Test unlock'
    assert all(sha(ROOT/k)==v for k,v in inputs.items()),'Input or prior result changed'
    p2.write_json(out/'logs/project_read_audit.json',READS)
    outputs={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
    manifest=dict(status='complete_final_testing_model_development_stopped',run_id=args.run_id,finished_utc=now(),execution_seconds=time.perf_counter()-start,
                  interpreter=sys.executable,python=platform.python_version(),seed=42,cpu_threads=1,threadpools=pools,
                  packages={n:importlib.metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn','xgboost','matplotlib','seaborn','joblib','threadpoolctl')},
                  git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),git_dirty=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
                  frozen_selection_sha256=sha(S2/'selected_models.json'),primary_model_ids={e:frozen['winners'][e]['overall']['candidate_id'] for e in ('A','B')},
                  main_configurations=132,sensitivity_configurations=4,fit_after_Test_unlock=0,hyperparameter_search_performed=False,Test_reselection=False,
                  inputs_sha256=inputs,outputs_sha256=outputs,packages_installed=False,original_results_changed=False)
    p2.write_json(out/'final_experiment_manifest.json',manifest)
    print(scores[scores.primary_selected][['experiment','model','feature_set','test_RMSE','test_Log_Loss','test_ROC_AUC']].to_json(orient='records'),flush=True)


if __name__=='__main__':main()
