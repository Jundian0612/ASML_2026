"""Independent Final Test output reconstruction, integrity and no-refit checks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_squared_error,mean_absolute_error,r2_score,log_loss,roc_auc_score,brier_score_loss,
                            confusion_matrix,precision_score,recall_score,f1_score)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csv(p):return pd.read_csv(p,float_precision='round_trip',low_memory=False,dtype={'game_id':str,'row_id':str})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);parser.add_argument('--check-id',required=True);parser.add_argument('--replay-id');args=parser.parse_args()
    root=Path(__file__).resolve().parent;out=root/'results'/args.run_id;check=root/'results'/args.check_id;check.mkdir(exist_ok=False)
    m=json.loads((out/'final_experiment_manifest.json').read_text())
    for name,h in m['outputs_sha256'].items():assert sha(out/name)==h,name
    for name,h in m['inputs_sha256'].items():
        snapshot=out/'logs/input_snapshots'/name
        assert sha(snapshot if snapshot.exists() else root/name)==h,name
    assert m['primary_model_ids']=={'A':'A_Linear_Regression_F7_0','B':'B_LDA_F7_0'}
    assert m['fit_after_Test_unlock']==0 and not m['hyperparameter_search_performed'] and not m['Test_reselection']
    assert all(t['num_threads']==1 for t in m['threadpools'])
    event=json.loads((out/'logs/Test_unlock_event.json').read_text())
    fits=json.loads((out/'logs/final_fit_scope_audit.json').read_text())
    assert len(fits)==136 and all(f['fit_finished_utc']<=event['time_utc'] for f in fits)
    for f in fits:
        for role in f['roles']:assert set(role.get('years',[]))<={2022,2023,2024}
        if 'SVM' in f['candidate_id']:
            assert f['roles'][0]['years']==[2022,2023] and f['roles'][1]['years']==[2024]
    for f,h in event['model_sha256_before_Test'].items():assert sha(out/f)==h
    read=json.loads((out/'logs/project_read_audit.json').read_text())
    testreads=[r for r in read if 'test_features.csv' in r['path'] or 'test_labels.csv' in r['path']]
    assert len(testreads)>0 and all(r['test_unlocked'] for r in testreads)
    registry=csv(out/'frozen_evaluation_registry.csv');assert len(registry)==132
    recalculated=0;preds={};allres=[]
    for ex,label,n in [('A','regression',30),('B','classification',1230)]:
        results=csv(out/f'final_{label}_results.csv');pred=csv(out/f'{label}_test_predictions.csv');allres.append(results)
        assert results.candidate_id.is_unique and set(results.candidate_id)==set(registry[registry.experiment==ex].candidate_id)
        assert not pred[['candidate_id','row_id']].duplicated().any() and set(pred.target_season)=={'2024-25'}
        for cid,g in pred.groupby('candidate_id',sort=False):
            assert len(g)==n and g.row_id.is_unique
            row=results[results.candidate_id==cid].iloc[0];y=g.actual.to_numpy();p=g.prediction.to_numpy();preds[cid]=g
            if ex=='A':
                expect=dict(MSE=mean_squared_error(y,p),RMSE=np.sqrt(mean_squared_error(y,p)),MAE=mean_absolute_error(y,p),R_squared=r2_score(y,p),Mean_Prediction_Error=np.mean(p-y),outside_0_1=((p<0)|(p>1)).sum())
                np.testing.assert_allclose(g.Residual,y-p,atol=1e-13);np.testing.assert_allclose(g.Absolute_Error,abs(y-p),atol=1e-13)
            else:
                c=(p>=.5).astype(int);np.testing.assert_array_equal(g.predicted_class,c);np.testing.assert_allclose(g.predicted_probability,p)
                tn,fp,fn,tp=confusion_matrix(y,c,labels=[0,1]).ravel()
                expect=dict(Log_Loss=log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1]),ROC_AUC=roc_auc_score(y,p),Brier_Score=brier_score_loss(y,p),Accuracy=(y==c).mean(),
                            Precision=precision_score(y,c,zero_division=0),Recall=recall_score(y,c,zero_division=0),F1_score=f1_score(y,c,zero_division=0),Specificity=tn/(tn+fp),TN=tn,FP=fp,FN=fn,TP=tp)
            for key,val in expect.items():np.testing.assert_allclose(row['test_'+key],val,atol=1e-12,rtol=1e-10,err_msg=cid+key);recalculated+=1
    scores=pd.concat(allres,ignore_index=True)
    for r in registry.itertuples():
        found=scores[scores.candidate_id==r.candidate_id].iloc[0]
        assert found.hyperparameters==r.hyperparameters and found.primary_selected==r.primary_selected and found.family_representative==r.family_representative
    paired=csv(out/'baseline_comparison.csv')
    for r in paired.itertuples():
        a,b=preds[r.candidate_id],preds[r.reference_id]
        assert a.row_id.tolist()==b.row_id.tolist()
        if r.experiment=='A':d=(a.prediction.to_numpy()-a.actual.to_numpy())**2-(b.prediction.to_numpy()-b.actual.to_numpy())**2
        else:
            y=a.actual.to_numpy();p=np.clip(a.prediction.to_numpy(),1e-15,1-1e-15);q=np.clip(b.prediction.to_numpy(),1e-15,1-1e-15)
            d=-(y*np.log(p)+(1-y)*np.log1p(-p))+(y*np.log(q)+(1-y)*np.log1p(-q))
        np.testing.assert_allclose(np.mean(d),r.mean_paired_loss_difference,atol=1e-12)
    # Independent Test standings consistency and outcome-prefix recomputation.
    a=preds['A_Linear_Regression_F7_0'];b=preds['B_LDA_F7_0'];states={};xsrc=csv(root/'results/prediction_stage1_20261206_v2/splits/B/test_features.csv')
    assert b.row_id.tolist()==xsrc.row_id.tolist()
    for team in a.itertuples():
        h=b.home_team_id==team.team_id;w=b.away_team_id==team.team_id
        assert int(h.sum()+w.sum())==82
        np.testing.assert_allclose((b.actual[h].sum()+(1-b.actual[w]).sum())/82,team.actual,atol=1e-13)
    audit=csv(out/'logs/Test_pregame_prefix_audit.csv');assert len(audit)==2460 and audit.strict_prefix_pass.all()
    order=xsrc.assign(actual=b.actual.to_numpy()).sort_values(['game_date','game_id'])
    for r in order.itertuples():
        for side in ('home','away'):
            team=getattr(r,side+'_team_id');s=states.get(team,[])
            for k,col in [(None,'pregame_cumulative_wp'),(5,'pregame_recent5_wp'),(10,'pregame_recent10_wp')]:
                v=np.mean([z[1] for z in (s if k is None else s[-k:])]) if s else np.nan
                np.testing.assert_allclose(getattr(r,side+'_'+col),v,equal_nan=True,atol=1e-13)
            if s:assert s[-1][0]<r.game_date
        states.setdefault(r.home_team_id,[]).append((r.game_date,r.actual));states.setdefault(r.away_team_id,[]).append((r.game_date,1-r.actual))
    replay='not requested'
    if args.replay_id:
        other=root/'results'/args.replay_id
        for name in ['final_regression_results.csv','final_classification_results.csv','regression_test_predictions.csv','classification_test_predictions.csv','final_feature_set_comparison.csv','baseline_comparison.csv','sensitivity_results.csv']:
            pd.testing.assert_frame_equal(csv(out/name),csv(other/name),check_exact=False,atol=1e-12,rtol=1e-12)
        replay='fixed specifications: all final metrics, Test predictions, feature effects, paired summaries and sensitivities match'
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(root),'-p','test_prediction_phase3.py','-v'],capture_output=True,text=True)
    assert tests.returncode==0,tests.stderr
    report=dict(status='passed',output_hashes=len(m['outputs_sha256']),prior_and_input_hashes=len(m['inputs_sha256']),final_metric_values_independently_recalculated=recalculated,configurations=132,Test_history_side_rows=2460,
                fits_before_Test=136,fit_after_Test=0,primary_models_unchanged=True,replay=replay,tests=tests.stderr)
    (check/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (check/'README.md').write_text('# Phase 3 Independent Validation\n\nVerified output/input SHA-256, unchanged Phase 2 specifications, no fits after Test unlock, all final Test metrics and paired summaries, 30-team standings and strict outcome-prefix histories. No new model selection. Tests use synthetic data.\n\nReproduce with a new check ID:\n\n```powershell\n.\\.venv-nba\\Scripts\\python.exe -B nba_payroll_roster_project\\validate_prediction_phase3.py --run-id '+args.run_id+' --check-id NEW_UNIQUE_CHECK_ID\n```\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='tests'},indent=2))


if __name__=='__main__':main()
