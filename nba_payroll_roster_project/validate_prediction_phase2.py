"""Independent output checks. Never opens Test X/y or original consolidated datasets."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_squared_error,mean_absolute_error,r2_score,log_loss,roc_auc_score,
                            brier_score_loss,confusion_matrix,accuracy_score)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--run-id',required=True)
    args.add_argument('--replay-id')
    args.add_argument('--check-id',required=True)
    a=args.parse_args()
    root=Path(__file__).resolve().parent
    out=root/'results'/a.run_id
    check=root/'results'/a.check_id
    check.mkdir(exist_ok=False)
    m=json.loads((out/'experiment_manifest.json').read_text(encoding='utf-8'))
    for key,value in m['outputs_sha256'].items():assert sha(out/key)==value,key
    for key,value in m['inputs_sha256'].items():
        if key.endswith(('.md','.py')):
            assert sha(out/'logs/input_documents'/key)==value,key
        else:
            assert sha(root/key)==value,key
    audit=json.loads((out/'logs/project_read_audit.json').read_text())
    assert audit['test_feature_label_reads']==0
    assert not any('test_features' in s or 'test_labels' in s or 'prediction_game_level_dataset' in s or 'prediction_team_season_dataset' in s for s in audit['unique_project_reads'])
    assert not m['test_features_read'] and not m['test_labels_read'] and not m['final_refit_performed']
    assert m['cpu_threads']==1 and all(x['num_threads']==1 for x in m['threadpools'])
    results=pd.read_csv(out/'hyperparameter_search_results.csv',float_precision='round_trip')
    pred=pd.read_csv(out/'train_validation_predictions_all_selected_configs.csv',float_precision='round_trip',low_memory=False)
    assert not pred.row_id.str.contains('2024-25').any()
    assert set(pred.target_season)=={'2021-22','2022-23','2023-24'}
    assert set(pred.split)=={'train','validation'}
    assert not pred[['candidate_id','split','row_id']].duplicated().any()
    checks=0
    for (cid,split),g in pred.groupby(['candidate_id','split']):
        row=results[results.candidate_id==cid].iloc[0]
        assert len(g)==({'A':{'train':60,'validation':30},'B':{'train':2460,'validation':1230}}[row.experiment][split])
        y=g.actual.to_numpy();p=g.prediction.to_numpy()
        if row.experiment=='A':
            expected=dict(MSE=mean_squared_error(y,p),RMSE=np.sqrt(mean_squared_error(y,p)),
                          MAE=mean_absolute_error(y,p),R_squared=r2_score(y,p),outside_0_1=((p<0)|(p>1)).sum())
        else:
            c=(p>=.5).astype(int)
            np.testing.assert_array_equal(c,g.predicted_class.astype(int))
            np.testing.assert_allclose(p,g.predicted_probability,atol=1e-14)
            tn,fp,fn,tp=confusion_matrix(y,c,labels=[0,1]).ravel()
            expected=dict(Log_Loss=log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1]),ROC_AUC=roc_auc_score(y,p),
                          Brier_Score=brier_score_loss(y,p),Accuracy=accuracy_score(y,c),TN=tn,FP=fp,FN=fn,TP=tp,
                          Specificity=tn/(tn+fp),Precision=tp/(tp+fp) if tp+fp else 0,
                          Recall=tp/(tp+fn) if tp+fn else 0,F1_score=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        for k,v in expected.items():
            np.testing.assert_allclose(v,row[f'{split}_{k}'],atol=1e-12,rtol=1e-10,err_msg=f'{cid} {split} {k}')
            checks+=1
    fits=json.loads((out/'logs/fit_scope_audit.json').read_text())
    for f in fits:
        for role in f['roles']:
            assert set(role.get('years',[]))<={2022,2023}
        if 'SVM' in f['candidate_id']:
            assert f['roles'][0]['years']==[2022] and f['roles'][1]['years']==[2023]
    frozen=json.loads((out/'selected_models.json').read_text())
    for ex,wins in frozen['winners'].items():
        rows=results[(results.experiment==ex)&(results.status=='ok')]
        key='validation_RMSE' if ex=='A' else 'validation_Log_Loss'
        assert wins['overall'][key]<=rows[key].min()+1e-6
    replay='not_requested'
    if a.replay_id:
        other=root/'results'/a.replay_id
        rr=pd.read_csv(other/'hyperparameter_search_results.csv',float_precision='round_trip')
        columns=[c for c in results if c!='execution_seconds']
        pd.testing.assert_frame_equal(results[columns],rr[columns],check_exact=False,atol=1e-12,rtol=1e-12)
        def no_timing(x):
            if isinstance(x,dict):return {k:no_timing(v) for k,v in x.items() if k!='execution_seconds'}
            if isinstance(x,list):return [no_timing(v) for v in x]
            return x
        assert no_timing(frozen)==no_timing(json.loads((other/'selected_models.json').read_text(encoding='utf-8')))
        pd.testing.assert_frame_equal(pred,pd.read_csv(other/'train_validation_predictions_all_selected_configs.csv',float_precision='round_trip',low_memory=False),check_exact=False,atol=1e-12,rtol=1e-12)
        replay='all candidate metrics, selected configuration JSON and Train/Validation predictions match; timings excluded'
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(root),'-p','test_prediction_phase2.py','-v'],capture_output=True,text=True)
    assert tests.returncode==0,tests.stderr
    report=dict(status='passed',run_id=a.run_id,outputs_sha256_checked=len(m['outputs_sha256']),metric_values_recalculated=checks,
                candidate_count=len(results),prediction_rows=len(pred),test_accessed=False,final_refit=False,replay=replay,
                temporal_preprocessing_tests=tests.stderr,cpu_threads=1)
    (check/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (check/'README.md').write_text('# Phase 2 Independent Checks\n\nAll saved metrics recalculated from Train/Validation predictions for selected model×feature configurations; every output hash and input snapshot checked. No Test inputs. SVM fit scopes and CPU pools checked. Optional replay compares all candidate scores and frozen selections, excluding timing.\n\nReproduce with a new check ID:\n\n```powershell\n.\\.venv-nba\\Scripts\\python.exe -B nba_payroll_roster_project\\validate_prediction_phase2.py --run-id '+a.run_id+' --check-id NEW_UNIQUE_CHECK_ID\n```\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='temporal_preprocessing_tests'},indent=2))


if __name__=='__main__':main()
