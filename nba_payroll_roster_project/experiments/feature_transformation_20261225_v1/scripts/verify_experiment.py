"""Independent numerical and preservation checks. Never trains estimators."""
from pathlib import Path
import os,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score,log_loss,accuracy_score,roc_auc_score,brier_score_loss,confusion_matrix,precision_score,recall_score,f1_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    d=pd.read_csv(ROOT/'results/all_selected_train_validation_test_results.csv',float_precision='round_trip')
    predictions=pd.read_csv(ROOT/'results/test_predictions_local_only.csv',float_precision='round_trip',dtype={'row_id':str})
    errors=[];metric_count=0
    for key,g in predictions.groupby(['stage','task','model','transformation'],sort=False):
        stage,task,name,kind=key;assert g.row_id.is_unique
        row=d[d.stage.eq(stage)&d.task.eq(task)&d.model.eq(name)&d.transformation.eq(kind)].iloc[0]
        assert len(g)==(30 if task=='A' else 1230)
        y=g.actual.to_numpy();p=g.prediction.to_numpy();assert np.isfinite(p).all()
        if task=='A':metrics={'RMSE':np.sqrt(mean_squared_error(y,p)),'MAE':mean_absolute_error(y,p),'R_squared':r2_score(y,p)}
        else:
            c=p>=.5;tn,fp,fn,tp=confusion_matrix(y,c,labels=[0,1]).ravel()
            metrics={'Log_Loss':log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1]),'Accuracy':accuracy_score(y,c),'ROC_AUC':roc_auc_score(y,p),'Brier_Score':brier_score_loss(y,p),'Precision':precision_score(y,c,zero_division=0),'Recall':recall_score(y,c,zero_division=0),'F1_score':f1_score(y,c,zero_division=0),'Specificity':tn/(tn+fp)}
        for metric,v in metrics.items():
            error=abs(row['test_'+metric]-v);assert error<1e-10,(key,metric,error);metric_count+=1
    for name in ['t0_initial_reproduction.csv','t0_final_reproduction.csv']:
        proof=pd.read_csv(ROOT/'results'/name);assert proof.passed.all()
    grid=pd.read_csv(ROOT/'results/tuned_hyperparameters/all_candidate_train_validation_results.csv')
    for (_,model),g in grid.groupby(['task','model']):
        sizes=g.groupby('transformation').size();assert len(sizes)==6 and sizes.nunique()==1
        hp=g.groupby('transformation').hyperparameters.apply(lambda s:set(s))
        assert all(v==hp.iloc[0] for v in hp)
    choices=json.loads((ROOT/'configs/validation_choices_frozen.json').read_text(encoding='utf8'))
    assert choices['Test_features_labels_read'] is False
    completion=json.loads((ROOT/'configs/development_refit_completed_before_test.json').read_text(encoding='utf8'))
    assert completion['all_refits_completed_before_test'] and not completion['test_unlocked']
    assert sha(ROOT/'configs/validation_choices_frozen.json')==completion['validation_freeze_sha256']
    roles=json.loads((ROOT/'logs/model_fit_roles.json').read_text(encoding='utf8'))
    for r in roles:
        if 'SVM' not in r['model']:continue
        years={a['role']:set(a['years']) for a in r['roles']}
        assert years['base_model_and_preprocessing'].isdisjoint(years['sigmoid_calibration_only'])
        assert max(years['base_model_and_preprocessing'])<min(years['sigmoid_calibration_only'])
        assert 2025 not in years['base_model_and_preprocessing']|years['sigmoid_calibration_only']
    snapshot=json.loads((ROOT/'logs/preservation_snapshot.json').read_text(encoding='utf8'))
    for name,h in snapshot['protected_files'].items():assert sha(REPO/name)==h,name
    assert sha(REPO/'.git/index')==snapshot['index_sha256']
    manifest=json.loads((ROOT/'experiment_manifest.json').read_text(encoding='utf8'))
    for name,h in manifest['output_sha256'].items():assert sha(ROOT/name)==h,name
    result=dict(status='PASS',selected_result_rows=len(d),test_prediction_groups_verified=predictions.groupby(['stage','task','model','transformation']).ngroups,independently_recomputed_test_metric_cells=metric_count,equal_tuning_budget_and_grids=True,chronological_svm_calibration=True,test_configuration_freeze_verified=True,old_artifacts_preserved=len(snapshot['protected_files']),git_index_preserved=True,failures_retained=int((~d.status.eq('ok')).sum()))
    output=ROOT/'logs/independent_verification.json'
    with output.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    with threadpool_limits(1):verify()
