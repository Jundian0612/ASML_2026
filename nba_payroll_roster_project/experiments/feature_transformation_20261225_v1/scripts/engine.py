"""Original estimators, split/calibration and metrics with new feature pipelines."""
from pathlib import Path
import sys,json,time,warnings,importlib.util
from features import *
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

NBA=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('original_nba_phase2',NBA/'run_prediction_phase2.py')
ORIGINAL=importlib.util.module_from_spec(spec);spec.loader.exec_module(ORIGINAL)

def pipeline(task,name,params,kind,frozen):
    p=dict(params);mf=p.pop('max_features',None) if 'Random Forest' in name else None
    est=ORIGINAL.pipeline(task,name,p).named_steps['model']
    if mf is not None:est.set_params(max_features=mf)
    base=frozen['features'][task]['F7'];f0=frozen['features'][task]['F0']
    protected=f0 if kind in ['H0','H1'] else base
    return Pipeline([('definition',FeatureDefinition(task,kind,base,f0)),('columns',TrainingColumnFilter(protected)),('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),('scaler',StandardScaler()),('model',est)])

def qda_gate(pipe,x,y):
    z=pipe[:-1].fit_transform(x,y)
    ok,info=ORIGINAL.qda_gate(z,y)
    return ok,info

def fit(task,name,params,kind,x,y,frozen,final=False):
    start=time.perf_counter();roles=[];pipe=pipeline(task,name,params,kind,frozen);model=None;status='ok';error=''
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            if 'SVM' in name:
                early=x.target_season_end_year.to_numpy()<(2024 if final else 2023);late=~early
                assert early.any() and late.any()
                pipe.fit(x.loc[early],y[early]);model=CalibratedClassifierCV(FrozenEstimator(pipe),method='sigmoid',n_jobs=1)
                model.fit(x.loc[late],y[late])
                roles=[dict(role='base_model_and_preprocessing',n=int(early.sum()),years=sorted(x.loc[early].target_season_end_year.unique().tolist())),dict(role='sigmoid_calibration_only',n=int(late.sum()),years=sorted(x.loc[late].target_season_end_year.unique().tolist()))]
            else:
                if name=='QDA':
                    ok,info=qda_gate(pipe,x,y);roles.append(dict(role='qda_covariance_gate',passed=ok,details=info))
                    if not ok:return None,dict(status='failed_qda_gate',error='Original class-size/rank/condition gate did not pass',warnings=[],roles=roles,seconds=time.perf_counter()-start)
                pipe.fit(x,y);model=pipe
                roles.append(dict(role='model_and_preprocessing',n=len(y),years=sorted(x.target_season_end_year.unique().tolist())))
        except Exception as exc:
            status='failed';error=type(exc).__name__+': '+str(exc)
    messages=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
    return model,dict(status=status,error=error,warnings=messages,roles=roles,seconds=time.perf_counter()-start)

def base(model):return model.estimator.estimator if isinstance(model,CalibratedClassifierCV) else model
def predict(task,model,x):
    return np.asarray(model.predict(x) if task=='A' else model.predict_proba(x)[:,1],dtype=np.float64)
def metrics(task,y,p):return ORIGINAL.metrics(task,y,p)
def primary(task):return 'RMSE' if task=='A' else 'Log_Loss'

def grids(task,name,frozen_params):
    """Identical model-family grids and budgets for each T0..T5, fixed pre-results."""
    p=dict(frozen_params)
    def variants(entries):return [dict(p,**e) for e in entries]
    if name=='Linear Regression':return [p]
    if name=='Ridge Regression':return variants([{'alpha':v} for v in [.1,1.,10.]])
    if name=='Lasso Regression':return variants([{'alpha':v} for v in [.0001,.001,.01]])
    if name=='Logistic Regression':return variants([{'C':v} for v in [.1,1.,10.]])
    if name=='LDA':return variants([{'shrinkage':v} for v in ['auto',.1,.5]])
    if name=='QDA':return variants([{'reg_param':v} for v in [.1,.5,.9]])
    if name=='KNN Regression':return variants([{'n_neighbors':v} for v in [5,10,20]])
    if name=='KNN Classifier':return variants([{'n_neighbors':v} for v in [25,75,150]])
    if name.startswith('CART'):
        return variants([dict(max_depth=d,min_samples_leaf=n) for d,n in ([(2,5),(3,5),(3,10)] if task=='A' else [(2,50),(3,50),(3,100)])])
    if name=='Linear SVM':return variants([{'C':v} for v in [.1,1.,10.]])
    if name=='RBF SVM':return variants([dict(C=.1,gamma='scale'),dict(C=1.,gamma='scale'),dict(C=1.,gamma=.1)])
    if name.startswith('Random Forest'):
        return variants([dict(max_depth=d,min_samples_leaf=n,max_features=m) for d,n,m in ([(2,5,1.),(3,5,.7),(3,10,1.)] if task=='A' else [(3,30,'sqrt'),(5,30,'sqrt'),(5,60,.7)])])
    if name.startswith('XGBoost'):
        return variants([dict(max_depth=d,learning_rate=lr,reg_lambda=lam) for d,lr,lam in ([(1,.03,10),(2,.03,10),(2,.05,20)] if task=='A' else [(1,.03,10),(2,.03,10),(2,.05,20)])])
    raise KeyError(name)

def diagnostics(task,kind,x,y,frozen,scope='train'):
    pipe=pipeline(task,'Linear Regression' if task=='A' else 'LDA',{} if task=='A' else {'solver':'lsqr','shrinkage':'auto'},kind,frozen)
    defined=pipe[0].fit_transform(x,y);z=pipe[:-1].fit_transform(x,y);cols=list(pipe.named_steps['columns'].kept_)
    design=np.column_stack([np.ones(len(z)),z]);rank=int(np.linalg.matrix_rank(design));condition=float(np.linalg.cond(design));cor=pd.DataFrame(z,columns=cols).corr()
    matrix=cor.to_numpy();np.fill_diagonal(matrix,np.nan)
    vif=[]
    for j,c in enumerate(cols):
        target=z[:,j];other=np.delete(z,j,axis=1);d=np.column_stack([np.ones(len(other)),other]);res=target-d@np.linalg.lstsq(d,target,rcond=None)[0];den=np.sum((target-target.mean())**2)
        value=den/np.sum(res**2) if den>0 and np.sum(res**2)>1e-24 else np.inf
        vif.append(dict(task=task,transformation=kind,scope=scope,feature=c,VIF=value))
    info=dict(task=task,transformation=kind,scope=scope,n=len(x),defined_features=defined.shape[1],retained_features=z.shape[1],sample_to_feature_ratio=len(x)/z.shape[1],design_rank=rank,design_columns=design.shape[1],rank_deficient=rank<design.shape[1],scaled_design_condition=condition,max_abs_correlation=float(np.nanmax(abs(matrix))) if len(cols)>1 else np.nan,raw_missing_cells=int(defined.isna().sum().sum()),raw_infinite_cells=int(np.isinf(defined.to_numpy()).sum()),post_imputation_missing=int(np.isnan(z).sum()),post_imputation_infinite=int(np.isinf(z).sum()),removed_columns=pipe.named_steps['columns'].removed_)
    return info,pd.DataFrame(vif),cor,cols
