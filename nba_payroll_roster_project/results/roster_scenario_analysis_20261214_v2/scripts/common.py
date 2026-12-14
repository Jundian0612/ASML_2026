from pathlib import Path
import os,json,hashlib
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('NBA_SCENARIO_OUTPUT',str(BASE))).resolve()
S1=ROOT/'results/prediction_stage1_20261206_v2'
S2=ROOT/'results/prediction_phase2_20261206_v3'
S3=ROOT/'results/prediction_phase3_20261207_v2'
E2=ROOT/'results/extension_completion_20261212_v2'
SEED=42
RC=['lag_guard_roster_proportion','lag_forward_roster_proportion','lag_center_roster_proportion']
MINUTE=['lag_guard_minute_share','lag_forward_minute_share','lag_center_minute_share']
SCENARIOS=[('A','Balanced',6,6,3),('B','Guard-heavy',8,4,3),('C','Forward-heavy',4,8,3),('D','More Centers',6,4,5),('E','Fractional G/F',6.5,5.5,3),('F','Fractional F/G',5.5,6.5,3)]
MAIN_A=['Linear Regression','Random Forest Regressor','XGBoost Regressor']
MAIN_B=['Logistic Regression','LDA','Random Forest Classifier','XGBoost Classifier']
PATHS={'Forward to Guard':np.array([1.,-1.,0.]),'Center to Guard':np.array([1.,0.,-1.]),'Center to Forward':np.array([0.,1.,-1.])}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,float_precision='round_trip',dtype={'game_id':str,'row_id':str,'team_id':str,'home_team_id':str,'away_team_id':str})
def dump(name,value):
    f=OUT/name;f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x',encoding='utf8') as h:json.dump(value,h,ensure_ascii=False,indent=2,default=str)
def save(name,df):
    f=OUT/name;f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x',encoding='utf8',newline='') as h:df.to_csv(h,index=False)
def markdown(name,s):
    f=OUT/name;f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x',encoding='utf8') as h:h.write(s.rstrip()+'\n')
def table(df):
    x=df.copy().fillna('NA')
    def val(v):return f'{v:.6f}' if isinstance(v,float) else str(v).replace('|','/')
    return '| '+' | '.join(x.columns)+' |\n|'+'|'.join(['---']*len(x.columns))+'|\n'+'\n'.join('| '+' | '.join(val(v) for v in row)+' |' for row in x.itertuples(index=False,name=None))+'\n'
def load_development(task):
    data=[]
    manifest=json.loads((S1/'manifest.json').read_text(encoding='utf8'))['outputs_sha256'];manifest={k.replace('\\','/'):v for k,v in manifest.items()}
    for split in ['train','validation']:
        xf=f'splits/{task}/{split}_features.csv';yf=f'splits/{task}/{split}_labels.csv'
        assert sha(S1/xf)==manifest[xf] and sha(S1/yf)==manifest[yf]
        x,y=read(S1/xf),read(S1/yf);assert x.row_id.tolist()==y.row_id.tolist();x['target']=y.iloc[:,-1].to_numpy();data.append(x)
    d=pd.concat(data,ignore_index=True);assert len(d)==(90 if task=='A' else 3690)
    assert set(d.target_season_end_year)=={2022,2023,2024}
    assert (d.feature_season_end_year==d.target_season_end_year-1).all()
    return d
def base_pipeline(est):
    from sklearn.calibration import CalibratedClassifierCV
    return est.estimator.estimator if isinstance(est,CalibratedClassifierCV) else est
def predict(record,x):
    if record['task']=='A':return np.asarray(record['estimator'].predict(x[record['features']]),float)
    return np.asarray(record['estimator'].predict_proba(x[record['features']])[:,1],float)
def grid():
    compositions={}
    for n,label in [(50,'simplex_2pct'),(15,'integer_15'),(30,'fractional_halfslot_15')]:
        for g in range(n+1):
            for f in range(n-g+1):
                q=(g/n,f/n,(n-g-f)/n);key=tuple(round(v,12) for v in q)
                compositions.setdefault(key,{'g':q[0],'f':q[1],'c':q[2],'grid_types':[]})['grid_types'].append(label)
    d=pd.DataFrame(list(compositions.values()));d['grid_types']=d.grid_types.map(';'.join);d['grid_id']=['q'+str(i).zfill(4) for i in range(len(d))]
    assert np.allclose(d[['g','f','c']].sum(axis=1),1) and (d[['g','f','c']]>=0).all().all()
    return d
class Support:
    """Development-only diagnostic; distinct from saved model preprocessing."""
    def __init__(self,q,x):
        self.columns=list(x.columns) if hasattr(x,'columns') else None
        q=np.asarray(q,float);x=np.asarray(x,float)
        self.minimum=q.min(axis=0);self.maximum=q.max(axis=0);self.q=q
        self.hull=Delaunay(np.unique(q[:,:2],axis=0))
        # Exact repeated annual compositions are not distinct support locations.
        # Rounding at 12 decimals only absorbs CSV round-trip arithmetic noise.
        uq=np.unique(np.round(q[:,:2],12),axis=0)
        self.comp_scaler=StandardScaler().fit(uq);cq=self.comp_scaler.transform(uq)
        self.comp_nn=NearestNeighbors(n_neighbors=2,n_jobs=1).fit(cq)
        self.comp_limit=float(np.quantile(self.comp_nn.kneighbors(cq)[0][:,1],.95))
        self.median=np.nanmedian(x,axis=0);xx=np.where(np.isnan(x),self.median,x)
        xx=np.unique(np.round(xx,12),axis=0)
        self.joint_scaler=StandardScaler().fit(xx);xx=self.joint_scaler.transform(xx)
        self.joint_nn=NearestNeighbors(n_neighbors=2,n_jobs=1).fit(xx)
        self.joint_limit=float(np.quantile(self.joint_nn.kneighbors(xx)[0][:,1],.95))
    def evaluate(self,q,x):
        q=np.asarray(q,float);x=np.asarray(x,float)
        valid=(q>=-1e-12).all(axis=1)&(q<=1+1e-12).all(axis=1)&np.isclose(q.sum(axis=1),1,atol=1e-10)
        ranges=((q>=self.minimum-1e-12)&(q<=self.maximum+1e-12)).all(axis=1)
        hull=self.hull.find_simplex(q[:,:2],tol=1e-10)>=0
        cd=self.comp_nn.kneighbors(self.comp_scaler.transform(q[:,:2]),n_neighbors=1)[0][:,0]
        xx=np.where(np.isnan(x),self.median,x);jd=self.joint_nn.kneighbors(self.joint_scaler.transform(xx),n_neighbors=1)[0][:,0]
        near=cd<=self.comp_limit+1e-10;joint=jd<=self.joint_limit+1e-10
        return pd.DataFrame(dict(simplex_valid=valid,within_observed_ranges=ranges,in_composition_hull=hull,composition_nn_distance=cd,composition_distance_threshold=self.comp_limit,composition_near=near,joint_nn_distance=jd,joint_distance_threshold=self.joint_limit,joint_near=joint,supported=valid&ranges&hull&near&joint))
def medoid_row(d,cols):
    x=d[cols].to_numpy(float);good=np.isfinite(x).all(axis=1);z=StandardScaler().fit_transform(x[good]);distance=np.sum((z-np.median(z,axis=0))**2,axis=1)
    candidates=d.loc[good].copy();candidates['_distance']=distance
    return candidates.sort_values(['_distance','row_id']).iloc[0].drop('_distance').copy()
def scenario_features(row,q,cols,task='A',minutes=False):
    q=np.asarray(q,float);x=pd.DataFrame([row.to_dict()]*len(q))
    if minutes:
        if task=='A':u=float(row.lag_unknown_position_minute_share);raw=q*(1-u);x.loc[:,MINUTE]=raw
        else:
            u=float(row.home_lag_unknown_position_minute_share);raw=q*(1-u)
            for j,pos in enumerate(['guard','forward','center']):
                key='lag_'+pos+'_minute_share';x['home_'+key]=raw[:,j];x[key+'_difference']=raw[:,j]-float(row['away_'+key])
    elif task=='A':x.loc[:,RC]=q
    else:
        for j,key in enumerate(RC):x['home_'+key]=q[:,j];x[key+'_difference']=q[:,j]-float(row['away_'+key])
    return x
