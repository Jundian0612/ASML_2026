"""Deterministic definitions; learned column filtering is fit-pool-only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.preprocessing import PolynomialFeatures
from sklearn.utils.validation import check_is_fitted

SYMBOLS={'WP':'lag_winning_percentage','PR':'lag_payroll_ratio','RC_G':'lag_guard_roster_proportion','RC_F':'lag_forward_roster_proportion','SS_G':'lag_guard_salary_share','SS_F':'lag_forward_salary_share'}
SQUARES=['PR','RC_G','RC_F','SS_G','SS_F']
PAIRS=[('PR','RC_G'),('PR','RC_F'),('RC_G','RC_F'),('PR','SS_G'),('PR','SS_F'),('SS_G','SS_F'),('RC_G','SS_G'),('RC_F','SS_F')]
BINARY=['home_no_current_season_history','away_no_current_season_history']

class FeatureDefinition(BaseEstimator,TransformerMixin):
    def __init__(self,task='A',transformation='T0',base_features=None,f0_features=None):
        self.task=task;self.transformation=transformation;self.base_features=base_features;self.f0_features=f0_features
    def fit(self,X,y=None):
        self.feature_names_out_=list(self.transform(X).columns);return self
    def transform(self,X):
        kind=self.transformation
        if kind=='H0':base=list(self.f0_features)
        elif kind=='H1':base=list(self.f0_features)
        else:base=list(self.base_features)
        z=X[base].astype(float).copy()
        # H2/H3/H4 reuse T0/T2/T3; H5/H6/H7 add an explicitly matched history block.
        mapped={'H0':'T0','H1':'T0','H2':'T0','H3':'T2','H4':'T3','H5':'T0','H6':'T2','H7':'T3'}.get(kind,kind)
        def side_values(symbol,side=None):
            name=SYMBOLS.get(symbol,symbol)
            return X[(side+'_' if side else '')+name].astype(float)
        def team_transform(name,fn):
            if self.task=='A':z[name]=fn(None)
            else:z[name]=fn('home')-fn('away')
        if mapped=='T1':
            for side in ([None] if self.task=='A' else ['home','away']):
                raw=side_values('PR',side)
                if raw.isna().any() or (raw<=0).any():raise ValueError('log(PR) requires observed PR>0; no arbitrary constant')
            team_transform('log_PR',lambda side:np.log(side_values('PR',side)))
        if mapped in ['T2','T4']:
            for symbol in SQUARES:team_transform(symbol+'_squared',lambda side,s=symbol:side_values(s,side)**2)
        if mapped in ['T3','T4']:
            for left,right in PAIRS:team_transform(left+'_times_'+right,lambda side,a=left,b=right:side_values(a,side)*side_values(b,side))
        if mapped=='T5':
            continuous=[c for c in base if c not in BINARY]
            # degree2 powers/names are structural; fitting this object uses no data statistics.
            poly=PolynomialFeatures(degree=2,include_bias=False).fit(np.zeros((1,len(continuous))))
            for powers,name in zip(poly.powers_,poly.get_feature_names_out(continuous)):
                if powers.sum()!=2:continue
                cols=np.flatnonzero(powers)
                value=np.ones(len(X))
                for i in cols:value=value*X[continuous[i]].to_numpy(float)**powers[i]
                z['poly__'+name]=value
        if kind in ['H1','H5','H6','H7']:
            history=['lag_winning_percentage'] if self.task=='A' else ['lag_winning_percentage','pregame_cumulative_wp','pregame_recent5_wp','pregame_recent10_wp']
            for h in history:team_transform('history_square__'+h,lambda side,s=h:side_values(s,side)**2)
        return z
    def get_feature_names_out(self,input_features=None):
        check_is_fitted(self,'feature_names_out_');return np.array(self.feature_names_out_,dtype=object)

class TrainingColumnFilter(BaseEstimator,TransformerMixin):
    """Remove exact duplicate/constant NEW columns; never choose using y/holdout."""
    def __init__(self,protected_features=None):self.protected_features=protected_features
    def fit(self,X,y=None):
        self.input_columns_=list(X.columns);self.kept_=[];self.removed_=[]
        protected=set(self.protected_features or [])
        for c in X:
            a=X[c].to_numpy(float);finite=a[np.isfinite(a)]
            if c not in protected and (len(finite)==0 or np.unique(finite).size<=1):
                self.removed_.append({'feature':c,'reason':'constant_or_all_missing_on_fit_pool'});continue
            duplicate=next((k for k in self.kept_ if np.array_equal(a,X[k].to_numpy(float),equal_nan=True)),None)
            if c not in protected and duplicate is not None:
                self.removed_.append({'feature':c,'reason':'exact_duplicate_on_fit_pool','duplicate_of':duplicate});continue
            self.kept_.append(c)
        return self
    def transform(self,X):
        check_is_fitted(self,'kept_');return X[self.kept_].copy()
    def get_feature_names_out(self,input_features=None):return np.array(self.kept_,dtype=object)
