import unittest
import numpy as np
import pandas as pd
from features import FeatureDefinition,TrainingColumnFilter,SYMBOLS,BINARY

class DefinitionTests(unittest.TestCase):
    def setUp(self):
        self.a=pd.DataFrame({v:[.2+i*.1,.3+i*.1] for i,v in enumerate(SYMBOLS.values())})
        self.af=list(SYMBOLS.values());self.b=pd.DataFrame()
        for name in self.af:
            self.b['home_'+name]=self.a[name]+.2;self.b['away_'+name]=self.a[name]
            self.b[name+'_difference']=self.b['home_'+name]-self.b['away_'+name]
        for c in BINARY:self.b[c]=[0,1]
        self.bf=[c+'_difference' for c in self.af]+BINARY
    def build(self,task,kind,x):return FeatureDefinition(task,kind,self.af if task=='A' else self.bf,[]).fit_transform(x)
    def test_team_square_not_square_difference(self):
        d=self.build('B','T2',self.b)
        expected=self.b.home_lag_payroll_ratio**2-self.b.away_lag_payroll_ratio**2
        np.testing.assert_allclose(d.PR_squared,expected)
        self.assertFalse(np.allclose(d.PR_squared,self.b.lag_payroll_ratio_difference**2))
    def test_team_log_and_interaction(self):
        log=self.build('B','T1',self.b);d=self.build('B','T3',self.b)
        np.testing.assert_allclose(log.log_PR,np.log(self.b.home_lag_payroll_ratio)-np.log(self.b.away_lag_payroll_ratio))
        np.testing.assert_allclose(d.PR_times_RC_G,self.b.home_lag_payroll_ratio*self.b.home_lag_guard_roster_proportion-self.b.away_lag_payroll_ratio*self.b.away_lag_guard_roster_proportion)
    def test_positive_log_domain(self):
        x=self.a.copy();x.loc[0,'lag_payroll_ratio']=0
        with self.assertRaises(ValueError):self.build('A','T1',x)
    def test_T4_excludes_log_and_polynomial_count(self):
        self.assertNotIn('log_PR',self.build('A','T4',self.a))
        self.assertEqual(self.build('A','T5',self.a).shape[1],27)
        b=self.build('B','T5',self.b)
        for c in b:
            if c.startswith('poly__'):self.assertFalse(any(k in c for k in BINARY))
    def test_column_selection_uses_training_only(self):
        x=pd.DataFrame({'original':[1.,2.],'constant':[1.,1.],'duplicate':[1.,2.]})
        f=TrainingColumnFilter(['original']).fit(x)
        self.assertEqual(f.kept_,['original'])
        y=pd.DataFrame({'original':[3.,4.],'constant':[8.,9.],'duplicate':[5.,6.]})
        self.assertEqual(f.transform(y).columns.tolist(),['original'])
    def test_home_away_swap_antisymmetry(self):
        x=self.b.copy()
        for key in self.af:
            x['home_'+key]=self.b['away_'+key];x['away_'+key]=self.b['home_'+key];x[key+'_difference']=-self.b[key+'_difference']
        for t in ['T1','T2','T3','T4']:
            a=self.build('B',t,self.b);b=self.build('B',t,x)
            for c in a.columns[len(self.bf):]:np.testing.assert_allclose(a[c],-b[c])

if __name__=='__main__':unittest.main(verbosity=2)
