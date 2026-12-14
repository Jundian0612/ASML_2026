"""Scientific protocol regression tests: no data read, fits, or file writes."""
import unittest
import numpy as np
import pandas as pd
from common import Support,scenario_features,grid,RC,MINUTE,PATHS

class ProtocolTests(unittest.TestCase):
    def test_support_locations_not_game_frequency(self):
        q=np.array([[.3,.5,.2],[.4,.4,.2],[.5,.35,.15],[.4,.35,.25]])
        x=pd.DataFrame(q[:,:2],columns=['g','f'])
        a=Support(q,x)
        repeated=np.repeat(q,40,axis=0)
        b=Support(repeated,pd.DataFrame(repeated[:,:2],columns=x.columns))
        self.assertGreater(b.comp_limit,0)
        np.testing.assert_allclose(a.comp_limit,b.comp_limit)
        np.testing.assert_allclose(a.joint_limit,b.joint_limit)
        np.testing.assert_array_equal(a.evaluate(q,x).supported,b.evaluate(q,x).supported)

    def test_full_feature_support_not_hull_alone(self):
        q=np.array([[.3,.5,.2],[.4,.4,.2],[.5,.35,.15],[.4,.35,.25]])
        x=np.column_stack([q[:,:2],[0.,1.,2.,3.]])
        support=Support(q,x)
        extreme=x[[1]].copy();extreme[:,-1]=1e6
        d=support.evaluate(q[[1]],extreme).iloc[0]
        self.assertTrue(d.in_composition_hull)
        self.assertFalse(d.supported)

    def test_roster_only_changes_specified_inputs(self):
        row=pd.Series(dict(zip(RC,[.4,.4,.2]))|{'lag_payroll_ratio':1.2,'lag_winning_percentage':.5,'lag_guard_salary_share':.4})
        q=np.array([[.45,.35,.2]])
        result=scenario_features(row,q,[],task='A')
        for name in ['lag_payroll_ratio','lag_winning_percentage','lag_guard_salary_share']:
            self.assertEqual(result.iloc[0][name],row[name])
        np.testing.assert_allclose(result[RC].sum(axis=1),1)

    def test_home_changes_do_not_change_away(self):
        record={}
        for key in RC:
            record['home_'+key]=.4;record['away_'+key]=.3
        row=pd.Series(record);q=np.array([[.45,.35,.2]])
        result=scenario_features(row,q,[],task='B')
        for i,key in enumerate(RC):
            self.assertEqual(result.iloc[0]['away_'+key],.3)
            self.assertAlmostEqual(result.iloc[0][key+'_difference'],q[0,i]-.3)

    def test_minutes_preserve_unknown_denominator(self):
        row=pd.Series(dict(zip(MINUTE,[.36,.36,.18]))|{'lag_unknown_position_minute_share':.1})
        q=np.array([[.5,.3,.2]])
        result=scenario_features(row,q,[],task='A',minutes=True)
        np.testing.assert_allclose(result[MINUTE].to_numpy(),q*.9)
        self.assertAlmostEqual(result[MINUTE].sum(axis=1).iloc[0]+.1,1)

    def test_grids_and_replacement_paths(self):
        g=grid()
        self.assertEqual(len(g),1756)
        self.assertFalse(g.duplicated(['g','f','c']).any())
        np.testing.assert_allclose(g[['g','f','c']].sum(axis=1),1)
        for path in PATHS.values():self.assertEqual(path.sum(),0)

if __name__=='__main__':unittest.main(verbosity=2)
