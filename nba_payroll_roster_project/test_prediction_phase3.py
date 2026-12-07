"""Small synthetic refit/temporal policy tests; no real Test inputs."""
import unittest
import numpy as np
import pandas as pd
from run_prediction_phase3 import S1,ROOT,TEST_PATHS,check_access,fit_final,metric,p2


class FinalTests(unittest.TestCase):
    def test_Test_locked_until_all_refits(self):
        for p in TEST_PATHS:
            with self.assertRaises(PermissionError):check_access(p,False)
            check_access(p,True)

    def test_consolidated_or_unrelated_data_denied(self):
        with self.assertRaises(PermissionError):check_access(S1/'prediction_game_level_dataset.csv',True)
        with self.assertRaises(PermissionError):check_access(ROOT/'data/raw/arbitrary.csv',True)

    def test_final_preprocessing_uses_development_not_Test(self):
        x=pd.DataFrame({'a':[1.,2.,np.nan,100.,101.,102.],'target_season_end_year':[2022,2022,2023,2023,2024,2024]})
        row=dict(model='Linear Regression',hyperparameters='{}',candidate_id='synthetic')
        model,audit=fit_final('A',row,['a'],x,np.arange(6.)/6)
        self.assertAlmostEqual(model['imputer'].statistics_[0],100.)
        old=model['scaler'].mean_.copy()
        model.predict(pd.DataFrame({'a':[1e9,np.nan]}))
        np.testing.assert_array_equal(old,model['scaler'].mean_)
        self.assertEqual(audit['roles'][0]['years'],[2022,2023,2024])

    def test_final_fit_rejects_Test_year(self):
        x=pd.DataFrame({'a':[1.,2.],'target_season_end_year':[2024,2025]})
        with self.assertRaises(AssertionError):fit_final('A',dict(model='Linear Regression',hyperparameters='{}'),['a'],x,np.array([.4,.6]))

    def test_SVM_base_two_years_calibration_third_only(self):
        rng=np.random.default_rng(42)
        xx=np.r_[rng.normal(0,1,40),rng.normal(2,1,40),rng.normal(20,1,40)]
        x=pd.DataFrame({'a':xx,'target_season_end_year':[2022]*40+[2023]*40+[2024]*40})
        row=dict(model='Linear SVM',hyperparameters='{"C": 0.1, "kernel": "linear", "probability": false}',candidate_id='synthetic')
        model,audit=fit_final('B',row,['a'],x,np.array([0,1]*60))
        base=model.estimator.estimator
        self.assertAlmostEqual(base['scaler'].mean_[0],xx[:80].mean())
        self.assertEqual(audit['roles'][0]['n'],80);self.assertEqual(audit['roles'][1]['n'],40)
        self.assertEqual(audit['roles'][1]['years'],[2024])

    def test_regression_residual_sign_and_no_clipping(self):
        m=metric('A',np.array([.1,.9]),np.array([-.1,1.3]))
        self.assertEqual(m['outside_0_1'],2)
        self.assertAlmostEqual(m['Mean_Prediction_Error'],.1)

    def test_classification_probability_threshold(self):
        m=metric('B',np.array([0,1,1,0]),np.array([.2,.5,.8,.9]))
        self.assertEqual((m['TN'],m['FP'],m['FN'],m['TP']),(1,1,0,2))


if __name__=='__main__':unittest.main()
