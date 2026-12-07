"""Leakage and numerical policy tests with small synthetic Training data."""
import unittest
import numpy as np
import pandas as pd
from pathlib import Path
from run_prediction_phase2 import (ROOT,SOURCE,check_read,pipeline,fit_candidate,predict,metrics,qda_gate,choose)


class Phase2Tests(unittest.TestCase):
    def test_testing_features_denied(self):
        for p in [SOURCE/'splits/A/test_features.csv',SOURCE/'sealed_test_labels/B/test_labels.csv',
                  SOURCE/'prediction_game_level_dataset.csv',ROOT/'data/datasets/course_research_20261206_v6/game_level_dataset.csv']:
            with self.assertRaises(PermissionError):check_read(p)

    def test_train_validation_allowed(self):
        check_read(SOURCE/'splits/A/train_features.csv')
        check_read(SOURCE/'splits/B/validation_labels.csv')

    def test_preprocessing_not_refit_by_validation_transform(self):
        train=pd.DataFrame({'x':[1.,3.,np.nan,5.]})
        p=pipeline('A','Linear Regression',{})
        p.fit(train,np.array([.1,.3,.3,.5]))
        before=p['imputer'].statistics_.copy(),p['scaler'].mean_.copy()
        p.predict(pd.DataFrame({'x':[1e8,np.nan]}))
        np.testing.assert_array_equal(before[0],p['imputer'].statistics_)
        np.testing.assert_array_equal(before[1],p['scaler'].mean_)
        self.assertEqual(p['imputer'].statistics_[0],3.)

    def test_regression_not_clipped(self):
        m=metrics('A',np.array([0.,1.]),np.array([-.2,1.3]))
        self.assertEqual(m['outside_0_1'],2)
        self.assertAlmostEqual(m['MSE'],.065)

    def test_probability_and_class_metrics(self):
        m=metrics('B',np.array([0,0,1,1]),np.array([.1,.6,.4,.9]))
        self.assertEqual((m['TN'],m['FP'],m['FN'],m['TP']),(1,1,1,1))
        self.assertEqual(m['Specificity'],.5)
        self.assertAlmostEqual(m['Brier_Score'],.185)

    def test_probability_metric_float32_matches_serialized_double(self):
        p=np.array([.12345678,.3456789,.8765432,.654321],dtype=np.float32)
        y=np.array([0,0,1,1])
        self.assertEqual(metrics('B',y,p)['Log_Loss'],metrics('B',y,p.astype(float))['Log_Loss'])

    def test_qda_rejects_singular_covariance(self):
        z=np.tile(np.arange(20.)[:,None],(1,2))
        self.assertFalse(qda_gate(z,np.array([0]*10+[1]*10))[0])

    def test_svm_preprocessor_early_only(self):
        rng=np.random.default_rng(42)
        xx=np.r_[rng.normal(size=40),rng.normal(20,1,40)]
        x=pd.DataFrame({'x':xx,'target_season_end_year':[2022]*40+[2023]*40})
        y=np.array([0,1]*40)
        fitted,roles,_=fit_candidate('B','Linear SVM',dict(C=.1,kernel='linear',probability=False),['x'],x,y)
        base=fitted.estimator.estimator
        self.assertAlmostEqual(base['scaler'].mean_[0],xx[:40].mean())
        np.testing.assert_allclose(base['scaler'].mean_,base['imputer'].transform(x[['x']].iloc[:40]).mean(axis=0))
        self.assertEqual(roles[0]['years'],[2022]);self.assertEqual(roles[1]['years'],[2023])
        self.assertTrue(((predict('B',fitted,['x'],x)>=0)&(predict('B',fitted,['x'],x)<=1)).all())

    def test_validation_tie_simpler_features(self):
        a=dict(status='ok',model='Ridge Regression',hyperparameters='{"alpha": 1}',n_features=2,candidate_id='a',validation_RMSE=.1)
        b=dict(a,n_features=1,candidate_id='b',validation_RMSE=.1000001)
        self.assertEqual(choose([a,b],'A')['candidate_id'],'b')


if __name__=='__main__':unittest.main()
