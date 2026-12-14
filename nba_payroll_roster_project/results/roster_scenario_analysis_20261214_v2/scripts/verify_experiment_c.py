"""Independent scenario checks; never performs a fit or searches parameters."""
from common import *
import joblib
from threadpoolctl import threadpool_limits

def verify_outputs(write=True):
    counts={};g=read(OUT/'ternary_prediction_grid.csv');sc=pd.concat([read(OUT/'regression_scenario_predictions.csv'),read(OUT/'classification_scenario_predictions.csv')],ignore_index=True)
    assert np.isfinite(g.prediction).all() and np.isfinite(sc.prediction).all()
    np.testing.assert_allclose(g[['g','f','c']].sum(axis=1),1,atol=1e-12)
    assert (g[['g','f','c']]>=0).all().all()
    assert g.loc[g.task=='B','prediction'].between(0,1).all()
    assert not g.duplicated(['task','profile_id','model','grid_id']).any()
    for _,d in g.groupby(['task','profile_id']):assert d.groupby('grid_id').supported.nunique().max()==1
    assert set(sc.feature_set)=={'F7'} and len(sc)==854
    assert np.allclose(sc.difference,sc.prediction-sc.reference_prediction)
    assert np.allclose(sc.difference_pp,100*sc.difference)
    analytical=read(OUT/'analytical_pipeline_verification.csv');assert analytical.absolute_error.max()<1e-10
    audits=read(OUT/'model_reuse_audit.csv');assert len(audits)==16 and audits.hash_pass.all() and audits.imputer_scaler_check.all()
    for r in audits.itertuples():assert sha(ROOT/r.source_file)==r.sha256
    # Reference predictions must match direct artifact calls, independent of the
    # scenario-building function and using only saved profile columns.
    profiles=read(OUT/'reference_profiles.csv')
    for r in audits.itertuples():
        bundle=joblib.load(ROOT/r.source_file);p=profiles[(profiles.task==r.task)&(profiles.profile_id=='reference')]
        features=bundle['features'];model=bundle['estimator']
        prob=model.predict(p[features]) if r.task=='A' else model.predict_proba(p[features])[:,1]
        actual=sc[(sc.task==r.task)&(sc.model==r.model)&(sc.profile_id=='reference')&sc.scenario_id.eq('Reference')]
        np.testing.assert_allclose(prob,actual.prediction,rtol=1e-12,atol=1e-12)
    refits=read(OUT/'minute_model_refit_audit.csv');assert len(refits)==2 and not refits.payroll_controlled.any()
    mm=read(OUT/'minutes_conditional_ternary_grid.csv')
    np.testing.assert_allclose(mm.raw_g+mm.raw_f+mm.raw_c+mm.unknown_share,1,atol=1e-12)
    assert mm.groupby('task').unknown_share.nunique().eq(1).all()
    sensitivity=read(OUT/'sensitivity_results.csv')
    assert np.allclose(sensitivity.delta,.05)
    assert sensitivity.groupby(['task','model']).reference_row_id.nunique().eq(90).all()
    ice=read(OUT/'roster_composition_ice_values.csv');valid=ice[ice.simplex_valid]
    assert valid[['g','f','c']].min().min()>=-1e-10
    np.testing.assert_allclose(valid[['g','f','c']].sum(axis=1),1,atol=1e-12)
    assert ice.loc[~ice.simplex_valid,'prediction'].isna().all()
    assert np.allclose(ice[ice.delta.eq(0)].difference_pp,0)
    # Every important figure exists as both300dpi PNG and PDF; detect malformed
    # or accidentally missing outputs without relying on visual attractiveness.
    figs=read(OUT/'figure_index.csv');assert len(figs)>=11
    from PIL import Image
    for r in figs.itertuples():
        for name in [r.png,r.pdf]:assert (OUT/name).is_file() and (OUT/name).stat().st_size>1000
        with Image.open(OUT/r.png) as im:assert min(im.info.get('dpi',(0,0)))>=299
    access=json.loads((OUT/'logs/data_access_audit.json').read_text(encoding='utf8'))
    assert access['test_feature_label_reads']==0
    counts.update(status='PASS',model_artifacts_reused=16,minutes_refits=0,minutes_v1_refits_reused=2,scenario_rows=len(sc),grid_prediction_rows=len(g),ice_rows=len(ice),grid_points_per_profile=int(g.groupby(['task','profile_id','model']).size().iloc[0]),analytical_max_error=float(analytical.absolute_error.max()),figure_pairs=len(figs),test_feature_label_reads=0,hyperparameter_search=False)
    if write:dump('verification_results.json',counts)
    return counts

if __name__=='__main__':
    # Set NBA_SCENARIO_OUTPUT to a completed run for read-only verification. This
    # command refuses to replace an existing verification_results.json.
    with threadpool_limits(1):print(verify_outputs(write=False))
