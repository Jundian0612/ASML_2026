"""Compute fixed-model scenarios into a unique attempt, then publish locally."""
from pathlib import Path
import os,sys,uuid,json,traceback,shutil,hashlib,platform,importlib.metadata,time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve();ROOT=HERE.parents[3];CODE_RUN=HERE.parents[1]
base=ROOT/'results'/os.environ.get('NBA_SCENARIO_RUN_ID',CODE_RUN.name)
assert base.resolve().is_relative_to((ROOT/'results').resolve())
if (base/'experiment_manifest.json').exists():raise SystemExit('Completed run exists; use a new NBA_SCENARIO_RUN_ID. No overwrite permitted.')
base.mkdir(exist_ok=True);attempt=base/'working_runs'/('attempt_'+uuid.uuid4().hex[:10]);attempt.mkdir(parents=True,exist_ok=False)
os.environ['NBA_SCENARIO_OUTPUT']=str(attempt)
access=set()
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] or 0
        reading=(isinstance(mode,str) and ('r' in mode or '+' in mode)) or (mode is None and not flags&(os.O_WRONLY|os.O_RDWR))
        if reading and p.is_relative_to(ROOT) and not p.is_relative_to(base):
            if p.name in ['test_features.csv','test_labels.csv']:raise PermissionError('Experiment C does not read Test features/labels')
            access.add(p.relative_to(ROOT).as_posix())
sys.addaudithook(audit)

def run():
    started=time.perf_counter()
    assert Path(sys.executable).resolve()==(ROOT.parent/'.venv-nba/Scripts/python.exe').resolve()
    from common import OUT,load_development,save,dump,markdown,sha
    from model_reuse_refit import load_formal_models,add_minutes
    from scenario_analysis import profiles_and_support,run_scenarios
    from ice_analysis import run_ice,minute_grids
    from ternary_plots import make_ternary,make_scenario_bars,FIGURES
    from ice_plots import make_ice_plots
    from research_documentation import write_report
    from verify_experiment_c import verify_outputs
    from threadpoolctl import threadpool_limits,threadpool_info
    import pandas as pd
    with threadpool_limits(1):
        print('1/7 Development-only data and frozen model audit',flush=True)
        dev={task:load_development(task) for task in ['A','B']}
        models,frozen=load_formal_models(dev)
        print('2/7 Reuse two verified v1 minute artifacts; no additional fitting',flush=True)
        enriched,minute_models=add_minutes(dev,frozen)
        print('3/7 Fixed profiles, support and actual scenario/grid predictions',flush=True)
        profiles,support=profiles_and_support(dev,models,minute_models)
        grids,scenarios,ranges,_=run_scenarios(dev,models,profiles,support)
        dump('support_rule_parameters.json',{t:dict(observed_composition_min=support[t].minimum.tolist(),observed_composition_max=support[t].maximum.tolist(),composition_LOO_P95=support[t].comp_limit,joint_LOO_P95=support[t].joint_limit,joint_features=support[t].columns) for t in ['A','B']})
        print('4/7 Composition-preserving ICE and minute comparison',flush=True)
        roster,minute,averages,minute_support,comparison=run_ice(dev,models,support,enriched,minute_models)
        mg=minute_grids(enriched,minute_models,profiles,minute_support)
        print('5/7 Ternary and ICE figures: PNG300dpi + vector PDF',flush=True)
        make_ternary(grids,scenarios,profiles,dev,mg);make_scenario_bars(scenarios);make_ice_plots(roster,minute,averages,profiles,comparison)
        print('6/7 Research report and independent verification',flush=True)
        agreement=pd.read_csv(OUT/'model_agreement.csv')
        findings=write_report(dev,models,minute_models,profiles,scenarios,ranges,agreement,comparison)
        dump('logs/data_access_audit.json',dict(analysis_input_files=sorted(access),test_feature_label_reads=0,policy='Only Training/Validation input rows; integrity hashing of original files occurs in a separate process, not model fitting.'))
        checks=verify_outputs()
        packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','joblib','matplotlib','xgboost','threadpoolctl']}
        actualinputs={n:sha(ROOT/n) for n in sorted(access) if (ROOT/n).is_file()}
        dump('scenario_key_findings.json',findings)
        dump('experiment_manifest.json',dict(run_id=base.name,analysis='Post-test Exploratory Model-based Scenario Analysis',seed=42,cpu_threads=1,python=platform.python_version(),packages=packages,formal_artifacts_reused=16,minutes_refits=0,minutes_v1_refits_reused=2,hyperparameter_search=False,Test_fitted=False,Test_features_labels_read=0,formal_model_selection_changed=False,prediction_clipping=False,original_results_overwritten=False,execution_seconds=time.perf_counter()-started,inputs_sha256=actualinputs,outputs_sha256={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()},threadpools=[dict(internal_api=r['internal_api'],num_threads=r['num_threads']) for r in threadpool_info()]))
        print('7/7 Promote complete local outputs without replacing existing files',flush=True)
        def promote(p,target):
            assert target.resolve().is_relative_to(base.resolve()) and p.resolve().is_relative_to(base.resolve())
            if p.is_dir() and target.is_dir():
                for child in list(p.iterdir()):promote(child,target/child.name)
            else:
                assert not target.exists(),target
                p.rename(target)
        for p in list(attempt.iterdir()):promote(p,base/p.name)
        # A new run copies its own source snapshot; the original run already has
        # the authored code, so it is never overwritten.
        if not (base/'scripts').exists():shutil.copytree(CODE_RUN/'scripts',base/'scripts')
        if not (base/'EXPERIMENT_C_PROTOCOL.md').exists():shutil.copyfile(CODE_RUN/'EXPERIMENT_C_PROTOCOL.md',base/'EXPERIMENT_C_PROTOCOL.md')
        print(json.dumps(checks,indent=2),flush=True)

if __name__=='__main__':
    try:run()
    except Exception:
        (attempt/'FAILED_ATTEMPT.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
