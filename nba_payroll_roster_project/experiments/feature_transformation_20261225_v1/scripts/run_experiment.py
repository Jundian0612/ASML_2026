"""Single-thread, chronology-preserving feature transformation experiment."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,time,traceback,importlib.metadata,platform
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits,threadpool_info
import joblib
import engine
from features import FeatureDefinition,BINARY

OUT=Path(__file__).resolve().parents[1];NBA=OUT.parents[1];REPO=NBA.parent
S1=NBA/'results/prediction_stage1_20261206_v2';S2=NBA/'results/prediction_phase2_20261206_v3';S3=NBA/'results/prediction_phase3_20261207_v2'
SETS=['T'+str(i) for i in range(6)];READY=False;READS=set();WARNINGS=[];ROLES=[];COUNT=0

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def dump(name,v):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as h:json.dump(clean(v),h,ensure_ascii=False,indent=2,allow_nan=False,default=str)
def save(name,d):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='') as h:d.to_csv(h,index=False)
def checkpoint(name,text):
    print(text,flush=True)
    with (OUT/'logs/progress.txt').open('a',encoding='utf8') as f:f.write(datetime.now(timezone.utc).isoformat()+' '+name+' '+text+'\n')

def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] or 0
    reading=(isinstance(mode,str) and ('r' in mode or '+' in mode)) or (mode is None and not flags&(os.O_WRONLY|os.O_RDWR))
    writing=(isinstance(mode,str) and any(k in mode for k in ['w','a','x','+'])) or bool(flags&(os.O_WRONLY|os.O_RDWR))
    if writing and p.is_relative_to(NBA.resolve()) and not p.is_relative_to(OUT.resolve()):raise PermissionError('Write outside new experiment denied: '+p.relative_to(NBA.resolve()).as_posix())
    if reading and p.is_relative_to(NBA.resolve()):
        if not READY and p.name in ['test_features.csv','test_labels.csv']:raise PermissionError('Test data locked until all validation choices and development fits are frozen')
        if not p.is_relative_to(OUT.resolve()):READS.add(p.relative_to(NBA.resolve()).as_posix())

def load(task,split,roundtrip=False):
    xname=f'splits/{task}/{split}_features.csv';yname=f'sealed_test_labels/{task}/test_labels.csv' if split=='test' else f'splits/{task}/{split}_labels.csv'
    expected=json.loads((S1/'manifest.json').read_text(encoding='utf8'))['outputs_sha256'];expected={k.replace('\\','/'):v for k,v in expected.items()}
    for name in [xname,yname]:assert sha(S1/name)==expected[name],name
    args=dict(dtype={'row_id':str,'game_id':str},float_precision='round_trip' if roundtrip else None)
    x=pd.read_csv(S1/xname,**args);y=pd.read_csv(S1/yname,**args)
    assert x.row_id.tolist()==y.row_id.tolist() and x.row_id.is_unique
    assert len(x)=={'A':{'train':60,'validation':30,'test':30},'B':{'train':2460,'validation':1230,'test':1230}}[task][split]
    assert set(x.target_season_end_year)=={'train':{2022,2023},'validation':{2024},'test':{2025}}[split]
    assert (x.feature_season_end_year==x.target_season_end_year-1).all()
    if task=='B':
        for side in ['home','away']:
            c=x[side+'_history_max_date'];good=c.notna();assert (c[good]<x.loc[good,'game_date']).all()
        for c in x:
            raw=c.removesuffix('_difference')
            if c.endswith('_difference') and 'home_'+raw in x:np.testing.assert_allclose(x[c],x['home_'+raw]-x['away_'+raw],equal_nan=True,atol=1e-13)
    return x,y[engine.ORIGINAL.TARGET[task]].to_numpy()

def params_key(p):return json.dumps(p,sort_keys=True)
def refit_key(r):return (r['task'],r['model'],{'H2':'T0','H3':'T2','H4':'T3'}.get(r['transformation'],r['transformation']),r['hyperparameters'])
def candidate(task,name,kind,params,x,y,v,vy,frozen,stage):
    global COUNT
    COUNT+=1;cid=f'{stage}_{task}_{COUNT:04d}'
    model,info=engine.fit(task,name,params,kind,x,y,frozen)
    row=dict(stage=stage,task=task,model=name,transformation=kind,candidate_id=cid,hyperparameters=params_key(params),train_n=len(x),validation_n=len(v),seed=42,threshold=.5 if task=='B' else None,**{k:info[k] for k in ['status','error','seconds']},warning_count=len(info['warnings']),eligible_for_selection=False)
    for w in info['warnings']:WARNINGS.append(dict(candidate_id=cid,task=task,model=name,transformation=kind,phase='initial_training',**w))
    ROLES.append(dict(candidate_id=cid,task=task,model=name,transformation=kind,phase='initial_training',roles=info['roles']))
    if model is not None:
        try:
            tr=engine.predict(task,model,x);vp=engine.predict(task,model,v)
            row.update({'train_'+k:value for k,value in engine.metrics(task,y,tr).items()});row.update({'validation_'+k:value for k,value in engine.metrics(task,vy,vp).items()})
            bp=engine.base(model);row['n_features']=len(bp.named_steps['columns'].kept_);row['removed_columns']=json.dumps(bp.named_steps['columns'].removed_)
            fitx=x[x.target_season_end_year.eq(2022)] if 'SVM' in name else x
            z=bp[:-1].transform(fitx);design=np.column_stack([np.ones(len(z)),z]);rank=np.linalg.matrix_rank(design)
            row['fit_design_rank']=int(rank);row['fit_design_columns']=int(design.shape[1]);row['fit_condition_number']=float(np.linalg.cond(design))
            unstable=name=='Linear Regression' and (rank<design.shape[1] or row['fit_condition_number']>1e10)
            convergence=any(w['category']=='ConvergenceWarning' for w in info['warnings'])
            row['eligible_for_selection']=not unstable and not convergence
            if unstable:row['status']='unstable_linear_design'
            if convergence:row['status']='nonconverged'
        except Exception as exc:row.update(status='failed_prediction',error=type(exc).__name__+': '+str(exc));model=None
    if COUNT%12==0:checkpoint('training',f'{COUNT} candidate fits evaluated; current {stage}/{task}/{name}/{kind}')
    return row,model

def select(rows,task):
    good=[r for r in rows if r['eligible_for_selection']]
    if not good:return None
    metric='validation_'+engine.primary(task);best=min(r[metric] for r in good);near=[r for r in good if r[metric]<=best+1e-6]
    if task=='B':
        auc=max(r['validation_ROC_AUC'] for r in near);near=[r for r in near if r['validation_ROC_AUC']>=auc-1e-6]
    def order(r):
        p=json.loads(r['hyperparameters']);return (r.get('n_features',999),p.get('max_depth',0),-p.get('alpha',0),p.get('C',0),-p.get('n_neighbors',0),r['transformation'],r['candidate_id'])
    return min(near,key=order)

def t0_validation_check(rows,frozen):
    checks=[]
    for task in ['A','B']:
        orig=pd.read_csv(S2/('regression_train_val_results.csv' if task=='A' else 'classification_train_val_results.csv'),float_precision='round_trip')
        for config in [r for r in frozen['models'][task] if r['feature_set']=='F7']:
            actual=next(r for r in rows if r['task']==task and r['model']==config['model'] and r['transformation']=='T0')
            expected=orig[orig.candidate_id.eq(config['candidate_id'])].iloc[0]
            assert actual['status']=='ok',(task,config['model'],actual)
            for phase in ['train','validation']:
                for metric in (['MSE','RMSE','MAE','R_squared'] if task=='A' else ['Log_Loss','Accuracy','ROC_AUC','Brier_Score','Precision','Recall','Specificity','F1_score']):
                    k=phase+'_'+metric;error=abs(actual[k]-expected[k]);checks.append(dict(task=task,model=config['model'],scope=phase,metric=metric,expected=expected[k],actual=actual[k],absolute_error=error,passed=error<=1e-10))
    save('results/t0_initial_reproduction.csv',pd.DataFrame(checks));assert all(r['passed'] for r in checks),'T0 initial reproduction failed; no transformations may proceed'

def learning_curves(models,rows,data,frozen):
    output=[]
    for task,names in [('A',['Linear Regression','Ridge Regression','Random Forest Regressor','XGBoost Regressor']),('B',['Logistic Regression','LDA'])]:
        x,y=data[task]['train'];v,vy=data[task]['validation']
        for name in names:
            chosen=select([r for r in rows if r['task']==task and r['model']==name],task)
            if chosen is None:continue
            t0=select([r for r in rows if r['task']==task and r['model']==name and r['transformation']=='T0'],task)
            for cfg in {r['transformation']:r for r in [t0,chosen] if r}.values():
                for cutoff in ([2022,2023] if task=='A' else ['2022-01-01','2022-04-15','2023-01-01','2023-04-15']):
                    mask=x.target_season_end_year.le(cutoff) if task=='A' else x.game_date.le(cutoff)
                    px=x[mask];py=y[mask.to_numpy()]
                    model,info=engine.fit(task,name,json.loads(cfg['hyperparameters']),cfg['transformation'],px,py,frozen)
                    r=dict(task=task,model=name,transformation=cfg['transformation'],cutoff=str(cutoff),train_n=len(px),validation_n=len(v),selection_scope='Chosen on same Validation; descriptive learning diagnostic, not independent assessment',**{k:info[k] for k in ['status','error']},warnings=json.dumps(info['warnings']))
                    if model is not None:
                        r['training_loss']=engine.metrics(task,py,engine.predict(task,model,px))[engine.primary(task)]
                        r['validation_loss']=engine.metrics(task,vy,engine.predict(task,model,v))[engine.primary(task)]
                        bp=engine.base(model);z=bp[:-1].transform(px);r['n_features']=z.shape[1];r['rank']=int(np.linalg.matrix_rank(np.column_stack([np.ones(len(z)),z])));r['condition']=float(np.linalg.cond(np.column_stack([np.ones(len(z)),z])))
                    output.append(r)
    save('results/learning_curves.csv',pd.DataFrame(output))

def run():
    global READY
    assert Path(sys.executable).resolve()==(REPO/'.venv-nba/Scripts/python.exe').resolve()
    if (OUT/'logs/run_started.json').exists():raise SystemExit('Run already started; preserve it and use a new version, never overwrite')
    for d in ['configs','logs','figures','results/diagnostics','results/frozen_hyperparameters','results/tuned_hyperparameters','models']:(OUT/d).mkdir(parents=True,exist_ok=True)
    dump('logs/run_started.json',dict(started=datetime.now(timezone.utc).isoformat(),pid=os.getpid()))
    protected=[]
    for folder in ['results/prediction_stage1_20261206_v2','results/prediction_phase2_20261206_v3','results/prediction_phase3_20261207_v2','results/roster_scenario_analysis_20261214_v1','results/roster_scenario_analysis_20261214_v2']:
        protected.extend(p for p in (NBA/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    protected.extend([REPO/'README.md',REPO/'requirements-nba.txt',NBA/'README.md',NBA/'RESEARCH_REPORT.md'])
    protected.extend(NBA.glob('*.py'));protected.extend([NBA/'EXPERIMENT_C_PRESENTATION_HANDOFF.md'])
    index=REPO/'.git/index';index_hash=sha(index)
    dump('logs/preservation_snapshot.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),index_sha256=index_hash,protected_files={p.relative_to(REPO).as_posix():sha(p) for p in protected}))
    frozen=json.loads((S2/'selected_models.json').read_text(encoding='utf8'))
    configs={t:[r for r in frozen['models'][t] if r['feature_set']=='F7'] for t in ['A','B']}
    gridconfig={t:{r['model']:engine.grids(t,r['model'],json.loads(r['hyperparameters'])) for r in configs[t]} for t in ['A','B']}
    dump('configs/predeclared_protocol.json',dict(positioning='Post-test Exploratory Feature Transformation Experiment',sets=SETS,base_features=frozen['features'],frozen_F7=configs,tuning_grids=gridconfig,equal_budget_per_family_per_set=True,test_unlocked=False,seed=42,threads=1,threshold=.5,selection='Validation primary loss; tie within1e-6; B then AUC; fewer features and deterministic regularization/complexity tie-break',pipeline='Deterministic raw transformations -> fit-only exact duplicate/constant NEW column filter -> featurewise median -> StandardScaler -> original estimator',missing='Transform before imputation; raw and derived model feature NA imputed independently using fit pool only; no player salary filled0',T5_B='Polynomial on ten continuous F7 input differences; binary flags retained unchanged; not a team-level transform',control_sets=['H0 F0','H1 F0+team-history squares','H2 F7','H3 F7+T2','H4 F7+T3','H5 F7+history squares','H6 F7+history squares+T2','H7 F7+history squares+T3'],learning='Chronological prefixes; A whole target seasons2021-22 and2022-23 only; B fixed calendar cutoffs; same2023-24 validation; no Test learning curves',condition_gate='OLS not eligible if design rank deficient or standardized condition>1e10; any ConvergenceWarning not eligible; original QDA covariance gate retained',prediction_rule='Regression raw unclipped; flag values outside0..1',parser='Original Phase2 default CSV parsing for initial training/validation; original Phase3 round_trip parsing for Development/Test'))
    sys.addaudithook(guard)
    data={t:{s:load(t,s) for s in ['train','validation']} for t in ['A','B']}
    readings=[]
    for name in ['README.md','RESEARCH_REPORT.md','prepare_prediction_stage1.py','run_prediction_phase2.py','run_prediction_phase3.py','results/prediction_stage1_20261206_v2/experiment_design.md','results/prediction_phase2_20261206_v3/phase2_experiment_report.md','results/prediction_phase2_20261206_v3/model_selection_report.md','results/prediction_phase3_20261207_v2/phase3_final_report.md','results/roster_scenario_analysis_20261214_v2/ROSTER_SCENARIO_ANALYSIS.md']:
        s=(NBA/name).read_text(encoding='utf8');readings.append(dict(file=name,sha256=sha(NBA/name),characters=len(s),lines=len(s.splitlines())))
    save('logs/research_inputs_read.csv',pd.DataFrame(readings))
    checkpoint('audit','Input hashes, F0-F7, temporal splits and CPU environment verified; T0 reproduction begins')
    stage1=[];cache={};kept={}
    for task in ['A','B']:
        x,y=data[task]['train'];v,vy=data[task]['validation']
        for cfg in configs[task]:
            params=json.loads(cfg['hyperparameters']);row,model=candidate(task,cfg['model'],'T0',params,x,y,v,vy,frozen,'frozen');stage1.append(row);cache[(task,cfg['model'],'T0',params_key(params))]=(row,model);kept[('frozen',task,cfg['model'],'T0')]=model
    t0_validation_check(stage1,frozen);checkpoint('t0','All16 T0 model families reproduce original Training/Validation metrics within1e-10; proceed')
    diagnostic=[];vifs=[];definitions=[]
    for task in ['A','B']:
        x,y=data[task]['train']
        for kind in SETS:
            info,vif,corr,cols=engine.diagnostics(task,kind,x,y,frozen);diagnostic.append(info);vifs.append(vif);save(f'results/diagnostics/{task}_{kind}_training_correlation.csv',corr.reset_index(names='feature'))
            definitions.append(dict(task=task,transformation=kind,defined_features=info['defined_features'],retained_training_features=info['retained_features'],feature_names=cols))
    save('results/diagnostics/feature_diagnostics.csv',pd.DataFrame(diagnostic));save('results/diagnostics/feature_vif.csv',pd.concat(vifs,ignore_index=True));dump('configs/feature_definitions.json',definitions)
    for task in ['A','B']:
        x,y=data[task]['train'];v,vy=data[task]['validation']
        for cfg in configs[task]:
            for kind in SETS[1:]:
                params=json.loads(cfg['hyperparameters']);row,model=candidate(task,cfg['model'],kind,params,x,y,v,vy,frozen,'frozen');stage1.append(row);cache[(task,cfg['model'],kind,params_key(params))]=(row,model);kept[('frozen',task,cfg['model'],kind)]=model
    stage2=[];search=[]
    for task in ['A','B']:
        x,y=data[task]['train'];v,vy=data[task]['validation']
        for cfg in configs[task]:
            name=cfg['model']
            for kind in SETS:
                candidates=[];fitted={}
                for params in gridconfig[task][name]:
                    key=(task,name,kind,params_key(params))
                    if key in cache:
                        old,model=cache[key];row=dict(old,stage='tuned',candidate_id='tuned_reuse_'+old['candidate_id'],reused_stage1_fit=True)
                    else:row,model=candidate(task,name,kind,params,x,y,v,vy,frozen,'tuned')
                    candidates.append(row);fitted[row['candidate_id']]=model;search.append(row)
                best=select(candidates,task)
                if best is None:best=dict(candidates[0],status='no_eligible_configuration',eligible_for_selection=False)
                stage2.append(best);kept[('tuned',task,name,kind)]=fitted.get(best['candidate_id'])
    save('results/tuned_hyperparameters/all_candidate_train_validation_results.csv',pd.DataFrame(search))
    control=[]
    for task in ['A','B']:
        x,y=data[task]['train'];v,vy=data[task]['validation']
        for cfg in configs[task]:
            name=cfg['model'];params=json.loads(cfg['hyperparameters'])
            for kind in ['H0','H1','H2','H3','H4','H5','H6','H7']:
                alias={'H2':'T0','H3':'T2','H4':'T3'}.get(kind)
                if alias:
                    original,model=cache[(task,name,alias,params_key(params))];row=dict(original,stage='historical_control',transformation=kind,candidate_id='control_reuse_'+original['candidate_id'],reused_stage1_fit=True)
                else:row,model=candidate(task,name,kind,params,x,y,v,vy,frozen,'historical_control')
                control.append(row);kept[('historical_control',task,name,kind)]=model
    checkpoint('learning','Frozen/Tuned/History Training and Validation complete; chronological learning curves begin')
    learning_curves(kept,stage2,data,frozen)
    dump('configs/validation_choices_frozen.json',dict(Test_features_labels_read=False,stages={stage:[dict(task=t,model=name,chosen=select([r for r in rows if r['task']==t and r['model']==name],t)) for t in ['A','B'] for name in [c['model'] for c in configs[t]]] for stage,rows in [('frozen',stage1),('tuned',stage2)]},all_selected_model_set_rows=stage1+stage2+control))
    # Model-response figures use Training-fit estimators, pre-Test; no refit or selection on Test.
    from summarize import response_data
    response_data(data,stage2,kept,frozen,OUT)
    dev={}
    for t in ['A','B']:
        xx=[];yy=[]
        for s in ['train','validation']:
            a,b=load(t,s,True);xx.append(a);yy.append(b)
        dev[t]=(pd.concat(xx,ignore_index=True),np.concatenate(yy))
    # Fit every declared winner before unlocking Test, including controls.
    final_records=[];final_models={}
    for stage,rows in [('frozen',stage1),('tuned',stage2),('historical_control',control)]:
        for row in rows:
            record=dict(row);key=refit_key(row)
            if not row['eligible_for_selection']:
                record['final_status']='not_refit_ineligible_initial_fit';final_records.append(record);continue
            task=row['task'];x,y=dev[task]
            if key in final_models:model,info=final_models[key]
            else:
                model,info=engine.fit(task,row['model'],json.loads(row['hyperparameters']),row['transformation'],x,y,frozen,True);final_models[key]=(model,info)
            record['final_status']=info['status'];record['refit_n']=len(y);record['final_warning_count']=len(info['warnings'])
            for w in info['warnings']:WARNINGS.append(dict(candidate_id=row['candidate_id'],task=task,model=row['model'],transformation=row['transformation'],phase='development_refit',**w))
            ROLES.append(dict(candidate_id=row['candidate_id'],task=task,model=row['model'],transformation=row['transformation'],phase='development_refit',roles=info['roles']))
            if model is not None:
                record['refit_n_features']=len(engine.base(model).named_steps['columns'].kept_)
                record.update({'development_'+k:v for k,v in engine.metrics(task,y,engine.predict(task,model,x)).items()})
            final_records.append(record)
    baseline_fits={};baseline_rows=[]
    for task in ['A','B']:
        for name in (['Mean Baseline','Previous-season WP Baseline'] if task=='A' else ['Majority Class + Training Prior Baseline','Historical Performance Baseline']):
            r=dict(task=task,model=name,feature_set='none' if name!='Historical Performance Baseline' else 'F0')
            x,y=data[task]['train'];v,vy=data[task]['validation'];dx,dy=dev[task]
            if name=='Historical Performance Baseline':
                m,info=engine.fit(task,'Logistic Regression',{'C':1.,'max_iter':2000},'H0',x,y,frozen);vp=engine.predict(task,m,v)
                fm,info=engine.fit(task,'Logistic Regression',{'C':1.,'max_iter':2000},'H0',dx,dy,frozen,final=True)
            else:
                vp=v.lag_winning_percentage.to_numpy() if name.startswith('Previous') else np.repeat(y.mean(),len(v));fm=dict(previous=name.startswith('Previous'),constant=float(dy.mean()))
            baseline_fits[(task,name)]=fm;r.update({'validation_'+k:value for k,value in engine.metrics(task,vy,vp).items()});baseline_rows.append(r)
    dump('configs/development_refit_completed_before_test.json',dict(validation_freeze_sha256=sha(OUT/'configs/validation_choices_frozen.json'),number_of_unique_refit_specifications=len(final_models),all_refits_completed_before_test=True,test_unlocked=False))
    READY=True;checkpoint('test','Configurations and all Development fits frozen. Unlock2024-25 only for fixed final evaluation')
    tests={t:load(t,'test',True) for t in ['A','B']};prediction_rows=[]
    for r in final_records:
        if r.get('final_status')!='ok':continue
        task=r['task'];model,_=final_models[refit_key(r)];x,y=tests[task];pred=engine.predict(task,model,x)
        r.update({'test_'+k:v for k,v in engine.metrics(task,y,pred).items()});r['test_n']=len(y)
        prediction_rows.append(pd.DataFrame(dict(stage=r['stage'],task=task,model=r['model'],transformation=r['transformation'],row_id=x.row_id,actual=y,prediction=pred)))
    results=pd.DataFrame(final_records);save('results/all_selected_train_validation_test_results.csv',results);save('results/test_predictions_local_only.csv',pd.concat(prediction_rows,ignore_index=True))
    # T0 Final Test reproduction is a hard gate, not a selection criterion.
    finalchecks=[]
    for task in ['A','B']:
        original=pd.read_csv(S3/('final_regression_results.csv' if task=='A' else 'final_classification_results.csv'),float_precision='round_trip')
        for cfg in configs[task]:
            actual=results[(results.stage=='frozen')&results.task.eq(task)&results.model.eq(cfg['model'])&results.transformation.eq('T0')].iloc[0];expected=original[original.candidate_id.eq(cfg['candidate_id'])].iloc[0]
            for metric in (['RMSE','MAE','R_squared'] if task=='A' else ['Log_Loss','Accuracy','ROC_AUC','Brier_Score','Precision','Recall','Specificity','F1_score']):
                k='test_'+metric;error=abs(actual[k]-expected[k]);finalchecks.append(dict(task=task,model=cfg['model'],metric=metric,expected=expected[k],actual=actual[k],absolute_error=error,passed=error<1e-10))
    save('results/t0_final_reproduction.csv',pd.DataFrame(finalchecks));assert all(r['passed'] for r in finalchecks),'T0 Final Test reproduction mismatch; stop interpretation'
    save('logs/model_warnings.csv',pd.DataFrame(WARNINGS,columns=['candidate_id','task','model','transformation','phase','category','message']));dump('logs/model_fit_roles.json',ROLES)
    # Retain original baselines independently, not mixed into transformed winners.
    for r in baseline_rows:
        task=r['task'];xx,yy=tests[task];m=baseline_fits[(task,r['model'])]
        if isinstance(m,dict):pr=xx.lag_winning_percentage.to_numpy() if m['previous'] else np.repeat(m['constant'],len(xx))
        else:pr=engine.predict(task,m,xx)
        r.update({'test_'+k:v for k,v in engine.metrics(task,yy,pr).items()})
    save('results/original_baselines.csv',pd.DataFrame(baseline_rows))
    checkpoint('report','T0 Final Test exact reproduction passed; summarizing fixed results and PNG figures')
    from summarize import summarize
    summarize(results,pd.DataFrame(search),data,definitions,OUT)
    protected=json.loads((OUT/'logs/preservation_snapshot.json').read_text(encoding='utf8'))
    mismatched=[n for n,h in protected['protected_files'].items() if sha(REPO/n)!=h];assert not mismatched,mismatched
    assert sha(index)==index_hash,'Existing staged Git index changed'
    dump('logs/final_integrity_verification.json',dict(status='PASS',preserved_files=len(protected['protected_files']),git_index_unchanged=True,formal_results_and_reports_unchanged=True,changes_outside_experiment_before_status_update=False,t0_training_validation_passed=True,t0_test_passed=True,no_test_read_before_configuration_and_refit_freeze=True))
    checkpoint('complete',f'COMPLETE: selected_rows={len(results)}; candidate_fits={COUNT}; all preservation checks passed')
    dump('experiment_manifest.json',dict(run_id=OUT.name,positioning='Post-test Exploratory Feature Transformation Experiment',python=platform.python_version(),packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','xgboost','matplotlib','joblib','threadpoolctl']},seed=42,cpu_threads=1,threadpools=[dict(api=r['internal_api'],threads=r['num_threads']) for r in threadpool_info()],hyperparameter_candidate_fits=COUNT,training_search_rows=len(search),selected_result_rows=len(results),test_not_independent=True,input_sha256={n:sha(NBA/n) for n in sorted(READS) if (NBA/n).is_file()},output_sha256={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()},original_head=protected['head'],git_commit_push=False,formal_report_modified=False,slides_modified=False))

if __name__=='__main__':
    try:
        with threadpool_limits(1):run()
    except Exception:
        (OUT/'logs').mkdir(exist_ok=True);(OUT/'logs/FAILED.txt').write_text(traceback.format_exc(),encoding='utf8');raise
