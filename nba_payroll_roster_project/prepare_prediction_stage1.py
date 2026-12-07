"""Prepare lagged prediction datasets and a prespecified protocol; never fit estimators."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'data/datasets/course_research_20261206_v6'
COURSE=ROOT/'docs/course_materials/asml26_20261206_v1'
BOOK=ROOT/'docs/course_materials/esl_reference_20261206_v5'
TEMPLATE=ROOT/'docs/prediction_experiment_design_v1.md'
RULE_VERSION='prediction-stage1-1.0'
LAG_FIELDS=['team_payroll','payroll_ratio','guard_roster_proportion','forward_roster_proportion','center_roster_proportion',
    'guard_salary_share','forward_salary_share','center_salary_share','unknown_position_roster_proportion',
    'unknown_position_salary_share','winning_percentage','salary_player_coverage','unknown_salary_count','team_payroll_complete_case']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    with p.open('x',encoding='utf-8') as f: json.dump(v,f,ensure_ascii=False,indent=2,sort_keys=True,default=str)
def split(year): return 'train' if year in (2022,2023) else 'validation' if year==2024 else 'test'

def lagged_teams(team):
    source=team[['season_end_year','season','team_id']+LAG_FIELDS].copy()
    source=source.rename(columns={'season_end_year':'feature_season_end_year','season':'feature_season',
        **{c:'lag_'+c for c in LAG_FIELDS}})
    source['target_season_end_year']=source.feature_season_end_year+1
    target=team[team.season_end_year.between(2022,2025)][['season_end_year','season','team_id','team_name','winning_percentage']].rename(
        columns={'season_end_year':'target_season_end_year','season':'target_season','winning_percentage':'target_winning_percentage'})
    result=target.merge(source,on=['target_season_end_year','team_id'],validate='one_to_one',how='left')
    assert len(result)==120 and result.feature_season_end_year.eq(result.target_season_end_year-1).all()
    result['split']=result.target_season_end_year.map(split)
    return result

def pregame_history(games):
    rows=[]
    for side in ('home','away'):
        block=games[['game_id','season_end_year','game_date',side+'_team_id','home_win']].copy()
        block=block.rename(columns={side+'_team_id':'team_id'})
        block['win']=block.home_win if side=='home' else 1-block.home_win
        rows.append(block.drop(columns='home_win'))
    long=pd.concat(rows,ignore_index=True).sort_values(['season_end_year','team_id','game_date','game_id'])
    assert not long.duplicated(['season_end_year','team_id','game_date']).any(),'Date-only chronology cannot order same-team same-day games'
    pieces=[]
    for _,g in long.groupby(['season_end_year','team_id'],sort=False):
        g=g.copy(); previous=g.win.shift(1)
        g['prior_games']=np.arange(len(g)); g['no_current_season_history']=g.prior_games.eq(0).astype(int)
        g['pregame_cumulative_wp']=previous.expanding(min_periods=1).mean()
        g['pregame_recent5_wp']=previous.rolling(5,min_periods=1).mean()
        g['pregame_recent10_wp']=previous.rolling(10,min_periods=1).mean()
        g['rest_days']=(pd.to_datetime(g.game_date)-pd.to_datetime(g.game_date.shift(1))).dt.days-1
        g['history_max_date']=g.game_date.shift(1); g['history_max_game_id']=g.game_id.shift(1)
        g['recent5_history_count']=np.minimum(g.prior_games,5); g['recent10_history_count']=np.minimum(g.prior_games,10)
        pieces.append(g)
    out=pd.concat(pieces,ignore_index=True)
    valid=out.history_max_date.notna()
    assert (out.loc[valid,'history_max_date']<out.loc[valid,'game_date']).all()
    return out

def feature_sets():
    groups={
        'A':{'F0':['lag_winning_percentage'],'payroll':['lag_payroll_ratio'],
             'roster':['lag_guard_roster_proportion','lag_forward_roster_proportion'],
             'position_salary':['lag_guard_salary_share','lag_forward_salary_share']},
        'B':{'F0':['lag_winning_percentage_difference','pregame_cumulative_wp_difference',
             'pregame_recent5_wp_difference','pregame_recent10_wp_difference','rest_days_difference',
             'home_no_current_season_history','away_no_current_season_history'],
             'payroll':['lag_payroll_ratio_difference'],
             'roster':['lag_guard_roster_proportion_difference','lag_forward_roster_proportion_difference'],
             'position_salary':['lag_guard_salary_share_difference','lag_forward_salary_share_difference']}}
    combinations={'F0':[],'F1':['payroll'],'F2':['roster'],'F3':['position_salary'],
        'F4':['payroll','roster'],'F5':['payroll','position_salary'],'F6':['roster','position_salary'],
        'F7':['payroll','roster','position_salary']}
    return {task:{f:parts['F0']+sum([parts[g] for g in use],[]) for f,use in combinations.items()} for task,parts in groups.items()}

def model_registry():
    rows=[]
    reg={
      'Mean Baseline':[{}],'Previous-season WP Baseline':[{}],'Linear Regression':[{}],
      'Ridge Regression':[{'alpha':a} for a in (.1,1.,10.)],
      'Lasso Regression':[{'alpha':a,'max_iter':10000} for a in (.001,.01,.1)],
      'KNN Regression':[{'n_neighbors':k,'weights':'uniform'} for k in (5,10,20)],
      'CART Regression':[{'max_depth':d,'min_samples_leaf':5} for d in (1,2,3)],
      'Random Forest Regressor':[{'n_estimators':200,'max_depth':d,'min_samples_leaf':5,'n_jobs':1} for d in (2,3)],
      'XGBoost Regressor':[{'n_estimators':100,'max_depth':d,'learning_rate':.03,'reg_lambda':10,'n_jobs':1,'device':'cpu','tree_method':'hist'} for d in (1,2)]}
    cls={
      'Majority Class + Training Prior Baseline':[{}],
      'Logistic Regression':[{'C':c,'max_iter':2000} for c in (.1,1.,10.)],
      'KNN Classifier':[{'n_neighbors':k,'weights':'uniform'} for k in (15,35,75)],
      'LDA':[{'solver':'lsqr','shrinkage':'auto'}],
      'QDA':[{'reg_param':r} for r in (.1,.5)],
      'CART Classifier':[{'max_depth':d,'min_samples_leaf':50} for d in (2,3,4)],
      'SVM':[{'kernel':'rbf','C':c,'gamma':'scale','probability':False} for c in (.1,1.)],
      'Random Forest Classifier':[{'n_estimators':200,'max_depth':d,'min_samples_leaf':30,'n_jobs':1} for d in (3,5)],
      'XGBoost Classifier':[{'n_estimators':100,'max_depth':d,'learning_rate':.03,'reg_lambda':10,'n_jobs':1,'device':'cpu','tree_method':'hist'} for d in (1,2)]}
    for task,models in [('A',reg),('B',cls)]:
        for model,configs in models.items():
            rows.append({'experiment':task,'model':model,'configurations':json.dumps(configs,sort_keys=True),
                'number_of_candidates':len(configs),'selection_metric':'validation_RMSE' if task=='A' else 'validation_Log_Loss_then_ROC_AUC',
                'random_seed':42,'cpu_threads':1,'training_performed':False,
                'condition':'Training class size > feature count + 5, full-rank covariance and condition number <=1e8; otherwise skip with reason' if model=='QDA' else
                    'Chronological calibration holdout wholly inside current training pool; never SVC probability=True' if model=='SVM' else ''})
    return pd.DataFrame(rows)

def audit_features(a,b,sets,starts,ends):
    rows=[]
    for task,frame in [('A',a),('B',b)]:
        fields=sorted(set(sum(sets[task].values(),[])))
        for year,g in frame.groupby('target_season_end_year'):
            for feature in fields:
                annual=feature.startswith('lag_'); financial=any(p in feature for p in ('payroll','roster','salary_share'))
                source_year=int(year)-1 if annual else int(year)
                rows.append({'experiment':task,'feature':feature,'target_season':f'{int(year)-1}-{str(year)[2:]}',
                    'split':split(year),'feature_period':f'{source_year-1}-{str(source_year)[2:]}',
                    'forecast_mode':'season_before_opening' if task=='A' else 'rolling_pregame_fixed_model',
                    'forecast_origin':str(starts[year]) if annual else 'each game_date before game',
                    'maximum_outcome_date_used':str(ends[source_year]) if annual else 'per-row history_max_date strictly earlier than game_date',
                    'temporal_index_check':'pass','rows':len(g),'missing_raw_values':int(g[feature].isna().sum()),
                    'missing_handling':'retain NA; median learned on training pool only in phase 2; no salary zero fill',
                    'information_reconstructable_before_origin':not financial,
                    'historical_source_publication_timestamp_verified':False if financial else 'event_dates_verified_no_archival_revision_lock',
                    'known_snapshot_retrieval':'2026-10-10 roster / 2026-12-06 acquisition' if financial else 'retrospective score dataset; earlier event chronology checked',
                    'availability_status':'prior_period_value_but_publication_or_roster_vintage_unproven' if financial else 'reconstructable_from_completed_regular_season_games',
                    'strict_deployment_claim_allowed':not financial,
                    'notes':'No t+1 financial/roster data; lag alone does not prove as-of publication' if financial else
                        'Earlier test-season outcomes may update state only, never fit/tune model; first-game windows undefined' if not annual else 'Completed previous-season standings, not target-season final standings'})
    for task in ('A','B'):
        for field in ['target_season_team_payroll','target_season_final_roster','target_season_final_win_pct','current_game_or_future_result']:
            rows.append({'experiment':task,'feature':field,'availability_status':'forbidden_predictor',
                'temporal_index_check':'excluded_by_explicit_feature_allowlist','strict_deployment_claim_allowed':False})
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-id',required=True); args=parser.parse_args()
    out=ROOT/'results'/args.run_id; out.mkdir(parents=True,exist_ok=False)
    (out/'README.md').write_text('# Prediction Stage 1\n\nIn progress; completion requires manifest.json.\n',encoding='utf-8')
    protected={str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*') if p.is_file() and out not in p.parents
        and '__pycache__' not in p.parts and p.suffix.lower() in {'.csv','.json','.py','.ipynb','.png','.zip','.gz','.html','.pdf'}}
    prior=json.loads((SOURCE/'dataset_manifest.json').read_text(encoding='utf-8'))
    for name,h in prior['outputs_sha256'].items(): assert sha(SOURCE/name)==h,name
    inputs={str((SOURCE/'dataset_manifest.json').relative_to(ROOT)):sha(SOURCE/'dataset_manifest.json')}
    for p in [TEMPLATE,COURSE/'post_inventory.json',COURSE/'collection_manifest.json',BOOK/'source_manifest.json',BOOK/'reading_log.json']:
        inputs[str(p.relative_to(ROOT))]=sha(p)
    team=pd.read_csv(SOURCE/'team_season_dataset.csv',dtype={'team_id':str})
    games=pd.read_csv(SOURCE/'game_level_dataset.csv',dtype={'game_id':str,'home_team_id':str,'away_team_id':str})
    starts=games.groupby('season_end_year').game_date.min().to_dict(); ends=games.groupby('season_end_year').game_date.max().to_dict()
    a=lagged_teams(team)
    a['forecast_origin']=a.target_season_end_year.map(starts)
    a['source_regular_season_last_game']=a.feature_season_end_year.map(ends)
    assert a.source_regular_season_last_game.lt(a.forecast_origin).all()
    a['row_id']='A:'+a.target_season+':'+a.team_id
    a['lag_complete_salary_sample']=a.lag_unknown_salary_count.eq(0)
    history=pregame_history(games)
    target=games[games.season_end_year.between(2022,2025)][['game_id','season','season_end_year','game_date',
        'home_team_id','away_team_id','home_win','home_assignment_source','neutral_site']].rename(
            columns={'season':'target_season','season_end_year':'target_season_end_year','home_win':'target_home_win'})
    b=target.copy()
    annual_columns=['team_id','target_season_end_year','feature_season_end_year','feature_season']+['lag_'+f for f in LAG_FIELDS]
    history_fields=['prior_games','no_current_season_history','pregame_cumulative_wp','pregame_recent5_wp','pregame_recent10_wp',
        'rest_days','history_max_date','history_max_game_id','recent5_history_count','recent10_history_count']
    for side in ('home','away'):
        annual=a[annual_columns].rename(columns={'team_id':side+'_team_id',**{f:side+'_'+f for f in annual_columns if f not in ('team_id','target_season_end_year')}})
        b=b.merge(annual,on=[side+'_team_id','target_season_end_year'],how='left',validate='many_to_one')
        past=history[['game_id','team_id']+history_fields].rename(columns={'team_id':side+'_team_id',**{f:side+'_'+f for f in history_fields}})
        b=b.merge(past,on=['game_id',side+'_team_id'],how='left',validate='one_to_one')
    for f in LAG_FIELDS: b['lag_'+f+'_difference']=b['home_lag_'+f]-b['away_lag_'+f]
    for f in ('pregame_cumulative_wp','pregame_recent5_wp','pregame_recent10_wp','rest_days'):
        b[f+'_difference']=b['home_'+f]-b['away_'+f]
    b['feature_season_end_year']=b.target_season_end_year-1
    b['split']=b.target_season_end_year.map(split); b['row_id']='B:'+b.game_id
    b['lag_complete_salary_sample']=b.home_lag_unknown_salary_count.eq(0)&b.away_lag_unknown_salary_count.eq(0)
    assert b.home_feature_season_end_year.eq(b.feature_season_end_year).all() and b.away_feature_season_end_year.eq(b.feature_season_end_year).all()
    for side in ('home','away'):
        valid=b[side+'_history_max_date'].notna()
        assert b.loc[valid,side+'_history_max_date'].lt(b.loc[valid,'game_date']).all()
    a=a.sort_values(['target_season_end_year','team_id']); b=b.sort_values(['game_date','game_id'])
    a.to_csv(out/'prediction_team_season_dataset.csv',index=False)
    b.to_csv(out/'prediction_game_level_dataset.csv',index=False)
    history.to_csv(out/'pregame_history_lineage.csv',index=False)
    sets=feature_sets(); dump(out/'feature_sets.json',sets)
    # Alternative preseason-only classification omits current-season form; separate evaluation track.
    dump(out/'classification_lag_only_feature_sets.json',{f:[c for c in cols if c.startswith('lag_')] for f,cols in sets['B'].items()})
    model_registry().to_csv(out/'model_registry.csv',index=False)
    audit_features(a,b,sets,starts,ends).to_csv(out/'feature_availability_audit.csv',index=False)
    manifests=[]
    for task,data in [('A',a),('B',b)]:
        fields=sorted(set(sum(sets[task].values(),[])))
        for r in data.to_dict('records'):
            manifests.append({'experiment':task,'row_id':r['row_id'],'target_season':r['target_season'],'target_season_end_year':r['target_season_end_year'],
                'feature_season_end_year':r['feature_season_end_year'],'split':r['split'],'team_id':r.get('team_id'),
                'game_id':r.get('game_id'),'forecast_origin':r.get('forecast_origin',r.get('game_date')),
                'rows_retained_after_merge':True,'raw_predictor_missing_count':sum(pd.isna(r[c]) for c in fields),
                'drop_for_imputation':False,'training_preprocessing_fitted':False,
                'lag_complete_salary_sample':r['lag_complete_salary_sample'],
                'economic_time_alignment_pass':True,'financial_roster_point_in_time_vintage_verified':False,
                'test_labels_previously_inspected_in_historical_work':r['split']=='test'})
    pd.DataFrame(manifests).to_csv(out/'dataset_split_manifest.csv',index=False)
    counts=pd.DataFrame(manifests).groupby(['experiment','split','target_season']).size().reset_index(name='rows')
    counts.to_csv(out/'split_counts.csv',index=False)
    for task,data,target_col in [('A',a,'target_winning_percentage'),('B',b,'target_home_win')]:
        directory=out/'splits'/task; directory.mkdir(parents=True)
        for part,g in data.groupby('split'):
            g.drop(columns=[target_col]).to_csv(directory/f'{part}_features.csv',index=False)
            dest=out/'sealed_test_labels'/task if part=='test' else directory
            dest.mkdir(parents=True,exist_ok=True)
            g[['row_id',target_col]].to_csv(dest/f'{part}_labels.csv',index=False)
        (directory/'README.md').write_text('# Split files\n\nFeatures and labels are separated. Training and validation labels are local; test labels are in sealed_test_labels and must not be used for preprocessing or selection. This is a workflow boundary, not encryption; these historical targets were inspected in prior work.\n',encoding='utf-8')
    (out/'sealed_test_labels/README.md').write_text('# Test label quarantine\n\nDo not load these files in phase-2 selection or preprocessing. Open only after the full model/feature/hyperparameter/threshold plan is frozen and train+validation refitting is finished. Structural stage-1 checks do not make these historical labels previously unseen.\n',encoding='utf-8')
    finance=a[['row_id','split','target_season','feature_season','team_id','lag_team_payroll','lag_unknown_salary_count',
        'lag_salary_player_coverage','lag_team_payroll_complete_case']].copy()
    finance['missing_salary_actual_amount']=np.where(finance.lag_unknown_salary_count.eq(0),0,np.nan)
    finance['interpretation']='Known annual-salary reference subtotal; missing player salary remains unknown; no zero fill'
    finance.to_csv(out/'lagged_salary_missingness.csv',index=False)
    # A direct prediction-oriented affine design check, without fitting an estimator.
    ranks=[]
    for f,cols in sets['A'].items():
        x=a[a.split=='train'][cols].to_numpy(dtype=float); x=np.column_stack([np.ones(len(x)),x])
        ranks.append({'experiment':'A','feature_set':f,'columns_with_intercept':x.shape[1],'training_rank':int(np.linalg.matrix_rank(x)),
            'full_column_rank':np.linalg.matrix_rank(x)==x.shape[1],'matrix_data':'training only; no fitted preprocessing'})
    pd.DataFrame(ranks).to_csv(out/'training_design_rank.csv',index=False)
    summary=check(a,b,sets,history)
    dump(out/'validation_summary.json',summary)
    render_reports(out,summary,counts)
    snap=out/'source_code'; snap.mkdir(); shutil.copyfile(__file__,snap/Path(__file__).name)
    (snap/'README.md').write_text('# Source snapshot\n\nRestore to the original NBA root location in an isolated reproduction. Inputs and materials are fixed by the parent manifest. No model or preprocessing estimator was fit.\n',encoding='utf-8')
    changed=[p for p,h in protected.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]; assert not changed,changed
    dump(out/'manifest.json',{'status':'complete','rule_version':RULE_VERSION,'python':sys.version,'interpreter':sys.executable,
        'cpu_threads':1,'models_fitted':0,'preprocessors_fitted':0,'packages_installed':False,'seed_for_later_training':42,
        'finished_utc':datetime.now(timezone.utc).isoformat(),'summary':summary,'inputs_sha256':inputs,
        'source_dataset_manifest_sha256':sha(SOURCE/'dataset_manifest.json'),
        'protected_files_sha256':protected,'protected_files_changed':changed,
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'packages':{n:version(n) for n in ['pandas','numpy','scikit-learn','xgboost']},
        'outputs_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
    print(json.dumps(summary,indent=2))

def check(a,b,sets,history):
    assert len(a)==120 and len(b)==4920 and a.row_id.is_unique and b.row_id.is_unique
    assert a.groupby('split').size().to_dict()=={'train':60,'validation':30,'test':30}
    assert b.groupby('split').size().to_dict()=={'train':2460,'validation':1230,'test':1230}
    assert a.target_winning_percentage.between(0,1).all() and b.target_home_win.isin([0,1]).all()
    assert a.lag_payroll_ratio.notna().all() and b.lag_payroll_ratio_difference.notna().all()
    assert b.loc[b.target_season_end_year.eq(2025),'home_team_id'].nunique()==30
    assert b[b.target_season_end_year.eq(2025)].home_team_id.eq('1610612765').any()
    allowed=set(sum(sets['A'].values(),[]))|set(sum(sets['B'].values(),[]))
    assert not any(c.startswith('target_') or c in ('home_points','away_points') for c in allowed)
    assert not any('center_' in c for c in allowed)
    for task,frame in [('A',a),('B',b)]:
        cols=sorted(set(sum(sets[task].values(),[])))
        for label in ('train','validation','test'):
            assert set(frame[frame.split==label].row_id).isdisjoint(set(frame[frame.split!=label].row_id))
    return {'experiment_A_samples':{'train':60,'validation':30,'test':30},
        'experiment_B_samples':{'train':2460,'validation':1230,'test':1230},
        'merge_losses_A':0,'merge_losses_B':0,'rows_removed_for_imputation':0,
        'current_season_history_features_need_train_only_imputation':int(b[['pregame_cumulative_wp_difference','pregame_recent5_wp_difference','pregame_recent10_wp_difference','rest_days_difference']].isna().any(axis=1).sum()),
        'lagged_financial_partial_salary_rows_A':int((~a.lag_complete_salary_sample).sum()),
        'lagged_financial_partial_salary_rows_B':int((~b.lag_complete_salary_sample).sum()),
        'complete_salary_sensitivity_A':a[a.lag_complete_salary_sample].groupby('split').size().to_dict(),
        'complete_salary_sensitivity_B':b[b.lag_complete_salary_sample].groupby('split').size().to_dict(),
        'temporal_index_gate':'pass','financial_roster_publication_vintage_gate':'unverified_not_solved_by_lagging',
        'stage2_training_started':False,'models_fitted':0,'preprocessors_fitted':0,
        'interpretation':'Chronological reconstructed-data predictive evaluation; historical ex-ante availability of financial/roster snapshots not proven'}

def render_reports(out,summary,counts):
    shutil.copyfile(TEMPLATE,out/'experiment_design.md')
    with (out/'experiment_design.md').open('a',encoding='utf-8') as f:
        f.write('\n## 第一階段實際結果\n\n'+counts.to_csv(index=False)+'\n\n'+json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    inventory=json.loads((COURSE/'post_inventory.json').read_text(encoding='utf-8'))
    notes={
      'w01a':('Week 1','Supervised learning、data／metadata、prediction 與研究工作流程','2','預測任務／資料與模型分開'),
      'w02a':('Week 2a','函數類別、loss／risk、AI usage disclosure','2,7','事前宣告目標與候選模型'),
      'w02b':('Week 2b','Regression vs KNN、global vs local、time-sequential data','2,3,13','LR／KNN 比較；時間序列不能直接假設 iid'),
      'w03':('Week 3','Regression、MSE、regularization、multicollinearity','3,7','Linear／Ridge／Lasso；控制 A 的小樣本複雜度'),
      'w04':('Week 4','Decision theory、EPE、Bayes risk、conditional expectation','2 §2.4; 10','平方損失對應 conditional mean，0–1 loss 對應 posterior argmax'),
      'w05':('Week 5','Bayes theorem、optimal prediction、FDA／LDA／QDA','2,4','真實 posterior 不可直接取得；由估計器近似'),
      'w06':('Week 6','Categorical encoding、one-hot、複雜度／可解釋性；AI disclosure','4 §§4.1–4.2','binary target、training-only transformations，保留資料定義'),
      'w07':('Week 7','問題－資料－EDA－模型迭代、KNN與維度災難','2,7,13','先做可行性／不改追完美薪資資料庫'),
      'w08':('Week 8','Logistic、LDA／QDA、CART 與 pruning','4; 9 §9.2','Elementary machines、loss＋complexity；實驗比較'),
      'w09':('Week 9','Separating hyperplane、SVM；明列 ESL 4.5／12.1–12.4','4 §4.5;12','SVM margin／C／kernel；機率校準另參考官方文件'),
      'w10':('Week 10–11','Scores→probability、posterior、ROC／AUC／threshold','4,7','以 log loss 選模，ROC／confusion matrix 另作評估'),
      'w12':('Week 12–13（本輪對應 Week 12）','Ensemble、base learners／combination、XGBoost 相關連結','10,15,16','RF／boosting；課文提及 XGBoost 不等於已讀其連結全部內容')}
    lines=['# Course Materials and Methods Mapping','',
        '已讀 About、三頁 Posts 索引及實際文章正文。URL 由文章連結發現，不猜 /w1/；Week 2 有 a／b，Week 10–11、12–13 為合併文章。沒有宣稱看過全部投影片、影片或延伸文獻。','',
        '| 週次 | 實際文章 | 已讀正文主題 | ESL 章節 | 本研究用途 |','|---|---|---|---|---|']
    for r in reversed(inventory):
        key=r['url'].strip('/').split('/')[-1]; week,topic,chapter,use=notes[key]
        lines.append(f'| {week} | [{r["title"]}]({r["url"]}) | {topic} | {chapter} | {use} |')
    lines+=['','## ESL 閱讀範圍與 reference 限制','',
        'Hastie, Tibshirani & Friedman (2009), The Elements of Statistical Learning, 2nd ed. DOI [10.1007/978-0-387-84858-7](https://link.springer.com/book/10.1007/978-0-387-84858-7)。作者官方頁提供公開下載，已沿 frame／download page／meta-refresh 的實際連結取得 PDF，未繞過 Springer 訂閱。使用既有 TeX Live pdftotext，未安裝套件。',
        '已讀選段：Ch2 §2.4（PDF 37 起）、Ch3 §3.4 Ridge／Lasso（80、82、87 起）、Ch4 §4.3／4.4（127、138 起）、Ch7 model assessment／selection（239、241 起）、Ch9 §9.2（324 起）、Ch10 boosting／gradient boosting（356、379 起）、Ch12 support-vector classifiers（437 起）、Ch13 §13.3（482 起）、Ch15 §15.1–15.2（606 起）、Ch16 introduction（624 起）。PDF 頁碼含前言，非書中印刷頁碼。不是逐章全文精讀的聲明。',
        'Random CV 的書中例子不能直接套到 NBA 季節相依資料；本研究改為 chronological target-season splits，這是針對資料結構的設計選擇。XGBoost 非 2009 年 ESL 的具體實作；理論連到 Ch10／16，系統 reference 另列 Chen & Guestrin (2016)。',
        '', '## 其他 references','',
        '- Chen, T. & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)。本輪已讀 metadata／abstract，未宣稱完整論文或所有衍生實作已讀。',
        '- [scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html)：區分分數、機率、校準與 proper scores；本地版本及時間切分依 experiment_design 執行，不使用預設隨機 probability CV。',
        '', '## AI usage disclosure','',
        '本階段使用 OpenAI Codex 協助下載／閱讀來源、整理課程與 ESL 選段、撰寫資料處理／驗證程式、設計實驗及草擬文字。研究者需審查假設、來源、程式及最終結論。所有筆數由本地程式實際產生；沒有模型訓練、估計模型效果或捏造預測結果。理論對照的閱讀範圍與未讀延伸資料已明列。',
        '課程 Week 2a 及 Week 6 明確要求 AI usage／references disclosure。未透過工具寄送任何 email 或訊息。','']
    (out/'course_material_mapping.md').write_text('\n'.join(lines),encoding='utf-8')
    (out/'README.md').write_text('# Prediction-oriented ML — Stage 1\n\n'
        '目標：Season t 特徵預測 t+1；A 勝率、B 主隊勝負。保留舊 descriptive Dataset／baseline，沒有模型訓練或 test 選模。\n\n'
        '主要交付：[experiment_design.md](./experiment_design.md)、[feature_availability_audit.csv](./feature_availability_audit.csv)、[dataset_split_manifest.csv](./dataset_split_manifest.csv)、[course_material_mapping.md](./course_material_mapping.md)。另附 A／B Prediction Dataset、F0–F7、逐場 lineage、模型候選與 test-label quarantine。\n\n'
        '重要限制：時間索引檢查通過，不代表 2026 取得的歷史薪資／名單已證明當年季前發布。金融與名單特徵需以 reconstructed-data chronological backtest 解讀；嚴格 point-in-time 部署聲明仍不可通過。\n\n'
        '從 ASML_2026 根目錄重現，新 run ID 不得覆寫：\n\n```powershell\n.\\.venv-nba\\Scripts\\python.exe -B nba_payroll_roster_project\\prepare_prediction_stage1.py --run-id NEW_UNIQUE_RUN_ID\n```\n\n'
        'Windows .venv-nba、CPU 單執行緒；來源教材與 Dataset 已在本地，builder 離線。初步缺值留空，所有 imputer／scaler／encoder 均待第二階段只從 training pool fit。\n',encoding='utf-8')

if __name__=='__main__': main()
