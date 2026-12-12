"""Recompute saved-prediction diagnostics and prepare extension documentation.

Does not fit, select, tune or change any model. All output is additive.
"""
from complete_extension_verification import *
from sklearn.metrics import roc_curve

def build_comparison():
    prior=read(PRIOR/'exploratory_model_metrics.csv');frozen=read(ROOT/'results/prediction_phase3_20261207_v2/final_feature_set_comparison.csv')
    blocks=read(OUT/'feature_block_metrics.csv');rem=read(OUT/'remaining16_reproduction.csv');t60=read(OUT/'T60_full_metrics.csv')
    rows=[]
    def add(task,year,block,base,ext,ntrain,neval,source,features='',scope='all regular-season evaluation rows',positioning='Post-test Exploratory Extension'):
        rows.append(dict(task=task,feature_block=block,feature_definition=features,EDA='Completed',statistical_analysis='Descriptive only; no iid significance claim',machine_learning='Completed',model='Linear Regression' if task=='A' else 'LDA lsqr/shrinkage auto',n_training=ntrain,n_evaluation=neval,baseline_performance=base,extended_performance=ext,absolute_improvement=base-ext,relative_improvement=(base-ext)/base,metric='RMSE' if task=='A' else 'Log Loss',evaluation_season_end=year,comparison_scope=scope,research_positioning=positioning,limitations='Fixed past-data proxy; historical publication vintages unproven; repeated teams and few seasons; no causal claim',source_file=source))
    for task in ['A','B']:
        for year in [2024,2025]:
            k='rmse' if task=='A' else 'log_loss'
            b=prior[(prior.task==task)&(prior.model=='F0')&(prior.evaluation_season_end==year)].iloc[0]
            f=frozen[(frozen.experiment==task)&(frozen.model==('Linear Regression' if task=='A' else 'LDA'))]
            key='test_RMSE' if task=='A' else 'test_Log_Loss'
            if year==2024:key='phase2_validation_RMSE' if task=='A' else 'phase2_validation_Log_Loss'
            for fs,title in [('F0','Historical Performance'),('F1','Team Payroll'),('F2','Roster Composition'),('F3','Position Salary Share'),('F7','All Original Features')]:
                r=f[f.feature_set==fs].iloc[0]
                add(task,year,title,b[k],r[key],b.n_training,b.n_evaluation,'../prediction_phase3_20261207_v2/final_feature_set_comparison.csv',fs,positioning='Original frozen formal protocol (2024 Validation; 2025 Test); not reselected')
            for r in blocks[(blocks.task==task)&(blocks.evaluation_season_end==year)].itertuples():
                add(task,year,r.model,b[k],getattr(r,k),r.n_training,r.n_evaluation,'feature_block_metrics.csv',r.features)
            for name,label in [('F0_plus_minutes','Exact Position Minutes Share'),('F0_plus_historical_retention','Historical Roster Continuity')]:
                r=rem[(rem.task==task)&(rem.evaluation_season_end==year)&(rem.model==name)].iloc[0]
                base=b if name=='F0_plus_minutes' else rem[(rem.task==task)&(rem.evaluation_season_end==year)&(rem.model=='F0_retention_matched')].iloc[0]
                add(task,year,label,base[k],r[k],r.n_training,r.n_evaluation,'remaining16_reproduction.csv',r.features,scope='Same rows; retention starts target 2022-23 and uses fewer training seasons' if name!='F0_plus_minutes' else 'Same full sample as original F0')
            if task=='B':
                q=t60[t60.evaluation_season_end==year];base=q[q.model=='T60_F0_matched'].iloc[0];ext=q[q.model=='T60_F0_plus_separate_status_counts'].iloc[0]
                tr=2419 if year==2024 else 3617
                add(task,year,'T60 Injury Status (Player Availability Proxy)',base.log_loss,ext.log_loss,tr,ext.n_evaluation,'T60_full_metrics.csv','Out, Doubtful, Questionable count differences, separately','Common sample with both teams having pre-cutoff player listings; not complete roster availability')
                for name in ['F0_plus_pregame_availability']:
                    r=rem[(rem.task==task)&(rem.evaluation_season_end==year)&(rem.model==name)].iloc[0]
                    b0=rem[(rem.task==task)&(rem.evaluation_season_end==year)&(rem.model=='F0_availability_matched')].iloc[0]
                    add(task,year,'Original T0 Injury Status Proxy',b0.log_loss,r.log_loss,r.n_training,r.n_evaluation,'remaining16_reproduction.csv','Out-or-Doubtful count, Questionable count differences','Original global latest report; strictly before tipoff; not T60')
    for title in ['Complete Salary-weighted Availability','Highest-paid / Top3 Definite Out Point Estimate','Salary Share vs Minutes Share Difference as Predictor']:
        rows.append(dict(feature_block=title,EDA='Reference bounds or descriptive relationship completed',statistical_analysis='Descriptive; no causal claim',machine_learning='Not performed: insufficient membership/status evidence or no separate prespecified feature definition',n_evaluation=0,research_positioning='Post-test Exploratory Extension',limitations='Unknown salary/status and final-roster versus game-date membership; unavailable values not zero',source_file='../external_followup_audit_20261212_v1/high_paid_player_availability_T60.csv' if 'Minutes' not in title else 'player_salary_exact_minutes.csv'))
    d=pd.DataFrame(rows);save('consolidated_research_comparison.csv',d)
    return d

def audit_and_reproduction():
    original=read(OUT/'external40_reproduction.csv');diagnostic=read(OUT/'exact_upstream_retention_diagnostic.csv')
    for r in diagnostic.itertuples():
        m=(original.task==r.task)&(original.model==r.model)&(original.evaluation_season_end==r.evaluation_season_end)
        for col in ['auc','log_loss','accuracy','reproduced_9dp']:original.loc[m,col]=getattr(r,col)
    # Previous 24 rows were independently checked for all available scalar metrics.
    original['primary_loss_reproduced_9dp']=False
    for i,r in original.iterrows():
        if pd.notna(r.get('supplied_value',np.nan)):
            ok=bool(r.train_count_matches and r.evaluation_count_matches and abs(r.recomputed_value-r.supplied_value)<=5.1e-10)
        else:
            metric='rmse' if r.task=='A' else 'log_loss';ok=abs(r[metric]-r['supplied_'+metric])<=5.1e-10
        original.loc[i,'primary_loss_reproduced_9dp']=ok
    save('external40_final_verification.csv',original)
    diag=read(OUT/'exact_upstream_retention_predictions.csv');tie=[]
    for year,g in diag.groupby('evaluation_season_end'):
        pos=g.loc[g.actual.eq(1),'prediction'].to_numpy();neg=g.loc[g.actual.eq(0),'prediction'].to_numpy()
        diff=pos[:,None]-neg[None,:];near=np.abs(diff)<=1e-14;den=len(pos)*len(neg)
        tie.append(dict(evaluation_season_end=year,positive_negative_pairs=den,near_tie_pairs=int(near.sum()),exact_tie_pairs=int((diff==0).sum()),half_pair_auc_unit=.5/den,near_tie_auc_max_sensitivity=float(near.sum()/den),note='Diagnostic bound only, no rounded/replaced official probability or AUC'))
    save('retention_auc_tie_diagnostic.csv',pd.DataFrame(tie))
    listings=read(PRIOR/'standardized_injury_listings_T60.csv',dtype={'game_id':str,'team_id':str,'player_id':str})
    rt=pd.to_datetime(listings.report_timestamp_utc,utc=True);cut=pd.to_datetime(listings.prediction_cutoff_utc,utc=True);tip=pd.to_datetime(listings.scheduled_tipoff_utc,utc=True)
    assert rt.le(cut).all() and (tip-cut).dt.total_seconds().eq(3600).all()
    assert listings.groupby(['game_id','team_id']).report_timestamp_utc.nunique().le(1).all()
    assert listings.team_matches_game.all() and listings.game_date_matches.all()
    game=read(PRIOR/'standardized_injury_game_features.csv',dtype={'game_id':str});game=game[game.prediction_mode.eq('T60')]
    pred=read(PRIOR/'exploratory_model_predictions.csv');checks=[]
    expected={2024:(2419,1198),2025:(3617,1218)}
    sets=json.loads((S1/'feature_sets.json').read_text())
    for year,(nt,ne) in expected.items():
        for name in ['T60_F0_matched','T60_F0_plus_separate_status_counts']:
            q=pred[(pred.model==name)&(pred.evaluation_season_end==year)].copy()
            q['game_id']=q.row_id.str.removeprefix('B:');assert len(q)==ne
            source=game[game.season_end_year.eq(year)&game.both_valid_reports]
            assert set(q.game_id)==set(source.game_id)
            z=q.merge(source[['game_id','home_win']],on='game_id',validate='one_to_one');assert z.actual.eq(z.home_win).all()
        ntraining=int(game[game.season_end_year.between(2022,year-1)].both_valid_reports.sum());assert ntraining==nt
        checks.append(dict(evaluation_season_end=year,n_training=nt,n_evaluation=ne,matched_row_ids=True,labels_match=True,cutoff_seconds=3600,no_post_cutoff_selected=True,no_game_boxscore_predictors=True))
    save('T60_temporal_verification.csv',pd.DataFrame(checks))
    # Correct generated source-link labels using existing successful acquisition log.
    log=json.loads((OLD/'sources/access_log.json').read_text(encoding='utf8'));urls=[]
    for r in log:
        if r.get('status')==200 and r.get('file','').startswith('hoopr_injury_report_'):
            y=int(r['file'].split('_')[-1].split('.')[0]);p=OLD/'sources'/r['file']
            urls.append(dict(season_end_year=y,local_path=str(p.relative_to(ROOT)).replace('\\','/'),source_url=r.get('final_url',r['url']),sha256=sha(p),correction='Prior standardized rows generated nba_stats_injury_report_YEAR.csv URL; actual successful release asset is injury_report_YEAR.csv. Bytes and features unchanged.'))
    save('corrected_injury_source_manifest.csv',pd.DataFrame(urls))
    dump('injury_dataset_acceptance.json',dict(external_six_files='Accepted with Limitations as reproducible code/summaries, not a raw injury dataset',exact_inputs_sha_verified=26,primary_loss_rows_verified=int(original.primary_loss_reproduced_9dp.sum()),all_reported_metrics_rows_verified=int(original.reproduced_9dp.sum()),total_rows=40,original_injury_models_reproduced=4,T60_dataset='Accepted with Limitations',limitations=['Incomplete team submissions cannot be inferred from absent player listings','Player identity and game-date salary/membership incomplete','T0 global report rule and Out/Doubtful aggregation are not T60 separate-status semantics','One retention AUC differs by about one half-pair ranking unit; retained as discrepancy','Post-test exploratory, retrospective historical publication assumptions'],source_url_corrections='corrected_injury_source_manifest.csv'))
    return original,pd.DataFrame(tie)

def plots(comparison):
    annual=read(OUT/'salary_concentration_enriched.csv');cor=read(OUT/'concentration_win_correlations.csv')
    features=['top1_salary_share','top3_salary_share','top5_salary_share','hhi','gini']
    mat=cor[cor.feature.isin(features)].pivot(index='feature',columns='season_end_year',values='spearman').loc[features]
    fig,ax=plt.subplots(figsize=(7,4));im=ax.imshow(mat,vmin=-1,vmax=1,cmap='coolwarm')
    ax.set(xticks=range(5),xticklabels=['2020-21','2021-22','2022-23','2023-24','2024-25'],yticks=range(5),yticklabels=features,title='Salary Concentration vs. Winning Percentage (Descriptive)')
    for i in range(5):
        for j in range(5):ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center')
    fig.colorbar(im,ax=ax,label='Within-season Spearman correlation');fig.tight_layout();fig.savefig(OUT/'figures/concentration_correlations.png',dpi=240);plt.close(fig)
    g=annual[annual.season_end_year.eq(2025)].sort_values('hhi')
    fig,ax=plt.subplots(figsize=(8,8));ax.barh(g.team_name,g.hhi,color=np.where(g.salary_player_coverage.eq(1),'#315d86','#bd7d46'))
    ax.set(title='Known-Salary Cohort HHI by Team (2024-25, Descriptive)',xlabel='HHI (partial salary coverage; not complete payroll inequality)');fig.tight_layout();fig.savefig(OUT/'figures/team_hhi_2025.png',dpi=240);plt.close(fig)
    titles=['F0_plus_top1_salary_share','F0_plus_top3_salary_share','F0_plus_top5_salary_share','F0_plus_hhi','F0_plus_gini','F0_plus_position_salary_concentration','Exact Position Minutes Share']
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,task in zip(axs,['A','B']):
        g=comparison[(comparison.task==task)&comparison.evaluation_season_end.eq(2025)&comparison.feature_block.isin(titles)]
        ax.barh(g.feature_block.str.replace('F0_plus_','',regex=False),g.absolute_improvement,color=np.where(g.absolute_improvement.gt(0),'#357a6a','#b85b54'))
        ax.axvline(0,color='black',lw=.8);ax.set(title=f'Experiment {task}: 2024-25 Exploratory Increment',xlabel='Baseline loss - extended loss (positive = improvement)')
    fig.tight_layout();fig.savefig(OUT/'figures/feature_block_improvements.png',dpi=240);plt.close(fig)
    p=read(PRIOR/'exploratory_model_predictions.csv');fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,year in zip(axs,[2024,2025]):
        for name in ['T60_F0_matched','T60_F0_plus_separate_status_counts']:
            g=p[(p.model==name)&p.evaluation_season_end.eq(year)];fpr,tpr,_=roc_curve(g.actual,g.prediction)
            ax.plot(fpr,tpr,label='F0' if name.endswith('matched') else 'F0 + Injury')
        ax.plot([0,1],[0,1],'k--',alpha=.3);ax.set(title=f'T-60 ROC {year-1}-{str(year)[-2:]} (Exploratory)',xlabel='False Positive Rate',ylabel='True Positive Rate');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'figures/T60_roc.png',dpi=240);plt.close(fig)
    met=read(OUT/'T60_full_metrics.csv');fig,axs=plt.subplots(1,2,figsize=(8,4))
    for ax,year in zip(axs,[2024,2025]):
        r=met[met.model.eq('T60_F0_plus_separate_status_counts')&met.evaluation_season_end.eq(year)].iloc[0];m=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
        ax.imshow(m,cmap='Blues');ax.set(title=f'T-60 Injury LDA {year-1}-{str(year)[-2:]}',xlabel='Predicted class (Exploratory)',ylabel='Actual class',xticks=[0,1],yticks=[0,1])
        for i in range(2):
            for j in range(2):ax.text(j,i,str(m[i,j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(OUT/'figures/T60_confusion_matrices.png',dpi=240);plt.close(fig)

FORMULAS=r'''
## Definitions and Mathematical Formulations

對team-season的已知薪資集合 $K$，$s_i>0$ 為來源年度reference薪資，$S_K=\sum_{i\in K}s_i$，$q_i=s_i/S_K$。Unknown Salary不參與已知小計，並保留未知人數；不是假定為0。所有金額為同一C-source basis，不能當完整Base/Cap/Dead Cap/cash帳本，也不能保證各年度金額皆是當年名目合約值。

$$Top_k=\sum_{i=1}^{\min(k,n)}q_{[i]},\quad HHI=\sum_{i\in K}q_i^2,\quad HHI_N=\frac{HHI-1/n}{1-1/n},\quad n=|K|>1.$$

$q_{[i]}$依薪資降序，Normalized HHI的等薪基準使用**已知薪資人數**，不是完整roster人數；不同missingness下仍不一定可直接比較。

$$Gini=\frac{2\sum_{i=1}^{n}i s_{(i)}}{n\sum_i s_i}-\frac{n+1}{n},\qquad s_{(1)}\le\cdots\le s_{(n)}.$$

這是有限樣本未校正Gini，最大值為$(n-1)/n$，不是乘$n/(n-1)$後的版本。

令 $w_{ip}\in\{0,1/2,1\}$ 為既有fractional G/F/C allocation，$a_{ip}=s_iw_{ip}$，$S_p=\sum_{i\in K}a_{ip}$。Position Salary Share是$S_p/S_K$；Position-specific HHI則為$\sum_i(a_{ip}/S_p)^2$，二者不是同一變數。球員位置內份額為$a_{ip}/S_p$，不是把mixed-position球員整筆薪資重複放進每個位置。

Actual player-game minutes先限定Regular Season `002` game IDs、驗證(game, team, player)無重複與minutes非負，再依實際team stint加總 $m_{ity}$。

$$MS_{ity}=\frac{m_{ity}}{\sum_j m_{jty}},\qquad PMS_{pty}=\frac{\sum_i w_{ipy}m_{ity}}{\sum_j m_{jty}}.$$

分母含所有實際上場球員，不是final-roster子集。沒有該年final-roster位置映射的球員分鐘進Unknown Position，不排除分母。$PMS_G+PMS_F+PMS_C+PMS_U=1$；模型僅放G/F，保留C/Unknown的組成限制，不能解釋為純粹的Center contrast。

Historical Retention以source year $y-1$ 的minutes是否仍在source year $y$ 的final roster衡量：

$$R_{ty}=\frac{\sum_i m_{it,y-1}\mathbf{1}(i\in roster_{ty})}{\sum_i m_{it,y-1}}.$$

目標季$y+1$使用$R_{ty}$，故不是目標賽季opening-roster實際continuity；缺少最早source的minutes，retention共同樣本從target 2022–23開始，不能與完整F0直接相比。

全部annual features用 $X_{ty}\rightarrow Y_{t,y+1}$；B取home−away差。Scaler/median imputer只fit當次training年份，OLS default、LDA solver=`lsqr`, shrinkage=`auto`、threshold0.5，無Hyperparameter Search。每個block單獨加入F0；position HHI三個各自不是合為1的composition，因此可以一起使用，但仍可能高度相關。Normalized HHI作有限敏感度，不從Test挑主模型。

## Injury and Availability

Primary rule為 `report_timestamp_utc <= scheduled_tipoff_utc - 60min`；source naive Eastern先依America/New_York DST localize後轉UTC；同game+team挑最新已存report。Out、Doubtful、Questionable分別人數，B加入home−away差。Doubtful/Questionable不視確定Out；Out包含non-medical reason。Unknown、Not Yet Submitted、未列示不視Available。

T0外部重播則是嚴格report<tipoff、**每game全體同一最新timestamp**、Out與Doubtful合併；兩套cutoff、來源與樣本不可混比。這能重現外部數字，不表示T0完整team submission或T−60可取得性被證實。

高薪描述使用同季final-roster已知salary reference，非game-date完整roster。設已確認Out為$O$、明確Available為$A$，參考集合內：

$$U_{lower}=\frac{\sum_{i\in K\cap O}s_i}{S_K},\qquad A_{lower}=\frac{\sum_{i\in K\cap A}s_i}{S_K},\qquad A_{upper}=1-U_{lower}.$$

這些僅為reference-cohort上下界，無法推成完整真實Payroll的界。Highest-paid只有Out給True、明列Available給False，其餘NA；Top3確定Out點估計只在三人均Out/Available時給值。完整salary-weighted Availability點估計仍NA，不拿近似下界冒充可靠pregame feature。

## Metrics and Descriptive Statistics

Regression使用RMSE、MAE；B的LogLoss=$-n^{-1}\sum[y\log p+(1-y)\log(1-p)]$，Brier=$n^{-1}\sum(p-y)^2$，threshold固定0.5；Confusion Matrix排列為[[TN,FP],[FN,TP]]。ROC AUC使用未四捨五入機率。Calibration採固定10個equal-width bins，ECE=$\sum_b(n_b/n)|\bar p_b-\bar y_b|$；空bin不畫點，不再擬合校準器。ECE與AUC/LogLoss可能呈現不同方向，不能宣稱全面改善。

Correlation以各season30隊的Pearson與Spearman呈現，不把150 rows或同隊多場比賽當iid產生顯著性結論。改善量定義為Baseline Loss−Extended Loss，relative improvement為該差/Baseline Loss；負值表示惡化。Position blocks、minutes、injury使用相同model family與共同樣本。
'''

def documents(comparison,verification,tie):
    rem=read(OUT/'remaining16_reproduction.csv');full=read(OUT/'T60_full_metrics.csv');annual=read(OUT/'salary_concentration_enriched.csv')
    cor=read(OUT/'concentration_win_correlations.csv');stats=read(OUT/'concentration_descriptive_statistics.csv');cases=read(OUT/'nba_player_case_studies.csv')
    def display(d):
        d=d.copy()
        for c in d.select_dtypes(include='number'):d[c]=d[c].round(6)
        return tab(d)
    nprimary=int(verification.primary_loss_reproduced_9dp.sum());nfull=int(verification.reproduced_9dp.sum())
    md('README.md',f'''# Extension Verification and Research Completion

本run為Post-test Exploratory Extension，不是新獨立Confirmatory Testing。原正式Linear/F7、LDA/F7與Phase1–3不修改。

## Outputs

- [完整延伸研究](EXTENDED_RESEARCH_REPORT.md)
- [外部實驗重現](EXTERNAL_EXPERIMENT_REPRODUCTION.md)、[T60驗證](T60_VERIFICATION.md)
- [高薪／集中度／案例](SUPERSTAR_SALARY_ANALYSIS.md)、[文獻](LITERATURE_REVIEW.md)、[外部比較](EXTERNAL_MODEL_COMPARISON.md)
- [整合比較表](consolidated_research_comparison.csv)、[EDA Inventory](EDA_INVENTORY.csv)、[Figure Inventory](FIGURE_INVENTORY.csv)
- [Manifest](completion_manifest.json)、[Figures](figures/)、[原始run manifest](experiment_manifest.json)

## Reproduction

從repository根目錄使用`.venv-nba/Scripts/python.exe -B`依序執行`nba_payroll_roster_project/complete_extension_verification.py`、`diagnose_external_auc_ties.py`、`document_extension_completion.py`。已完成run不可覆寫；重播先將當次程序環境變數NBA_EXTENSION_RUN_ID設為新且不存在的run名稱。piplogs與requirements-before保留於前一個[環境修復run](../extension_completion_20261212_v1/README.md)。pip安裝僅pyarrow26.0.1，其他版本不變。所有原始inputs需先合法取得相同SHA的本地檔；無網路爬蟲或下載步驟。

與前版相比新增Parquet讀取、16組剩餘重播、2組raw-input數值診斷、28組single-block模型、完整T60指標與文獻／案例。無原T60重訓、無tuning、GPU、WSL或Push。原外部6檔、舊cache、前次審查及正式模型643檔SHA保持不變。失敗的未完成環境／adapter probe另留v1，不覆寫歷史。

最終40組primary Loss有{nprimary}組吻合，完整reported metrics有{nfull}組吻合；不是聲稱全部AUC逐位元一致。資料來源標籤錯誤另外用[corrected manifest](corrected_injury_source_manifest.csv)修正，不更動原始rows或結果。
''')
    md('EXTERNAL_EXPERIMENT_REPRODUCTION.md',f'''# External Experiment Reproduction

## Final Decision

40/40已成功執行；{nprimary}/40 primary Loss在原9位小數輸出容差5.1e−10內吻合，所有樣本數吻合；{nfull}/40同時通過所有原reported metrics。原24組financial結果重用，沒有重跑。剩餘16組實際重播；只有兩個F0 retention AUC有初始差異，為檢查數值來源追加相同規則raw-input pipeline兩次fit，非改變features/samples/parameters。

最終2023–24 F0_retention_matched AUC為0.7026751656828691，原0.702676498，差−0.0000013323171308；LogLoss0.6346396790530257與Accuracy仍符合9dp。2024–25同組以raw-input upstream回到0.698573708597449，符合原0.698573709。[Tie diagnostics](retention_auc_tie_diagnostic.csv)列近相等positive/negative預測，量級約一個half-pair ranking unit；證據支持浮點近ties敏感性，無外部完整套件／平台資訊，不能證明唯一根因或宣稱全數metric精確重現。保留原probabilities與AUC，不四捨五入來湊數。

## Remaining 16 Rows

{display(rem[['task','model','evaluation_season_end','n_training','n_evaluation','rmse','log_loss','auc','reproduced_9dp']])}

這張表保留saved-CSV初始重播結果；最終raw-input修正判定另見[40-row final verification](external40_final_verification.csv)與[upstream diagnostic](exact_upstream_retention_diagnostic.csv)。初版experiment_manifest中的38列為較早中間檢查，不覆寫；completion_manifest明列最終判定。

## Original Injury Experiment

4/4 injury baseline/extension rows及其LogLoss、AUC、Accuracy皆吻合。2023–24 Train2422/Eval1195，0.628970816→0.616945490；2024–25 Train3617/Eval1219，0.626827097→0.620504595。Parquet SHA26輸入全驗；原外部CLI未執行，只抽取審過的pure AST functions，用固定local path resolver，不執行downloader/import/write/main。

重現原數字不等於採納原Out/Doubtful語意、T0 cutoff或完整team availability。主要探索分析維持獨立T60 separate counts，不把兩套Loss當共同樣本比較。
''')
    selected=full[full.model.isin(['T60_F0_matched','T60_F0_plus_separate_status_counts'])]
    md('T60_VERIFICATION.md',f'''# T−60 Injury Verification

{FORMULAS.split('## Injury and Availability')[1].split('## Metrics')[0]}

## Saved Predictions: Full Metrics

{display(selected)}

2023–24 Training2419/Evaluation1198；2024–25 Training3617/Evaluation1218。使用同LDA、同common rows、threshold0.5，對比F0；既有模型未重訓。row IDs逐項對上both_valid_reports，labels對上原game outcomes；全部所選report<=T60，team/date/game keys一致。原始source的postgame rows在選擇之前被排除。檢查記錄在[T60 temporal audit](T60_temporal_verification.csv)。

2023–24 LogLoss改善約0.011130，2024–25約0.004560；2024–25 Accuracy僅多1場、Recall/F1反而下降，ECE由0.022125升至0.024806，因此不是所有機率／分類／Calibration指標全面改善。保留[10-bin calibration](T60_calibration_bins.csv)。沒有將Validation/Test用於擬合新的calibrator或threshold。

Coverage、ID和官方22例核對重用[原驗證](../external_followup_audit_20261212_v1/INJURY_DATA_VALIDATION.md)。2023–24 listing Player ID約98.40%、salary mapping88.55%；2024–25約98.54%、67.73%。timestamp/status coverage100%是selected rows的conditional coverage，不代表缺報隊已補足。22例只支持header及player/status同列，不能證明完整game/player mapping百分之百。

來源URL generated label有一項系統性修正：原列誤用nba_stats_injury_report_YEAR.csv，實際成功下載asset為injury_report_YEAR.csv，見[corrected source manifest](corrected_injury_source_manifest.csv)。這是lineage metadata修正，不是重建或變動features。Unknown、未列示、Not Yet Submitted均不補Available；隊伍實際無傷病但無player rows會被coverage gate排除，存在selection bias。

![ROC](figures/T60_roc.png)

![Confusion Matrices](figures/T60_confusion_matrices.png)

![Calibration](figures/T60_calibration.png)

不使用當場minutes/box score/results作predictors；較早完成的比賽可更新shifted histories。保存的官方報告與schedule仍不提供完整歷史publication vintage，故不是已證實部署；不做iid p-value或宣稱因果改善。
''')
    cx=cases[cases.player_name.eq('Stephen Curry')&cases.season_end_year.isin([2024,2025])]
    casecols=['season','player_name','player_salary','payroll_reference_subtotal','guard_total_salary','player_team_salary_share','player_guard_salary_share','top3_salary_share','hhi','gini','minutes_share','winning_percentage']
    md('SUPERSTAR_SALARY_ANALYSIS.md',f'''# Superstar Salary and Concentration Analysis

{FORMULAS}

## Dataset and Scope

150 team-seasons，五季各30隊；2583 final-roster players，2505 known salaries。所有Top-k與HHI/Gini用known cohort，缺失不作0；位置按既有fractional allocation。當季描述與lagged模型明確區分。實際分鐘只有2020–21至2023–24四個Parquet，coverage120 team-seasons；下一季2024–25可合法使用2023–24 lagged minutes，不等於已取得2024–25同季minutes。

## Season-level Descriptive Statistics

{display(stats)}

## Correlation with Winning Percentage

{display(cor)}

Top3/HHi/Gini在2023–24關係較強，但2024–25近零或反轉；不是穩定規律。每季n30，未給不適當iid顯著性結論。

![Concentration Correlations](figures/concentration_correlations.png)

## Stephen Curry and Reference Salary

{display(cx[casecols])}

2024–25的55,761,216為dataset reference value，known team subtotal176,714,384，故share31.5544%；guard已知allocation83,433,743，share66.8329%。這不是核對完整tax payroll；薪資coverage15/17。2023–24minutes是實際same-team regular minutes/全隊total，12.2115%，不是每場五人中的球權占比或場上時間百分比。2024–25minutes缺少Parquet，明確NA，不能用rounded G×MP替代精確值。

其他Curry年度來源金額亦保留在CSV，不當作已確認當年nominal contract/cash，未進行新的逐筆薪資查核。其他球員及位置內分配見[nba_player_case_studies.csv](nba_player_case_studies.csv)，完整2583列見[player_salary_exact_minutes.csv](player_salary_exact_minutes.csv)。

## Team Case Studies

{display(annual[annual.season_end_year.eq(2025)&annual.team_name.isin(['Golden State Warriors','Phoenix Suns','Oklahoma City Thunder','Boston Celtics'])][['team_name','payroll_reference_subtotal','salary_player_coverage','top1_salary_share','top3_salary_share','top5_salary_share','hhi','normalized_hhi','gini','winning_percentage']])}

較高集中例PHI/GSW/PHX；較低CHI/DET/ORL/OKC。CHI低集中不代表一定較高勝率，GSW/PHX高集中也非相同戰績。這是known final-roster reference範例，不推論薪資分散造成勝率。

![Team HHI](figures/team_hhi_2025.png)

## Similar Payroll, Different Concentration

同季已知小計相對差≤5%，依HHI差距排序，非依勝率挑樣本：

{display(read(OUT/'similar_payroll_different_concentration.csv').head(10))}

完整salary coverage的2021–22 DAL vs HOU：known payroll約136.76m vs131.27m，HHI0.1102 vs0.2061、WP0.6341 vs0.2439；不能將這個配對當匹配因果設計。2024–25缺漏更高，ranking只屬條件式比較。

## Salary Share versus Exact Minutes Share

{display(read(OUT/'salary_minutes_exact_correlations.csv'))}

薪資高通常與較高minutes相關，但不是同一尺度；final-roster只join實際same-team stints，無match不是0；all-team minute分母仍含離隊球員。位置分鐘share模型包含Unknown residual，故不是把未知位置排除後再標準化。

![Salary vs Minutes](figures/salary_vs_minutes_share.png)

## Machine Learning versus EDA

Top1/3/5、HHI、Gini及position HHI已有OLS/LDA F0+single block正式**執行的探索性**比較，不是新confirmatory formal model。Salary-vs-minutes散點只屬EDA；預測改善來自lagged G/F position minute shares，不是把當場minutes或薪資除minutes放入模型。高薪Out／salary-weightedavailability目前只有descriptive status/bounds，未作可靠point-feature模型。
''')
    ml=comparison[comparison.task.notna()]
    md('EXTENDED_RESEARCH_REPORT.md',f'''# Extension Verification and Research Completion

## 1. Research Positioning

所有新增分析為Post-test Exploratory Extension；2024–25已查看，沒有新獨立Confirmatory Test。原正式Linear Regression/F7與LDA/F7不變。完整基礎理論與原正式結果見[RESEARCH_REPORT.md](../../RESEARCH_REPORT.md)；前一版extension與官方抽樣保留不改。[本版研究公式／高薪分析](SUPERSTAR_SALARY_ANALYSIS.md)詳列數學、欄位、資料及限制。

## 2. Environment and Verification

Windows Python3.14.0，`.venv-nba`；新增唯一套件pyarrow26.0.1 cp314 win_amd64 wheel，pip check通過，8個Parquet均可讀；其他既有依賴版本未變。CPU單執行緒，無network爬蟲、GPU、WSL、Push。26個input SHA一致、643個舊檔完整保留；新run有獨立manifest。46次小型fit：16剩餘重現、2上游數值診斷、28single-block，不重跑舊24財務或T60模型。

## 3. External Experiment Reproduction

40/40 primary Loss吻合，39/40 full-reported-metric rows吻合，一個AUC約1.33e−6差異保留。原injury4/4成功；原T0與新版T60 cutoff/status/cohort不可混比。[完整重現報告](EXTERNAL_EXPERIMENT_REPRODUCTION.md)。取得reader解決原min/retention資料阻擋；成功重播不表示接受缺省available、Out/Doubtful混同或完整歷史合約口徑。

## 4. T−60 Results

{display(selected[['evaluation_season_end','model','n_evaluation','log_loss','auc','accuracy','brier','precision','recall','f1','specificity','ece_10_equal_width']])}

LogLoss改善兩季，但2024–25較小、Accuracy只多1場、Recall/F1/ECE未全面改善。T60 listings coverage與status時間規則逐筆重查，predictions直接重算metrics不fit；[完整驗證與圖表](T60_VERIFICATION.md)。

## 5. Consolidated Machine Learning Comparison

正值改善；task A metric RMSE，B metric LogLoss。同模型、同共同樣本；retention/T60/T0各有自己的matched baseline，不能橫比不同cohort Loss。

{display(ml[['task','evaluation_season_end','feature_block','n_training','n_evaluation','baseline_performance','extended_performance','absolute_improvement','relative_improvement']])}

Top1/3/5在2024–25均未改善；HHI/Gini有極小的post-test觀測改善，缺乏跨季一致證據。Position-specific HHI在2024–25改善，但2023–24反向，不能宣稱穩定。Minutes G/F share在兩季A/B都有改善（2024–25 A0.131047→0.126639，B0.626310→0.623876），值得未來未看過的season驗證；不是高薪球星真實availability的證明。Historical Retention兩季A/B均未改善各自common-sample F0。

![Feature Block Comparison](figures/feature_block_improvements.png)

## 6. Salary Concentration, Minutes and Cases

150個season-team描述、分季correlation與Curry/GSW/PHX/OKC等實際案例及相近payroll配對見[Superstar Salary Analysis](SUPERSTAR_SALARY_ANALYSIS.md)。2024–25 GSW Top3 72.81%、PHX71.52%、OKC50.92%；勝率58.54%、43.90%、82.93%。不是完整cap/spending或因果證據。精確minutes只到2023–24，2024–25同季留NA。

## 7. High-paid Availability

重用12000 team-game reference分析。Unknown salary/status或未列示不補0；Highest-paid Out僅在明列Out/Available時可判定，其餘NA。未完整辨認game-date membership、當季已知薪資與完整報告，salary-weightedavailability點估計仍全NA。只能說明known-reference的Out subtotal lower bound，不能稱全隊真正傷病薪資或拿來宣稱prediction改善。

## 8. Literature and External Benchmarks

[Literature Review](LITERATURE_REVIEW.md)區分既有基礎文獻、salary dispersion、salary-share RF、NBA/ESPN背景及機率評估；[外部模型比較](EXTERNAL_MODEL_COMPARISON.md)明列horizon/sample/protocol。不把in-game/post-game或10-fold結果與本研究T60/pre-game temporal results按Accuracy排名。原「七篇」未找到唯一可追溯七篇名單，保留現有references及缺口，不湊數；ESPN BPI官方頁本次遭驗證頁，未繞過也不捏造其歷史scores。

## 9. Limitations and Conclusions

主要新證據為lagged actual position minutes與pre-cutoff status資訊在固定簡單模型下的觀測增量；集中度單一block大多很小、跨季不穩。沒有從Test挑新main，無causal effect宣稱。條件式salary已知小計、final-roster→game-date不等價、selected-listing coverage bias、未解身分、historical publication vintages、few seasons/30隊/dyadic games、探索多重比較及一個numeric AUC差異皆保留。未做不適當iid p-value/CI或再調參。

## 10. Reproducibility and AI Disclosure

[README](README.md)提供實際指令；所有metrics、predictions、source corrections、核對及sha保存。套件變更只有pyarrow26.0.1；不修改原正式模型、source bytes或舊results。OpenAI Codex協助offline驗證、程式、有限預先限定比較、文件與文獻選段；結果由實際檔案計算，不以AI主張充當證據。人類研究者審查資料假設與科學解釋。無投影片、講稿或Git Push。
''')

def inventories():
    rows=[]
    for f in sorted((OUT/'figures').glob('*.png')):
        rows.append(dict(file_path='figures/'+f.name,dataset_split='2024/2025 post-test exploratory or explicitly descriptive',research_purpose=f.stem,interpretation='See linked extension and superstar/T60 report; no causal or new confirmatory claim',sha256=sha(f)))
    for f in sorted((PRIOR/'figures').glob('*.png')):
        rows.append(dict(file_path='../external_followup_audit_20261212_v1/figures/'+f.name,dataset_split='Prior post-test exploratory/descriptive',research_purpose=f.stem,interpretation='Preserved prior figure, not regenerated',sha256=sha(f)))
    save('FIGURE_INVENTORY.csv',pd.DataFrame(rows))
    save('EDA_INVENTORY.csv',pd.DataFrame([
      dict(analysis='Original descriptive EDA',status='Preserved',scope='Contemporaneous, not deployment prediction',source='../../docs/RESULTS_INDEX.md'),
      dict(analysis='Phase2 training-only EDA and validation diagnostics',status='Preserved, not repeated',scope='Original training/validation only',source='../prediction_phase2_20261206_v3/eda_report.md'),
      dict(analysis='Five-season concentration statistics and correlations',status='Completed',scope='150 known-salary cohort team-seasons, descriptive',source='concentration_descriptive_statistics.csv'),
      dict(analysis='Exact salary versus minutes',status='Completed four seasons; 2025 NA',scope='Same-team actual regular minutes, final-roster salary reference',source='salary_minutes_exact_correlations.csv'),
      dict(analysis='NBA player/team cases and similar-payroll pairs',status='Completed',scope='Descriptive, not causal matched design',source='SUPERSTAR_SALARY_ANALYSIS.md'),
      dict(analysis='High-paid injury',status='Reference bounds only, not complete point predictors',scope='12000 team-game references',source='../external_followup_audit_20261212_v1/high_paid_player_availability_T60.csv'),
      dict(analysis='T60 Calibration',status='Saved predictions recomputed; no refit/calibrator',scope='Matched 1198/1218 games, exploratory',source='T60_calibration_bins.csv')]))

def main():
    if (OUT/'completion_manifest.json').exists():raise FileExistsError('Complete run is immutable')
    verification,tie=audit_and_reproduction();comparison=build_comparison();plots(comparison);documents(comparison,verification,tie);inventories()
    # Check environment delta: only the explicitly authorized Parquet reader.
    before=json.loads((ROOT/'results/extension_completion_20261212_v1/logs/packages_before.json').read_text(encoding='utf-8-sig'))
    after=json.loads((OUT/'logs/packages_after.json').read_text(encoding='utf-8-sig'))
    old={x['name'].lower():x['version'] for x in before};new={x['name'].lower():x['version'] for x in after}
    assert all(new[k]==v for k,v in old.items()) and set(new)-set(old)=={'pyarrow'}
    dump('logs/environment_delta_verified.json',dict(only_new_package='pyarrow',version=new['pyarrow'],prior_packages_unchanged=True,pip_check=(OUT/'logs/pip_check.txt').read_text(encoding='utf-8-sig').strip()))
    protected=json.loads((OUT/'logs/protected_inputs_before.json').read_text(encoding='utf8'));assert all(sha(ROOT/k)==v for k,v in protected.items())
    print('Final:',int(verification.primary_loss_reproduced_9dp.sum()),'primary /',int(verification.reproduced_9dp.sum()),'full; preserved',len(protected))

if __name__=='__main__':
    with threadpool_limits(1):main()
