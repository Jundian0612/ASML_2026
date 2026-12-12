"""Assemble report/README material from completed aggregate results. No models."""
from consolidate_completed_research import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

def figures():
    (OUT/'figures').mkdir(exist_ok=False)
    salary=read(ROOT/'data/datasets/course_research_20261206_v6/player_salary_position.csv')
    annual=read(E2/'salary_concentration_enriched.csv')
    fig,ax=plt.subplots(figsize=(8,4))
    for year,g in salary.groupby('season_end_year'):
        s=g.player_salary.dropna()/1e6;ax.hist(s,bins=np.arange(0,65,5),histtype='step',label=f'{year-1}-{str(year)[-2:]} (n={len(s)})',linewidth=1.3)
    ax.set(title='Observed Annual Player Salary Distribution (Descriptive)',xlabel='Published salary reference (USD millions)',ylabel='Known-salary roster records');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'figures/player_salary_distribution.png',dpi=240);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,pos in zip(axs,['guard','forward','center']):
        for year,g in annual.groupby('season_end_year'):ax.scatter(g[pos+'_salary_hhi'],g.winning_percentage,label=str(year),s=15,alpha=.65)
        ax.set(title=pos.title()+' Salary Concentration',xlabel='Within-position known-salary HHI',ylabel='Same-season winning percentage')
    axs[-1].legend(fontsize=7,title='Season end year');fig.suptitle('Position-specific HHI and Performance (Descriptive, 150 Team-seasons)');fig.tight_layout();fig.savefig(OUT/'figures/position_specific_hhi.png',dpi=240);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for year,g in annual.groupby('season_end_year'):ax.scatter(g.gini,g.winning_percentage,label=f'{year-1}-{str(year)[-2:]}',s=23,alpha=.65)
    ax.set(title='Known-salary Gini vs. Winning Percentage (Descriptive)',xlabel='Uncorrected finite-sample Gini',ylabel='Same-season winning percentage');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'figures/gini_vs_winning_percentage.png',dpi=240);plt.close(fig)
    rows=[]
    formal=read(ROOT/'docs/publication/figure_inventory.csv')
    for r in formal.itertuples():
        rows.append(dict(figure_id=r.figure_number,title=r.figure_title,file_path=r.file_path,dataset_scope=str(r.dataset_split).replace('2024??5','2024–25'),method='Original frozen experiment/EDA figure; unchanged',numeric_evidence='See original model tables and original figure interpretation',interpretation='Original formal analysis; preserve original split and no Test reselection',limitations='Correlated team observations; inspect original captions',public_candidate=True))
    descriptions={
     'concentration_correlations.png':('Concentration Correlations','Five seasons,30 teams each','Within-season Spearman','Top3 2023-24 r=.584905;2024-25 r=-.074223','Strong single-season relation is not stable lagged predictive value'),
     'team_hhi_2025.png':('Team Known-salary HHI','2024-25,30 teams','Sort known-cohort HHI','GSW=.205214;PHX=.182095;OKC=.119334','Ranks known reference amounts, not complete tax payroll'),
     'salary_vs_minutes_share.png':('Salary vs Exact Minutes Share','2023-24,matched final-roster salary and actual same-team minutes','Scatter, no fitted model','Salary-share/minutes-share Spearman=.696457; n521','Contemporaneous relationship, not current-game pregame information'),
     'feature_block_improvements.png':('Single-block Incremental Loss','2024-25 A30/B1230','Same OLS/LDA F0 comparison','Minutes A RMSE .131047→.126639; B LL .626310→.623876','Post-test exploratory; no significance or main-model replacement'),
     'T60_calibration.png':('T60 Probability Calibration','2023-24 n1198;2024-25 n1218','Ten equal-width bins, saved probabilities','2025 ECE .022125→.024806','Sparse bins unstable; neither ECE nor AUC alone establishes probability quality'),
     'T60_roc.png':('T60 ROC Curves','2023-24 n1198;2024-25 n1218','Saved-probability ROC','2025 AUC .699428→.705786','Ranking, not calibration or causality'),
     'T60_confusion_matrices.png':('T60 Injury Confusion Matrices','2023-24 n1198;2024-25 n1218','Threshold=.5, actual rows/predicted columns','2025 Injury [[299,256],[171,492]]','Recall/F1 can worsen despite better LogLoss')}
    for name,(title,scope,method,num,interp) in descriptions.items():rows.append(dict(figure_id='EXT-'+str(len(rows)+1),title=title,file_path=(E2/'figures'/name).relative_to(ROOT).as_posix(),dataset_scope=scope,method=method,numeric_evidence=num,interpretation=interp,limitations='Post-test exploration; unknown salary/status and vintage retained',public_candidate=True))
    for name,title,num,scope in [('player_salary_distribution.png','Player Salary Distribution','2505 known /78 unknown;74 missing in2024-25','2020-21..2024-25,2583 final-roster records'),('position_specific_hhi.png','Position-specific Salary Concentration','G/F/C separately,30 teams per season','150 same-season team-seasons'),('gini_vs_winning_percentage.png','Gini and Winning Percentage','Spearman2023-24=.548112;2024-25=.058175','150 same-season team-seasons')]:
        rows.append(dict(figure_id='CONS-'+str(len(rows)+1),title=title,file_path=(OUT/'figures'/name).relative_to(ROOT).as_posix(),dataset_scope=scope,method='Visualize already-computed descriptive quantities; no new fit',numeric_evidence=num,interpretation='EDA only; no added ML result or causal claim',limitations='Known-salary cohort; missing values excluded not zero',public_candidate=True))
    legacy={'figure_1_payroll_vs_win_pct.png':('Payroll vs WP','Legacy salary-cap denominator,not new league mean','120 team-seasons,2020-21..2023-24'),
      'figure_2_roster_composition.png':('Roster Position Composition','Player-count shares,not minutes','2021-22,30 teams'),
      'figure_3_position_composition_vs_win_pct.png':('Position Counts vs WP','Same-season marginal scatter','120 historical team-seasons'),
      'figure_4_salary_allocation_vs_win_pct.png':('Position Salary Share vs WP','Same-season marginal scatter; incomplete salary shares','120 historical team-seasons'),
      'figure_5_payroll_efficiency.png':('Payroll Efficiency','Residual from payroll-only OLS originally fit on120 rows,then plot latest season','2023-24,30 rows; model estimated across four seasons'),
      'figure_6_correlation_heatmap.png':('Legacy Correlation','Pearson correlations','120 historical team-seasons'),
      'figure_7_multiseason_payroll_relationship.png':('Legacy Season Payroll Scatter','Original season-specific fitted lines; not refitted here','Four contemporaneous seasons'),
      'figure_8_regression_diagnostics.png':('Legacy Residual Diagnostics','Residual-vs-fitted and normal Q-Q','Original descriptive OLS'),
      'figure_9_logistic_roc_auc.png':('Legacy In-sample ROC','Target WP>=.5; in-sample AUC .812','Original team-season,not Home Win')}
    for name,(title,method,scope) in legacy.items():
        rows.append(dict(figure_id='HIST-'+str(len(rows)+1),title=title,file_path='figures/baseline_team_season/'+name,dataset_scope=scope,method=method,numeric_evidence='Original historical figure; not reused as new prediction evidence',interpretation='Historical descriptive analysis only; location reflects pre-existing uncommitted move',limitations='Not directly comparable to frozen lagged predictions',public_candidate=False))
    for r in rows:
        p=ROOT/r['file_path'];assert p.is_file(),p
        with Image.open(p) as im:r['width'],r['height']=im.size
        r['sha256']=sha(p);r['bytes']=p.stat().st_size
    inv=pd.DataFrame(rows);save('complete_figure_inventory.csv',inv)
    text='# Complete Figure and EDA Index\n\nPaths in the CSV are relative to the NBA project root. Original images are not regenerated or moved; only three missing descriptive renderings were added from already-existing quantities (no new model or direction). Public candidates and local historical-only entries are marked separately.\n\n'
    for r in rows:
        text+='## '+r['figure_id']+' — '+r['title']+'\n\n[Actual PNG](../../'+r['file_path']+')\n\n- **Data:** '+r['dataset_scope']+'\n- **Method / Axes:** '+r['method']+'\n- **Numeric Evidence:** '+r['numeric_evidence']+'\n- **Reading:** '+r['interpretation']+'\n- **Limits:** '+r['limitations']+'\n\n'
    # Historical image paths are valid locally but excluded from the new release list.
    write('FIGURE_AND_EDA_INDEX.md',text)
    return inv

def report():
    a=read(OUT/'core_feature_block_results.csv');families=read(OUT/'frozen_model_family_comparison.csv')
    refs=read(OUT/'verified_seven_references.csv')
    t60=read(E2/'T60_full_metrics.csv');t60=t60[t60.model.isin(['T60_F0_matched','T60_F0_plus_separate_status_counts'])]
    annual=read(E2/'salary_concentration_enriched.csv');cor=read(E2/'concentration_win_correlations.csv')
    cases=read(E2/'nba_player_case_studies.csv');players=cases[cases.season_end_year.eq(2025)]
    # Extract this project's own constant explanation; never run the prior fitter.
    tree=ast.parse((ROOT/'document_extension_completion.py').read_text(encoding='utf8'))
    formulas=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FORMULAS' for t in n.targets))
    own_formulas=formulas.replace('## Definitions and Mathematical Formulations','### Extended Feature Definitions').replace('## Injury and Availability','### Injury and Availability').replace('## Metrics and Descriptive Statistics','### Metrics and Descriptive Statistics')
    text='''# Consolidated Research — Formal Study and Post-test Extension

## Research Scope and Evidence Levels

研究問題是：在Historical Performance之外，Team Payroll、位置人數／薪資配置、球星薪資集中程度、實際位置分鐘與賽前傷病資訊，是否提供額外Prediction Value？原Phase1–4已完成；後續40-row外部重現、財務／分鐘／傷病extension亦完成。此次僅重算保存prediction的缺少指標、彙整結果與查證指定七篇文獻，不fit、不調參、不重新預測。

原主模型始終是A Linear Regression/F7與B LDA/F7。正式Temporal Protocol的Validation及Final Test與後續Post-test Exploratory Extension嚴格區分；2024–25早已查看，不能把新features得到的改善包裝成新的獨立confirmatory test。原正式資料／模型／結果及舊報告保留不改。

資料五季2020–21..2024–25，2583 final-roster player-season、150 team-season、6000 Regular Season games，2505 known salaries、78 Unknown（74在2024–25）。Salary basis為已知final-roster年度reference小計，非完整Cap/Dead Cap/cash。原A Train60/Val30/Test30、final refit90；B2460/1230/1230、refit3690。年度features lag一季；B shifted history只使用此前已完成比賽。

''' + own_formulas + '\n\n## Complete Core Results\n\n所有完整家族結果在[Regression CSV](complete_regression_results.csv)及[Classification CSV](complete_classification_results.csv)，共348列（含兩個未fit標記），每列保留公式／模型／樣本／基準各指標／改善量／階段／限制與實際來源路徑。不同scope不可跨表排名。下列只節錄同OLS/LDA的正式F0–F7與核心延伸，不排出事後Test winner。\n'
    for task,metricscols in [('A',['RMSE','MAE','R_squared']),('B',['Log_Loss','Accuracy','ROC_AUC','Brier_Score','Precision','Recall','F1_score'])]:
        for year in [2024,2025]:
            q=a[a.task.eq(task)&a.evaluation_season_end.eq(year)]
            text+=f'\n### Experiment {task} — {year-1}–{str(year)[-2:]}\n\n'+table(q[['feature_block','n_training','n_evaluation']+metricscols+['absolute_improvement','relative_improvement']])+'\n'
    text+='''
### Interpretation of Feature Effects

- 原同模型F7在Final Test不優於F0；這個正式結論不被探索性extension推翻，也不重新選main。
- Top1/3/5在2024–25 A/B均惡化；HHI/Gini僅極小觀測改善，跨季不穩定。Position-specific HHI在2024–25小幅改善，但2023–24反向。
- Lagged G/F實際Position Minutes Share在2023–24及2024–25，A/B方向均改善；2024–25 RMSE0.131047→0.126639（約3.36%），LogLoss0.626310→0.623876（約0.39%）。這是已看Test後的探索結果，沒有獨立顯著性證據。
- Retention的matched F0起始訓練季較晚，2024–25 A Train60、B2460，不能直接與完整F0當同一baseline。其兩季A/B皆未改善matched baseline。
- 薪資vs分鐘scatter僅EDA，不是新「薪資/分鐘」predictor。高薪availability僅reference bounds，完整點特徵未fit，不當零效果模型。

## Frozen Model Family Comparison

以下代表設定事前已凍結，不用Test改選。RF在B的Test可低於LDA/F7，因此不能宣稱簡單模型全面優勝；在A，Linear/F7又低於RF/XGB代表，複雜度沒有必勝保證。

''' +table(families[['experiment','model','feature_set','phase2_validation_RMSE','test_RMSE','test_MAE','test_R_squared','phase2_validation_Log_Loss','test_Log_Loss','test_Accuracy','test_ROC_AUC']])+'\n\n## T−60 Injury Verification and Calibration\n\n'+table(t60)+'\n'
    text+='''
2023–24 Train2419/Eval1198、2024–25 Train3617/Eval1218；同LDA、同common rows、threshold0.5。兩季LogLoss/AUC/Brier改善；2024–25 Accuracy只增加1場，Recall/F1下降、ECE由0.022125升至0.024806，不能宣稱全面改善。少量極端機率bin樣本少，曲線需連同counts閱讀。

傷病source為SportsDataverse/hoopR整理的NBA官方報告；source URL generated filename曾誤標nba_stats_injury_report_YEAR.csv，成功download log實際為injury_report_YEAR.csv。原結果沒有更動，另存correction overlay。報告依Eastern/DST轉UTC，game+team各自取<=T60的最新已存快照；Unknown／Not Yet Submitted／未列示不視Available。所有selected timestamps及兩季最新raw timestamp重查通過，22例官方header/player-status核對是限定抽樣，不代表所有ID或全隊submission完整。

![T60 Calibration](../../results/extension_completion_20261212_v2/figures/T60_calibration.png)

## External Experiment Reproduction

所謂40組是40個task×feature×evaluation-year結果列，含minutes、retention與injury，不是40種獨立財務模型。全部成功執行；40/40 primary Loss與樣本數吻合，39/40 all-reported metrics吻合。一個2023–24 B/F0_retention_matched AUC原0.702676498、raw-input重播0.7026751656828691（約1.33e−6），LogLoss及Accuracy吻合。近ties敏感性符合差異量級，但平台環境不完整，不能證明唯一根因；不改機率或降低驗收標準。

Minutes4/4與其Coverage可重現；Retention8/8 primary Loss、7/8 full-reported-metric rows。原injury4/4 full metrics重現：2023–24 Train2422/Eval1195，LL0.628970816→0.616945490；2024–25 Train3617/Eval1219，0.626827097→0.620504595。其T0為嚴格report<tipoff、global game timestamp及Out/Doubtful合併，與T60 per-team／separate counts來源、cohort、時間定義不同，不橫比Loss。

Parquet reader已補pyarrow26.0.1 cp314 Windows wheel，8/8檔可讀、pip check通過；其他既有套件未變。原外部CLI未直接執行；審查後只採本地hash相符inputs與受限pure functions。原六檔沒有明確再散布授權，留本地不進建議Commit。重現不代表其所有可用性／財務口徑假設都被接受。

## Salary Concentration and Real Cases

''' + table(annual[annual.season_end_year.eq(2025)&annual.team_name.isin(['Golden State Warriors','Phoenix Suns','Oklahoma City Thunder','Boston Celtics'])][['team_name','payroll_reference_subtotal','salary_player_coverage','top1_salary_share','top3_salary_share','top5_salary_share','hhi','normalized_hhi','gini','winning_percentage']])+'\n\n'+table(players[['player_name','team_name','player_salary','player_team_salary_share','player_guard_salary_share','player_forward_salary_share','minutes_share','winning_percentage']])+'\n'
    text+='''
2024–25 Curry reference55,761,216，known team subtotal176,714,384，guard allocation83,433,743；team share31.5544%、guard內66.8329%。2023–24同team actual minutes share12.2115%；2024–25缺精確同季Parquet保留NA，不能拿lagged minutes當當季觀測。其他球員若混合位置按fractional allocation，不重複計整筆薪資。

相近payroll案例按同季known subtotal差<=5%、再依HHI差排序，不按勝率挑樣本。2021–22 DAL/HOU皆完整salary coverage：136,757,605／131,267,550，HHI0.110178／0.206123，WP0.634146／0.243902。這不是控制其他混淆因素的causal matching。

2024–25 PHI/GSW/PHX集中度較高；CHI/DET/ORL/OKC較低，但CHI並非高勝率，GSW/PHX亦不同戰績，故不作「分散越好」斷言。五季各30隊的分季相關如下：

''' +table(cor[cor.feature.isin(['top1_salary_share','top3_salary_share','top5_salary_share','hhi','gini'])][['season_end_year','feature','n','pearson','spearman']])+'\n'
    text+='''
2023–24較高集中度的正相關沒有在2024–25重現。相關性、有限樣本模型預測與因果效果是三個問題；不能用同季r證明下一季增量，也不能把探索性下降稱顯著。

![Concentration Correlations](../../results/extension_completion_20261212_v2/figures/concentration_correlations.png)

## Literature and External Analytics

七個指定DOI皆有對應書目；[完整查證](SEVEN_REFERENCES_VERIFICATION.md)列作者／標題／年／Dataset／Method／Findings／讀取範圍與修正。Katayama全文未取得，具體季數與完整結果保持未確認；不能以二手summary補成已讀結論。Mukherjee卷期年2019與線上2018-12-03並存，不是把2019直接改成錯誤。Sarlis完整作者含Vasilis Chatziilias；Gneiting/Raftery採2007卷期而非較晚網頁上架時間。

Mukherjee的pairwise prior shared success與本研究retained minutes不同；Sarlis的injury-performance分析不證明本研究T60 predictive improvement；Gneiting/Raftery支撐proper probability scores，不保證有限sample的改善顯著；Tashman區分更新inputs與重新估計parameters，本研究B在季內只更新歷史而保持模型固定。

新增文獻維持限定範圍：Simmons/Berri expected vs conditional dispersion、Kim等不同minutes cohort、Pradhan/Leshchinskii luxury-tax mixed models、Papadaki/Tsagris salary-share RF、Yeh/Rice/Dubin live probability evaluation、Rios等長序列LSTM。只讀Abstract的研究不補想像的資料切分。Ouyang等quarter/full-game features是in-game/post-game，不與T60直接按Accuracy排名。NBA Continuity Rankings是描述性背景；ESPN文章不是共同樣本benchmark，BPI官方頁受驗證限制，沒有歷史共同預測可比。既有additional sources和差異見[外部比較](EXTERNAL_BENCHMARKS.md)。

## Research Limitations and Reproducibility

僅五個source seasons、一個原Final Test季，A僅30隊，B具dyadic/time dependence，沒有可移植的iid CI/p-value。多個探索blocks存在事後比較optimism，未據此改正式main或繼續搜參。缺薪資會改known denominator、final roster非逐場在隊、Unknown status非健康，published salary reference不保證nominal/base/cap/cash。完整salary-weighted availability沒有可靠point features，2024–25同季exact minutes沒有來源，reference bounds不可當完整Payroll界限。此限制不以新增大規模收集修補。

Windows既有.venv-nba、CPU1、seed42，套件精確版本在根目錄requirements；原科學manifest不改。此次630個extension metric cells直接用保存predictions重算，含新整理R-squared，不fit不predict；433份文件／程式／CSV／JSON／圖檔完整讀取或metadata/hash inventory，圖像解讀另以代表圖目視。新的完整結果表348列，原凍結scores／inputs／six external originals均保留。Public scope只含自有文件／程式與aggregate summaries，不散布外部六檔、逐筆預測、個別資料集、cache或教材。

完整數值與公式欄位見[Table Dictionary](TABLE_DICTIONARY.md)，圖表逐項見[Figure and EDA Index](FIGURE_AND_EDA_INDEX.md)，來源原路徑保留於CSV供本機追溯；來源未授權者不保證乾淨clone可完整重播。AI協助程式、整理、核對與選段查證，不替代實際數值或人類判讀；不公開聊天紀錄或內部指令。本輪不製作任何投影片／講稿，不Commit或Push。
'''
    write('CONSOLIDATED_RESEARCH.md',text)
    # Integrate substantial content into the maintained standalone report, not
    # just append another navigation-only summary. Preserve its 18 formal chapters.
    p=ROOT/'RESEARCH_REPORT.md';original=p.read_text(encoding='utf8')
    backup=PRIVATE/'RESEARCH_REPORT_before.md'
    if not backup.exists():backup.write_text(original,encoding='utf8')
    s=original.split('## Post-test Exploratory Extension — Verification Completed 2026-12-12')[0]
    s=s.replace('**Comprehensive Research Report** · 2026-12-07','**Comprehensive Research Report** · Formal study 2026-12-07 · Consolidated 2026-12-12')
    s=s.replace('定位為Retrospective Out-of-sample Prediction，不是causal effect或已證歷史賽前部署。','定位為Retrospective Out-of-sample Prediction，不是causal effect或已證歷史賽前部署。後續探索性extension中，lagged Position Minutes Share在A/B、T−60 Injury Information在B，均在兩季primary Loss上有方向一致的觀測改善；薪資集中度增量較小且不穩，不作新獨立Confirmatory聲明。',1)
    def link(m):
        ref=m.group(1)
        if '://' in ref or ref.startswith('#'):return m.group(0)
        return ']('+os.path.relpath((OUT/ref).resolve(),ROOT).replace('\\','/')+')'
    body=re.sub(r'\]\(([^)]+)\)',link,text)
    p.write_text(s+'\n## Integrated Extension Research and Final Consolidation\n\n'+body.replace('# Consolidated Research — Formal Study and Post-test Extension','### Consolidated Evidence',1),encoding='utf8')

def main():
    figs=figures();report()
    # Only own narrative from prior review is retained. All local row-level links
    # are removed from the new public narrative, not from its archived original.
    text=(E2/'LITERATURE_REVIEW.md').read_text(encoding='utf8')
    start=text.index('## Salary Dispersion, Superstars and Financial Structure')
    text=text[start:]
    text=re.sub(r'\[([^\]]+)\]\((?!https?://)([^)]+)\)',r'\1 (local archived source)',text)
    write('ADDITIONAL_LITERATURE.md','# Additional Literature — Preserved Reading Scope\n\nOriginal seven references are now explicitly verified in [Seven References](SEVEN_REFERENCES_VERIFICATION.md); the earlier missing-list statement is superseded.\n\n'+text)
    ext=(E2/'EXTERNAL_MODEL_COMPARISON.md').read_text(encoding='utf8')
    ext=ext.replace('(LITERATURE_REVIEW.md)','(ADDITIONAL_LITERATURE.md)')
    write('EXTERNAL_BENCHMARKS.md',ext)
    print('Prepared standalone consolidation and',len(figs),'figure entries; three descriptive plots only, no fit')

if __name__=='__main__':
    with threadpool_limits(1):main()
