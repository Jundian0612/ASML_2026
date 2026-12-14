from common import *
from ternary_plots import FIGURES

def write_report(dev,models,minutes,profiles,scenarios,ranges,agreement,comparison):
    a=scenarios[(scenarios.task=='A')&(scenarios.profile_id=='reference')&scenarios.model.isin(MAIN_A)&scenarios.scenario_id.isin(list('ABCD'))]
    b=scenarios[(scenarios.task=='B')&(scenarios.profile_id=='reference')&scenarios.model.isin(MAIN_B)&scenarios.scenario_id.isin(list('ABCD'))]
    def summary(d):
        p=d.pivot(index='model',columns='scenario_id',values='prediction')*100
        return p.reset_index().rename(columns={c:c+' (%)' for c in 'ABCD'})
    masks=scenarios[scenarios.model.isin(['Linear Regression','LDA'])&scenarios.profile_id.eq('reference')&scenarios.scenario_id.isin(list('ABCDEF'))][['task','scenario_id','g','f','c','supported','within_observed_ranges','in_composition_hull','composition_nn_distance','joint_nn_distance']]
    specs=pd.read_csv(OUT/'model_reuse_audit.csv');analytic=pd.read_csv(OUT/'analytical_pipeline_verification.csv');coef=analytic.iloc[0]
    slope=pd.DataFrame([{'replacement':name,'raw_scale_slope':coef.beta_guard_raw-coef.beta_forward_raw if name=='Forward to Guard' else coef.beta_guard_raw if name=='Center to Guard' else coef.beta_forward_raw,'prediction_change_for_5pp_pp':5*(coef.beta_guard_raw-coef.beta_forward_raw if name=='Forward to Guard' else coef.beta_guard_raw if name=='Center to Guard' else coef.beta_forward_raw)} for name in PATHS])
    save('linear_replacement_effects.csv',slope)
    latest=[dict(profile_id=k,source_season=r.feature_season,team_name=r.team_name,previous_wp=r.lag_winning_percentage,payroll_ratio=r.lag_payroll_ratio,team_payroll_reference=r.lag_team_payroll,guard_share=r.lag_guard_roster_proportion,forward_share=r.lag_forward_roster_proportion,center_share=r.lag_center_roster_proportion,guard_salary_share=r.lag_guard_salary_share,forward_salary_share=r.lag_forward_salary_share) for k,r in profiles['A'].items()]
    ref=pd.DataFrame(latest);save('annual_reference_profile_summary.csv',ref)
    tablebudget=ranges[(ranges.task=='A')&ranges.model.isin(MAIN_A)&ranges.profile_id.str.startswith('budget')][['profile_id','model','supported_points','supported_min','supported_max','supported_prediction_range']]
    statuses=scenarios[scenarios.profile_id.eq('reference')&scenarios.scenario_id.isin(list('ABCD'))]
    qrefs=profiles['A']['reference'];brefs=profiles['B']['reference']
    rangesummary=ranges[(ranges.profile_id=='reference')&ranges.model.isin(MAIN_A+MAIN_B)]
    s=r'''# Experiment C — Roster Composition Scenario and Sensitivity Analysis

## 1. Research Motivation

Formal A/B 與 Feature Ablation 已完成；本研究改問「固定已擬合模型與其他輸入，改變位置配置時，模型輸出如何反應」。所有結果為 **Post-test Exploratory Model-based Scenario Analysis**，不新增獨立 Confirmatory Test，不識別 Causal Effect，不代表真實最適陣容或可完成的交易方案。原正式主模型仍為 Linear Regression/F7 與 LDA/F7。

## 2. Research Questions

RQ-C1：固定財務與歷史表現後，配置造成多少模型預測差？RQ-C2：OLS／RF／XGBoost 是否一致？RQ-C3：Budget 是否改變反應？RQ-C4：實際球隊是否不同？RQ-C5：Roster 與 Minutes 表示的敏感度如何？RQ-C6：固定對手後，Home Win Probability 如何變化？

## 3. Mathematical Framework

對 $q=(RC_G,RC_F,RC_C)$，要求非負且三者和為1。以已凍結模型 $\hat f$，固定其餘 Features $z$，比較

$$\Delta\hat y(q;q_0,z)=\hat f(q,z)-\hat f(q_0,z).$$

本次 `difference` 為 Scenario−Reference，正值表示模型輸出增加；`difference_pp=100×difference`。不是 Loss Improvement，更不能和原 Baseline Loss−Extended Loss 混用。

OLS 的原始尺度係數為 $\beta_k^{raw}=\beta_k^{scaled}/scale_k$。因此

$$\Delta\widehat{WP}=\beta_G^{raw}\Delta RC_G+\beta_F^{raw}\Delta RC_F.$$

F→G 固定C時，斜率為 $\beta_G^{raw}-\beta_F^{raw}$；C→G與C→F分別為 $\beta_G^{raw}$、$\beta_F^{raw}$。Center是省略分量，不是三者可各自獨立增加。所有主要預測均直接通過原始 Pipeline；解析式只作獨立核對。

## 4. Scenario Definitions

A：6/6/3；B：8/4/3；C：4/8/3；D：6/4/5，均為15個位置槽。E：6.5/5.5/3；F：5.5/6.5/3，可由一名G-F球員各配置半個位置槽構成。這是Fractional Allocation的抽象組合，不是完整球員名單。所有定義與原始G/F/C權重相容，未修改球員位置資料。

## 5. Fixed-feature Design

Reference優先選擇Development的實際聯合Feature Row，而非拼湊逐欄Median；Budget僅改同一Reference的Payroll Ratio至Development P25/P50/P75，其他模型輸入不變。Team-specific使用最新Development Target2023–24的Source2022–23，GSW／PHX／OKC／BOS不混季。B固定實際比賽其餘資訊與對手，只改Home Composition並重算差值。

## 6. Model Configurations

重用七個A/F7及九個B/F7原Phase3模型。注意RF Regressor/F7為depth2，XGBoost Regressor/F7為depth1；不能拿原家族代表F5／F1冒充F7。SVM沿用儲存的時間分離sigmoid calibration，輸出Probability而不是Margin。F7的A六個Features與B十二個Features完全按原欄位順序。

必要的兩個Minutes OLS／LDA只按既有F0+Minutes設定，以Development90／3690重新擬合；沒有Search，沒有Test fit。Minutes模型沒有Payroll或Position Salary Share，故其敏感度不構成固定其他所有Features的純Feature Effect。

## 7. Historical Support

支持範圍同時要求：合法Simplex、三位置觀測範圍、Composition Convex Hull、Composition近鄰距離，以及完整Feature Vector近鄰距離。距離以Development專用Diagnostic Standardization計算，閾值是Leave-one-out NN距離P95；不取代模型Scaler、不依Scenario輸出改門檻。B另查Home年度Features的聯合支持。

各模型在相同Profile使用相同Mask；位於Composition Hull不代表完整輸入合理。灰區為Extrapolation，仍保存原模型輸出但不作建議。Support並非簽約可行性的機率，也不涵蓋未觀測合約／能力／名單限制。

## 8. Ternary Plot Interpretation

Guard為左下、Forward右下、Center頂點。$x=F+C/2$，$y=\sqrt{3}C/2$。2% Simplex、15-slot整數與半slot網格的數值全部保存。圖上顏色為實際2%格點模型輸出，沒有Gaussian Surface、插值或Tree Smoothing。共同Color Scale供同任務模型比較；差值圖以0為中心。星號是實際Reference，Scenario標籤的*表示Extrapolation。

## 9. Regression Results

以下為主Reference的實際預測（百分比，不是改善百分點）：

'''+table(summary(a))+r'''
解析式替換結果（+5個百分點的配置替換）：

'''+table(slope)+r'''
## 10. Classification Results

以下為固定實際比賽及Away配置後的Home Win Probability，不是下一季WP：

'''+table(summary(b))+r'''
## 11. Sensitivity Analysis

ICE採三種守恆路徑F→G、C→G、C→F，delta為−15至+15個百分點、間距1個百分點；只展示合法且通過支持Gate的點。A使用90個Development Profiles，B以Seed42從每季每個Home Team抽一個完整輸入比賽，共90。取樣不用結果。紅色Balanced Mean僅使用在預先固定±5pp區間全程受支持的同一組Profiles，避免改變樣本組成後誤認曲線為平均效果；缺少可用Profiles時保留NA。

Tree／KNN只畫實際預測點，不將離散反應平滑成不存在的函數。`sensitivity_results.csv`保存+5pp所有模型與Profiles，包括不支持標記；`average_scenario_responses.csv`同時保存每點N及Balanced Cohort N。

## 12. Cross-model Comparison

相同支持網格的Spearman如下；若模型在區域內為常數，Correlation不定義而留NA，不補0。Across-model Prediction Spread只是不同模型的差異，不是Statistical CI。

'''+table(agreement[agreement.profile_id.eq('reference')])+r'''
主Reference的支持區域內預測範圍如下。此處只描述固定模型，不把最大點稱為實際最佳陣容：

'''+table(rangesummary[['task','model','supported_points','supported_min','supported_max','supported_prediction_range']])+r'''
## 13. Research Findings

實際Reference資訊如下：

'''+table(ref[ref.profile_id.isin(['reference','GSW','PHX','OKC','BOS'])])+r'''
三個Budget層級的實際支持域與預測範圍：

'''+table(tablebudget)+r'''
Roster與Minutes的共同Profile支持樣本比較如下。Minutes固定原Unknown，三元坐標是其餘質量的條件化G/F/C，原模型輸入回乘 $(1-U)$；分母不變、沒有刪掉Unknown：

'''+table(comparison)+r'''
各代表情境的支持狀態如下；沒有通過的仍是實際運算結果，但不當成可靠建議：

'''+table(masks)+r'''
## 14. Limitations and Methodological Connection

本分析補足原F0/F2或F5/F7的Ablation：Ablation問Out-of-sample Loss有無改善，Scenario問固定估計器對輸入變化的反應，兩者不直接識別Causal Effect。OLS在固定Feature Set內沒有Budget×Composition交互作用；若其不同預算可見範圍不同，是支持域不同，不是學到非線性交互作用。LDA／Logistic的log-odds為線性，而Probability可能因Reference baseline不同呈現不同差值；這也不是自動存在log-odds interaction的證據。

年度Payroll是final-roster已知薪資參考小計，非完整Cap／Cash／Dead Cap；固定Position Salary Shares同時改人數配置，並不保證有實際球員可滿足。Reference人數未固定15時，15-slot Scenario只指定相同比例，不意味真的從原名單交易到15人。Source Vintage及game-date membership限制仍存在。Scenario非新的模型評估，不新增Test RMSE或Accuracy排名。

Katayama／Kim提醒Cohort改變會改變薪資分散的解釋；Mukherjee的Shared Success不同於人數配置與Retention；Horvat的Prediction Horizon與模型更新不同；Sarlis的歷史傷病分析不證明本次配置可得或可干預。ESLII提供統計學習與模型解釋框架。細節沿用既有Critical Review，不將不同目標視為他人研究缺陷。

補充來源僅查閱Abstract：[Goldstein et al., ICE](https://arxiv.org/abs/1309.6392)說明個別條件反應可揭露平均曲線遮蔽的異質性；[Apley & Zhu, ALE](https://arxiv.org/abs/1612.08468)提醒相依Features下傳統PDP的外插風險。本研究實作的是受Composition與Joint Support約束的Scenario／ICE，**沒有聲稱已實作ALE或其推論**。

## 15. Reproducibility and Figure Index

環境為既有Windows .venv-nba、CPU1、Seed42，套件版本與輸入SHA見`experiment_manifest.json`。16個原模型只讀；Minutes兩個新模型只存本次models。原始資料／模型／結果與既有Git變更均保留；不Commit或Push。無新調參、Test擬合、WSL、GPU或新大型資料收集。

程式分為Model Reuse/Refit、Scenario、ICE、Ternary、Report及獨立Verification；執行入口為`scripts/run_experiment_c.py`。為避免覆寫，完整重現使用新的Run ID；例如從Repository根目錄設定`NBA_SCENARIO_RUN_ID=roster_scenario_analysis_20261214_reproduction1`後，以既有.venv-nba執行原Run的入口。歷史原始檔仍須合法可得。

每張主要圖均附PNG300dpi及向量PDF；[Figure Index](FIGURE_INDEX.md)說明問題、固定／改變的變數、顏色、解讀及限制，`figure_index.csv`保存確切路徑。不能把給其他文件工具使用的圖檔，視為本Session已製作簡報。
'''
    s=s.replace('$',' $') if False else s
    markdown('ROSTER_SCENARIO_ANALYSIS.md',s)
    figdf=pd.DataFrame(FIGURES);save('figure_index.csv',figdf)
    ftext='# Experiment C Figure Index\n\nAll PNGs are300dpi; matching PDFs are vector outputs. No slides were created.\n\n'
    for row in figdf.itertuples():
        ftext+=f'## {row.figure_id} — {row.title}\n\n[PNG]({row.png}) · [PDF]({row.pdf})\n\n- **Question:** {row.purpose}\n- **Fixed:** {row.fixed_features}\n- **Changed:** {row.changed_features}\n- **Color / values:** {row.prediction_source}\n- **Interpretation:** {row.interpretation}\n- **Limits:** {row.limitations}\n\n'
    markdown('FIGURE_INDEX.md',ftext)
    markdown('DATA_DICTIONARY.md',r'''# Experiment C Data Dictionary

- `task`: A next-season winning percentage; B home-win probability.
- `profile_id`: actual reference, fixed-ratio budget, or same-source team reference.
- `scenario_id`: Reference/A/B/C/D/E/F; abstract15-slot proportions, not real transactions.
- `g,f,c`: legal roster proportions; for minute grid these are conditional proportions of non-Unknown mass.
- `prediction`: actual frozen-pipeline value; A unclipped, B calibrated probability where applicable.
- `reference_prediction`: unchanged actual-profile prediction under that same model.
- `difference`, `difference_pp`: Scenario−Reference; pp=100×difference, not relative percent and not a loss improvement.
- `supported`: intersection of simplex/range/hull/composition-NN/full-feature-NN, plus B home annual joint support.
- `extrapolation`: not supported, never treated as feasible recommendation.
- `composition_nn_distance`, `joint_nn_distance`: Development-standardized Euclidean distance to nearest recorded vector; thresholds=P95 LOO.
- `leaf_change_fraction`: fraction of trees/leaves changed relative to reference; no claim of importance or causal effect.
- `knn_changed_fraction`:1−neighbor overlap/k.
- `delta`: raw roster replacement; for minutes it is conditional replacement, raw change=(1−U)delta.
- `balanced_mean_difference_pp`: fixed-profile cohort supported throughout±5pp; other deltas NA.
- `spearman`: common supported grid rank correlation; constant outputs NA.
- `model_prediction_spread`: disagreement, not CI.
- `unknown_share`: fixed original Unknown minutes; raw G+F+C+Unknown=1.

Row-level scenario/ICE files are derived model evaluations, not new observed NBA data. Existing ownership, source-license, snapshot-vintage and salary-definition limitations still apply. No missing salary is imputed to0.
''')
    return dict(reference_a_row_id=qrefs.row_id,reference_b_game_id=brefs.game_id,main_regression_scenarios=a.to_dict('records'),main_classification_scenarios=b.to_dict('records'),linear_guard_raw=float(coef.beta_guard_raw),linear_forward_raw=float(coef.beta_forward_raw),max_analytic_error=float(analytic.absolute_error.max()),figure_count=len(FIGURES))
