# NBA Payroll and Roster Research Status

> 交接文件：ASML_2026 / NBA payroll-roster project  
> 最近更新：2026-11-29（依使用者授權整理 GitHub 交付版本；未開始新模型訓練）。  
> 更新依據：目前專案內的程式、Notebook、CSV、圖表與已保存的 Notebook outputs。  
> 狀態標記：**已完成** = 已有程式/資料/執行結果；**初步結果** = 已計算但仍屬描述性或 in-sample 證據；**規劃中** = 尚未實作；**待驗證** = 需要新的檢查或外部驗證。

## 1. Research Objective

研究薪資總額相對於 salary cap、球員位置組成、各位置薪資分配與 NBA 球隊勝率之間的關聯。研究同時保留兩個分析層級：

1. `team-season` 層級：解釋一季一隊的 `win_pct`，以描述性相關、OLS 與季別控制 OLS 為主。
2. `game-level` 層級：以單場例行賽勝負作為分類目標，保留 payroll/roster 的 team-season 特徵及兩隊差值，供後續 out-of-sample 分類模型使用。

本研究只主張關聯，不把薪資、陣容或模型係數解釋為因果效果。

## 2. Dataset and Data Sources

### 主要資料

- `data/raw/team_season_results.csv`：Basketball-Reference standings，欄位為 `season`, `team`, `wins`, `losses`；目前 180 筆，涵蓋 2020-21 至 2025-26 的六個 season-team 集合。
- `data/raw/player_salary_positions_bref.csv`：Basketball-Reference roster/salary extract；保留作為稽核資料，可能因 rate limit 而不完整。
- `data/raw/player_salaries_external_source.csv`：下載的公開完整薪資歷史來源。
- `data/raw/player_salaries_external.csv`：從公開 HoopsHype-derived CSV 篩選出的分析 season 薪資資料，用於完整 payroll totals；不是 NBA 官方 tax accounting。
- `data/raw/player_salary_positions.csv`：external salary rows 與 B-Ref position 的合併結果；position 只在本地 B-Ref roster 有 match 時附上。
- `data/raw/salary_caps.csv`：season salary cap；現有檔案有 7 筆（含 2019-20），主分析使用 2020-21 至 2024-25 的 cap values。2025-26 cap 設為官方公布的 `$154,647,000`。

### 來源與下載設計

- standings 與 roster positions 的主要來源為 Basketball-Reference。
- 完整薪資總額採公開 HoopsHype-derived dataset（Hugging Face URL 定義於 `collect_bref_data.py`），因 B-Ref team-page requests 曾遭 rate limit。
- `data/cache/basketball_reference/` 保存已下載 HTML；collection script 不覆寫既有 cache。
- 預設研究樣本曾定義為 2020-21 至 2024-25，但目前 position variables 完整且實際分析的是 2020-21 至 2023-24 四季；2024-25/2025-26 不應直接加入模型。

## 3. Data Collection

**已完成：** `collect_bref_data.py` 會收集 standings、B-Ref roster/salary tables，以及 external salary CSV，並將 B-Ref 結果與 external salary 結果分開保存。程式對 B-Ref 採 cache、等待與 retry，沒有把缺資料默認成零。

**已完成：** `collect_per_game_data.py` 從 B-Ref monthly schedule pages 建立 2020-21 至 2023-24 的例行賽 game-level data；只保留 regular-season end date 前的比賽，並排除 2023-24 NBA Cup championship（standings 不計入該場）。

**待驗證：** 若重新收集資料，需保存 source URL、下載日期、資料版本，並重新檢查完整性、team names、salary definitions 及 B-Ref rate-limit 造成的缺漏。

## 4. Data Preprocessing

- 將 wins/losses 計算為 `win_pct = wins / (wins + losses)`。
- 將 salary 轉為 numeric，篩選指定 seasons，並移除缺少 season/team/player/salary 的 salary rows。
- 以 canonical NBA team names 統一 team labels，避免 standings 的 division/conference subtotal 被當作球隊。
- 以 `season` + `team` 合併 standings、payroll、salary cap、position counts 與 position salary shares。
- 主分析使用 complete-case：`win_pct`, `payroll_ratio`, 三個 roster shares、三個 salary shares 均不缺失；得到 120 筆 team-season。
- 目前檢查：120 筆無 duplicate `season`-`team`、無缺值，roster position shares 每列加總約等於 1（最大浮點誤差約 `1.11e-16`）。
- 薪資 shares 加總不一定等於 1：目前 median deviation 約 `0.158`、最大 `0.781`，原因是 salary totals 仍包含沒有 B-Ref position match 的球員，而 position salary shares 只對可辨識 position 的球員計算。這是已知資料問題，不可當作已通過的 compositional check。

## 5. Feature Engineering

Team-season features：

- `total_payroll`：該隊該季 external salary rows 的 salary sum。
- `salary_cap`：該 season cap。
- `payroll_ratio = total_payroll / salary_cap`。
- `guard_pct`, `forward_pct`, `center_pct`：position-group player count / 可辨識 position player count。
- `guard_salary_pct`, `forward_salary_pct`, `center_salary_pct`：position-group salary / `total_payroll`。
- position labels 依現有資料簡化為 Guard、Forward、Center；hybrid position 與 two-way contract 的規則尚未做 sensitivity analysis。

Game-level features：

- 每場以字母序決定 `team_A` 與 `team_B`，避免主客場方向造成不一致。
- `A_win` 為 team_A 是否獲勝，`A_home` 為 team_A 是否主場。
- 對兩隊附加上述 payroll、cap、roster share、salary share，並建立 A-minus-B 的 `*_diff`。
- 沒有把 final season `win_pct` 放入 game-level predictor，避免直接使用賽季最終結果造成 outcome leakage。

## 6. Exploratory Data Analysis (EDA)

**已完成：** 以一個點代表一個 team-season（Figure 2 為一個代表 season）檢視 payroll、roster composition、salary allocation、correlation 與跨 season 關係。

目前 120 筆樣本的 `payroll_ratio`：mean `1.2121`、SD `0.1546`、min `0.7297`、median `1.2077`、max `1.5922`。

**初步結果：** `payroll_ratio` 與 `win_pct` 的 Pearson correlation 為 `r=0.466`, `p=8.17e-08`；forward salary share 為 `r=0.373`, `p=2.77e-05`。這些是 pairwise association，position shares 的和約束與 omitted variables 仍需考慮。

## 7. Team Payroll and Payroll Ratio

`total_payroll` 使用 external salary source 的 salary sum；`payroll_ratio` 用 salary cap 標準化，讓不同 season 的 nominal salary 能比較。

**已完成：** payroll ratio 已進入 team-season analysis、OLS、season-controlled OLS、logistic regression 與 game-level A/B differences。

**初步結果：** payroll ratio 與 winning percentage 呈正向關聯；單變量 Figure 5 另外以 `win_pct ~ payroll_ratio` 的 residual 定義 payroll efficiency，正 residual 代表實際勝率高於 payroll-only model 的預測。這不是 causal efficiency 或球隊價值的正式估計。

## 8. Roster Position Composition

Roster composition 以 Guard/Forward/Center 的球員數比例表示，三者合計 1。Figure 2 顯示 2021-22（若該季存在）各隊位置組成；Figure 3 顯示各位置比例與 `win_pct` 的 marginal relationships。

**研究決策：** OLS 不同時放入三個 position shares；以 Center 為 reference，只放 `guard_pct` 與 `forward_pct`，避免與 intercept 產生 perfect multicollinearity。

## 9. Position Salary Share

salary share 以 position-group payroll 除以完整 `total_payroll`，分別為 guard/forward/center salary share。Figure 4 檢查 salary allocation 與 winning percentage 的 marginal association。

**重要限制：** 因 position match 不完整，三個 salary shares 目前可能不加總為 1；因此不可把它們當成完美 compositional vector，也不能忽略未辨識 position 的薪資。

## 10. Linear Regression

**已完成：** 兩個 OLS model，response 都是 `win_pct`：

1. Position-composition model：`win_pct ~ payroll_ratio + guard_pct + forward_pct`，Center share 為 reference。R² `0.263`，adjusted R² `0.244`；`payroll_ratio` coefficient `0.420993`, `p=5.997e-08`；guard/forward coefficients在目前樣本未達顯著。
2. Salary-allocation model：`win_pct ~ payroll_ratio + guard_salary_pct + forward_salary_pct`，歷史設計省略 Center salary share；因 salary shares 合計不足 1，不能視為單純以 Center 為 reference 的 compositional contrast。R² `0.288`，adjusted R² `0.269`；`payroll_ratio` coefficient `0.331479`, `p=3.80e-05`；`forward_salary_pct` coefficient `0.302719`, `p=0.001017`。

**已完成的敏感度分析：** season-controlled position model `win_pct ~ payroll_ratio + guard_pct + forward_pct + C(season)`；R² `0.266`、adjusted R² `0.228`，`payroll_ratio` coefficient `0.422379`, `p=8.46e-08`。

**初步結果：** payroll association 在加入 season indicators 後方向與大小相近。這仍是 observational association，不代表 payroll causes wins。

## 11. Logistic Regression

**已完成但屬初步/in-sample：** 將 `winning_team = 1` 定義為 `win_pct >= 0.5`，使用 predictors `payroll_ratio`, `guard_pct`, `forward_pct` 的 `statsmodels.Logit`。

- `payroll_ratio` coefficient `9.085291`, `p=0.000018`。
- `guard_pct` coefficient `-2.757242`, `p=0.439922`。
- `forward_pct` coefficient `3.631015`, `p=0.310672`。
- pseudo R² `0.221`。

目前是同一批資料上的描述性 fit，尚未做 train/test split、cross-validation、校準或真正 out-of-sample performance 評估。

## 12. Random Forest

**正式研究模型規劃中，尚未實作。** 既有 NBA Notebook、scripts 與 saved outputs 沒有 Random Forest 研究模型、參數、feature importance 或 evaluation result。新環境的 classifier／regressor 已通過合成資料 CPU smoke tests（見第 22 節）；這不是 NBA 研究結果，不得將既有結果歸因於 Random Forest。

後續可在 game-level dataset 以 A/B feature differences、`A_home`、season-aware split 建立分類器；需先明確選擇 split strategy、random seed、class balance、feature set 與是否加入 team/season controls，並預先記錄決策。

## 13. XGBoost

**正式研究模型規劃中，尚未實作。** 新環境已安裝 XGBoost `3.4.1`，classifier／regressor 已通過合成資料 CPU smoke tests（見第 22 節），但尚無 NBA XGBoost 研究結果。後續必須檢查 feature availability 與 temporal leakage，並以與 Logistic Regression／Random Forest 相同的 evaluation protocol 比較。

## 14. ROC Curve and AUC

**已完成但屬初步/in-sample：** logistic model 以 predicted probabilities 建立 ROC points，Figure 9 顯示 ROC curve；保存的 in-sample AUC 為 `0.812`。

這個 AUC 只描述模型在目前 120 筆資料上的 ranking，不能當作泛化預測能力。後續需使用 train/test 或 cross-validation，並固定 split at season 或 game chronology，避免同一 team-season 的資訊同時洩漏到 train 與 test。

## 15. Evaluation Metrics

目前已保存/報告：

- OLS：coefficient、standard error、t statistic、p-value、95% CI、R²、adjusted R²。
- Logistic：coefficient、standard error、z statistic、p-value、95% CI、McFadden pseudo R²。
- ROC：in-sample ROC curve 與 AUC。
- Diagnostics：residual-vs-fitted、normal Q-Q plot，以及最大 absolute residuals。
- Data quality：duplicate count、missing count、share-sum deviation、payroll-ratio summary。

尚未完成：classification accuracy、precision、recall、F1、log loss、Brier score、calibration、out-of-sample ROC-AUC、cross-validation uncertainty、Random Forest/XGBoost comparison。

## 16. Team-season 與 Game-level Dataset 的差異

| 面向 | Team-season | Game-level |
|---|---|---|
| 觀測單位 | 一隊一季 | 一場例行賽，兩隊一列 |
| 目前資料量 | 120 rows，2020-21 至 2023-24，30 隊 × 4 季 | 4,770 games，四季 |
| target | `win_pct`（連續）或 `winning_team`（季末 threshold） | `A_win`（單場二元） |
| payroll/roster | 單隊 season features | A 隊、B 隊 features 及 A-minus-B differences |
| 方向性 | 不涉及主客場 | `team_A` 按字母序固定，另有 `A_home` |
| leakage 風險 | final `win_pct` 是 target，不能作 predictor | 不使用 final season `win_pct`；仍需考慮 season-level feature 對每場重複與 temporal leakage |
| 適用模型 | 描述性 OLS、season-controlled OLS、季末 logistic | 後續 game-level logistic/RF/XGBoost 與 out-of-sample evaluation |

Game-level 檔案由 2020-21（每隊 72 場）及後三季（每隊 82 場）組成；2023-24 NBA Cup championship 已排除。

## 17. 已完成的研究結果及所有圖表

目前已存在的研究圖表：

1. [figure_1_payroll_vs_win_pct.png](../figures/figure_1_payroll_vs_win_pct.png)：payroll ratio vs winning percentage。
2. [figure_2_roster_composition.png](../figures/figure_2_roster_composition.png)：代表 season 的 roster position composition。
3. [figure_3_position_composition_vs_win_pct.png](../figures/figure_3_position_composition_vs_win_pct.png)：position shares vs winning percentage。
4. [figure_4_salary_allocation_vs_win_pct.png](../figures/figure_4_salary_allocation_vs_win_pct.png)：position salary shares vs winning percentage。
5. [figure_5_payroll_efficiency.png](../figures/figure_5_payroll_efficiency.png)：2023-24 payroll-only residual efficiency。
6. [figure_6_correlation_heatmap.png](../figures/figure_6_correlation_heatmap.png)：main numeric variables correlation heatmap。
7. [figure_7_multiseason_payroll_relationship.png](../figures/figure_7_multiseason_payroll_relationship.png)：各 season payroll-performance scatter/fitted lines。
8. [figure_8_regression_diagnostics.png](../figures/figure_8_regression_diagnostics.png)：residual-vs-fitted 與 Q-Q plot。
9. [figure_9_logistic_roc_auc.png](../figures/figure_9_logistic_roc_auc.png)：logistic in-sample ROC，AUC `0.812`。

`figures/test_path.png` 是測試路徑/輸出用檔案，不列為研究結果圖表。

## 18. 已知的資料問題及研究限制

- public salary data 的 salary definition 與 NBA 官方 payroll/tax accounting 可能不同。
- B-Ref 可能 rate-limit；B-Ref salary/roster extract 與 external salary totals 的完整性不是同一件事。
- position match 不完整，salary shares 加總不足；hybrid positions、two-way contracts、交易球員歸屬仍需明確規則。
- 研究樣本只有四季、120 team-season observations；team-season observations 也可能相依。
- payroll ratio、position mix 與 salary allocation 不能控制 injuries、schedule strength、player quality、age、coaching、continuity、trades、development 等重要因素。
- roster shares 是 compositional data；某一 share 上升會機械性壓低其他 share。
- OLS residual diagnostics 只能提供模型檢查訊號，不能證明 assumptions 成立。
- logistic threshold `win_pct >= 0.5` 是研究定義，不等同 playoff qualification。
- current ROC/AUC 是 in-sample，存在 optimistic bias；不能直接宣稱 predictive performance。
- game-level 將 season-level features 重複到每場，若隨機切分 games，可能讓同一 team-season 同時進入 train/test。
- 2024-25 與 2025-26 尚未通過 position-completeness/完整性檢查，不得直接併入既有結果。

## 19. 尚未完成的研究工作

1. 審核並記錄每個來源的版本、URL、下載日期與 salary definition。
2. 修復或量化 position missingness，決定 hybrid/two-way 規則，重新評估 salary-share denominator。
3. 對 2024-25、2025-26 做完整性 audit；在通過前不要更新主分析樣本。
4. 將 logistic、ROC/AUC 改為 season-aware train/test 或 cross-validation，補齊分類 metrics 與 calibration。
5. 實作並驗證 Random Forest。
6. XGBoost 安裝與環境 smoke tests 已完成；後續實作 NBA 研究模型，固定可重現參數與 seed。
7. 在 game-level 上處理 time ordering、team-season grouping 與 feature leakage。
8. 做 position rule、salary source、season inclusion、threshold 的 sensitivity analysis。
9. 針對 team-season clustering、season fixed effects、可能的 nonlinearity 與 multiple comparisons 做方法檢查。
10. 撰寫最終研究報告時，把已完成、初步結果與待驗證假設分段呈現。

## 20. 下一步研究計畫

建議順序：

1. 先以唯讀 manifest／SHA-256 固定現有 raw/processed baseline，記錄來源與 Git dirty 狀態；需要快照時另建新位置，不覆寫既有結果。
2. 重新執行 data-quality audit，特別是 salary-share sum、position coverage、season/team uniqueness。
3. 先逐欄確認 game-level features 在比賽當日是否已知，再決定 group/season-aware validation protocol；切分本身不能修復整季特徵帶入未來資訊的問題。
4. 先建立可解釋的 logistic baseline，再以相同 features 與 splits 比較 Random Forest、XGBoost。
5. 報告 holdout/cross-validated metrics、confidence/variation across folds、calibration 與 feature importance；不要只報 AUC。
6. 將所有新增模型與圖表另存為明確的新檔名，保留本文件所列 baseline。
7. 最後才整合研究結論，並把所有結論標為 descriptive association、preliminary result 或 validated out-of-sample result。

## 21. 重要程式、資料集、Notebook 及圖表的路徑

- Notebook：[nba_payroll_roster_analysis.ipynb](../nba_payroll_roster_analysis.ipynb)
- B-Ref/external collection：[collect_bref_data.py](../collect_bref_data.py)
- Game-level collection：[collect_per_game_data.py](../collect_per_game_data.py)
- Additional figures：[make_additional_figures.py](../make_additional_figures.py)
- Raw-data instructions：[data/raw/README.md](DATA_SOURCES.md)
- Team-season complete baseline：[data/processed/team_season_complete_analysis.csv](../data/processed/team_season_complete_analysis.csv)
- Team-season analysis：[data/processed/team_season_analysis.csv](../data/processed/team_season_analysis.csv)
- Game-level dataset：[data/processed/nba_per_game_classification.csv](../data/processed/nba_per_game_classification.csv)
- Raw data：[data/raw/](../data/raw)
- Processed data：[data/processed/](../data/processed)
- Cached HTML：[data/cache/basketball_reference/](../data/cache/basketball_reference)
- Figures：[figures/](../figures)

## 22. Python 執行環境及所需套件

### 目前採用的 Windows 環境（2026-11-28）

- Interpreter：[../.venv-nba/Scripts/python.exe](../../.venv-nba/Scripts/python.exe)，完整路徑為 `C:/Users/user/Desktop/ASML_2026/.venv-nba/Scripts/python.exe`。
- Python：CPython `3.14.0`，Windows 64-bit AMD64；base interpreter 為 `C:/Users/user/AppData/Local/Programs/Python/Python314/python.exe`。
- 新環境 `include-system-site-packages = false`；測試確認 `site.ENABLE_USER_SITE = false`，指定套件 import paths 均位於新環境。
- Jupyter Kernel：**NBA Research (Python 3.14, CPU)**，ID 為 `nba-cpu`；[kernel.json](../../.venv-nba/share/jupyter/kernels/nba-cpu/kernel.json) 的 `argv[0]` 明確指向新 interpreter。Kernel 註冊於新環境內，未修改全域註冊。
- VS Code 選上述 interpreter／Kernel；若外部 Jupyter 找不到，從 ASML_2026 根目錄執行 `.\.venv-nba\Scripts\python.exe -m jupyter lab`。
- [requirements-nba.txt](../../requirements-nba.txt) 記錄實際 `pip freeze` 的 115 個套件（含間接相依）；[根目錄 .gitignore](../../.gitignore) 的 `/.venv-nba/` 已通過 `git check-ignore`，新環境未被 Git 追蹤。

### 指定套件版本與安裝驗證

| Package | Version | Import |
|---|---|---|
| pandas | 2.3.3 | 通過 |
| numpy | 2.3.5 | 通過 |
| scipy | 1.16.3 | 通過 |
| scikit-learn | 1.7.2 | 通過 |
| statsmodels | 0.14.6 | 通過 |
| matplotlib | 3.10.7 | 通過 |
| seaborn | 0.13.2 | 通過 |
| jupyter | 1.1.1 | 通過 |
| ipykernel | 7.1.0 | 通過 |
| xgboost | 3.4.1 | 通過 |

先以 `pip install --dry-run --ignore-installed --only-binary=:all:` 解析全部指定版本及 dependencies，通過後才安裝至新環境。九個既有指定套件維持原版本，另新增 XGBoost；系統 Python 套件未變動。`pip check` 回報 `No broken requirements found.`。本次文件更新再以新 interpreter 查核上述版本，未重新訓練模型。

### 舊環境與 Notebook 歷史紀錄

原 [../.venv/](../../.venv) 保留，但無法啟動。其 `pyvenv.cfg` 記錄 uv `0.13.8`、Python `3.15`，基底路徑 `C:/Users/user/AppData/Roaming/uv/python/cpython-3.15-windows-x86_64-none` 不存在；啟動回報 `uv trampoline failed to spawn Python child process`／`entity not found (os error 2)`。常見 uv Python 目錄及 PATH 未找到原安裝，不能排除其他未查核的自訂位置。

原 Notebook metadata 記錄 Kernel `python3`／`Python 3`、Python `3.15.2`，沒有 interpreter 絕對路徑，不能單憑 metadata 證實歷史執行檔。本次未修改 Notebook metadata 或 saved outputs；未來執行應明確切換至新 NBA Kernel。

先前交接曾列出舊環境 NumPy `2.5.4`、pandas `3.1.1`、SciPy `1.18.1`、statsmodels `0.15.0`、Matplotlib `3.11.2`、ipykernel `7.4.0` 等；這些屬歷史盤點，並非目前可執行環境的驗證結果。歷史 Notebook 結果尚未在新環境重現，須保留版本差異限制。

### CPU Smoke Tests（非 NBA 研究實驗）

建立環境時，以 120 筆、5 個 features 的合成資料測試；`make_regression` 使用 `noise=1`，`make_classification` 使用 `n_informative=3`；資料生成與 `train_test_split(test_size=0.25)` 均使用 `random_state=42`。每個模型完成 `fit`／`predict`，確認形狀與數值有限；分類模型另確認 probability sums。

| Model | Parameters | 合成資料 holdout smoke-test 結果 |
|---|---|---|
| Linear Regression | `n_jobs=1` | MSE 1.1816 |
| Logistic Regression | `max_iter=300` | accuracy 0.9667 |
| Random Forest Classifier | `n_estimators=10, max_depth=3, n_jobs=1, random_state=42` | accuracy 0.9333 |
| Random Forest Regressor | 同上 | MSE 7631.0383 |
| XGBoost Classifier | `n_estimators=10, max_depth=2, n_jobs=1, device='cpu', tree_method='hist', random_state=42` | accuracy 0.9000 |
| XGBoost Regressor | 同上 | MSE 5576.7221 |

Booster config 已確認 XGBoost `device='cpu'`；當次程序設定 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`，搭配 `threadpool_limits(1)`。另通過 statsmodels OLS finite-coefficient test、Matplotlib／seaborn 記憶體繪圖及 Kernel interpreter path 檢查。

這些數字僅證明環境可執行小型測試，不是 NBA Out-of-sample Evaluation、模型比較或新增研究證據。紀錄依據是本次對話先前已完成的執行輸出，未保存獨立測試程式；本次整理沒有重跑測試。正式研究須依 [AGENTS.md](RESEARCH_RULES.md) 保存完整設定與產出。

## 23. 先前重要研究決策及其原因

- 採 hybrid source：B-Ref 用於 standings/positions，公開 external salary dataset 用於 payroll totals；原因是 B-Ref repeated team-page requests 被 rate-limited，不能將不完整 B-Ref salary 當完整 payroll。
- 保留 B-Ref extract 與 external salary files 分開；原因是 auditability，避免來源差異被悄悄覆寫。
- 主分析先限於 2020-21 至 2023-24 四個 complete seasons；原因是目前只有這四季通過 position variables complete-case 條件。
- payroll 使用 ratio 而不是只用 nominal dollar；原因是 salary cap 隨 season 變動。
- position model 省略 Center share，因 roster shares 合計為 1，避免含 intercept 時的 perfect multicollinearity。Salary model 歷史上也省略 Center salary share，但目前 salary shares 合計不足 1，並無已確認的同一線性約束；其係數不能視為單純替代 Center，需先核對 unknown-position salary 與來源分母。
- game-level 將 team_A/team_B 按字母序固定；原因是讓 A/B orientation 可重現，再以 `A_home` 保留主場資訊。
- 排除 2023-24 NBA Cup championship；原因是該場不計入 regular-season standings，且目標是建立與 standings 一致的例行賽資料。
- 不把 final season `win_pct` 放入 game-level predictors；原因是避免直接 post-season outcome leakage。
- `winning_team` 暫定用 `win_pct >= 0.5`；原因是先提供明確、可重現的二元定義，但它不是 playoff indicator。
- 現有模型結果只做 descriptive/preliminary interpretation；原因是 observational data、樣本有限、可能有 omitted variables 與 team/season dependence。

## 24. 本次更新與下一階段界線（2026-11-28）

- **已完成：** 完整閱讀本文件，建立 [AGENTS.md](RESEARCH_RULES.md)，記錄溝通、Windows interpreter／Kernel、CPU 執行緒、Reproducibility、資料保護與 evaluation 規則。
- **已完成：** 更新環境版本與先前 import／CPU smoke-test 紀錄，區分環境測試與正式 NBA 模型實作，修正過期的 XGBoost 未安裝敘述。
- **風險澄清：** 省略 Center salary share 不保證 Center-reference interpretation；不含 final `win_pct` 也不代表 features 已無 Data Leakage。整季薪資／陣容仍須確認單場預測時的 as-of availability。
- **驗證界線：** 本次僅修改文件與唯讀查核版本，未重新訓練模型、重跑 Notebook、更新 baseline CSV 或圖表；既有 Git 變更保留。未操作 WSL、GPU、Git Push、系統環境或套件安裝。
- **下一步（尚未執行）：** 建立輸入 manifest 與唯讀 Data Quality Audit，量化 position coverage、salary-share denominator 與 merge cardinality；建立 feature availability 清單，再制定 temporal／season-aware validation protocol。之後才規劃 Logistic Regression baseline 及 Random Forest／XGBoost 比較。
- **目前狀態：** 環境已就緒；研究仍為四季描述性／In-sample baseline；正式 Out-of-sample Evaluation 與 NBA Random Forest／XGBoost 尚未完成。暫不開始新的模型訓練。

## 25. 老師的 Proposal 回饋與本次處理（2026-11-28）

### 25.1 Scatter plots 的球隊識別與 Figure 2 排序

**已完成：** 新增 [make_proposal_feedback_figures.py](../make_proposal_feedback_figures.py)，僅讀取 baseline CSV，沒有重跑 collection／Notebook 或 fit 任何模型。採用固定的 2021-22 球隊作示例，完整 120 筆 team-season 仍保留在 scatter plots；標籤同時標示縮寫與 season，圖下注明完整球隊名稱。示例是檢視資料後選出的解說案例，不是事先指定的統計檢定，不可據此推論因果或選擇最佳陣容。

推薦交付版本為 [proposal_feedback_20261128_v2/](../figures/proposal_feedback_20261128_v2)。建立當時每張提供 PNG 與 SVG；本次將舊 SVG 移至 [文件封存區](./archive/legacy_svg/proposal_feedback_20261128_v2/)，結果資料夾保留 PNG。未來圖片只輸出 PNG：

- [Figure 1：標示球隊的 payroll scatter plot](../figures/proposal_feedback_20261128_v2/figure_1_payroll_annotated.png)。
- [Figure 2A：依 Guard share 降冪排序](../figures/proposal_feedback_20261128_v2/figure_2_sorted_guard_pct.png)。
- [Figure 2B：依 Forward share 降冪排序](../figures/proposal_feedback_20261128_v2/figure_2_sorted_forward_pct.png)。
- [Figure 3：標示球隊的 roster-share scatter plots](../figures/proposal_feedback_20261128_v2/figure_3_positions_annotated.png)。
- [Figure 4：標示球隊的 salary-share scatter plots](../figures/proposal_feedback_20261128_v2/figure_4_salary_shares_annotated.png)；保留 salary coverage 不完整的圖註。

本次 scatter plots 是沒有新 fitted line 的 EDA 版本；Figure 7、原 proposal PDF、Notebook、原 Figure 1–9 均未改寫。原 Notebook cell 11 的 Figure 2 實際是 `win_pct` 降冪，並非隊名排序；新版改以 Guard／Forward 為主排序，僅比例相同時按 team name 決定次序。橫向 stacked bars 保留 30 隊完整名稱，重點球隊以粗體和百分比標示。v1 是保留的首輪預覽；v2 改善 legend 位置、百分比精度及程式 docstring。

2021-22 解說案例（完整數值見 [discussion_examples_2021_22.csv](../figures/proposal_feedback_20261128_v2/discussion_examples_2021_22.csv)）：

| Team | Guard | Forward | Center | Regular-season record | 解說重點 |
|---|---:|---:|---:|---|---|
| Denver Nuggets | 62.5% | 31.2% | 6.2% | 48–34 | 該季 Guard share 最高；這是球員人數比例，不能據此認定實際上場打法由 Guard 主導。 |
| Boston Celtics | 28.6% | 52.4% | 19.0% | 51–31 | Guard share 最低，但勝率 62.2%；與 Denver 對照，不存在由單一比例直接決定勝率的證據。 |
| Los Angeles Clippers | 35.3% | 52.9% | 11.8% | 42–40 | Forward share 最高；適合在 Forward 排序圖中說明。 |
| Toronto Raptors | 31.6% | 52.6% | 15.8% | 48–34 | Forward share 接近最高，仍與 Clippers 呈現不同勝率。 |
| Golden State Warriors | 50.0% | 35.7% | 14.3% | 53–29 | 本研究資料該季 payroll ratio 為 1.592，勝率 64.6%；作高薪資示例，不等同官方 tax payroll。 |
| Phoenix Suns | 35.0% | 45.0% | 20.0% | 64–18 | payroll ratio 約 1.214，勝率 78.0%；與 Warriors 對照說明薪資與勝率並非一對一。 |
| Oklahoma City Thunder | 39.1% | 43.5% | 17.4% | 24–58 | 本資料該季 payroll ratio 最低（約 0.730），作 scatter 左側識別示例。 |

比例以可辨識 position 的 player count 為分母，並非 minutes、possessions 或五人 lineup composition。表格獨立四捨五入可能不精確合計 100%。後續如要解釋球星、傷病或交易造成的差異，需另行查核，不把圖上的模式當成已證實的球隊故事。

### 25.2 Salary Cap、Luxury Tax 與 gap

老師提及的「gap」暫以 **Tax Level − Salary Cap** 定義；另將 **Tax Team Salary − Tax Level** 的超額明確區分。所有金額為 USD；門檻屬當季制度，不能跨季固定套用。

NBA 使用可透過特定 Exceptions 超過的 Salary Cap；Luxury Tax 是超過 Tax Level 後的額外支出，不是「超過 Salary Cap 就立即課稅」。Tax Team Salary 有 CBA 特定調整，不能用本研究 external salary sum 直接當官方稅基。[NBA CBA 101，II.B、II.D](https://cms.nba.com/wp-content/uploads/sites/4/2024/11/2024-25-CBA-101.pdf)

| Season | Salary Cap | Tax Level | gap：Tax Level − Cap | 官方依據 |
|---|---:|---:|---:|---|
| 2020-21 | $109.140M | $132.627M | $23.487M | [NBA／NBPA announcement](https://www.nba.com/news/nba-and-nbpa-agree-on-2020-21-season-start-and-adjustments-to-cba) |
| 2021-22 | $112.414M | $136.606M | $24.192M | [NBA official release](https://www.nba.com/news/salary-cap-set-at-112-4-million-for-2021-22-season) |
| 2022-23 | $123.655M | $150.267M | $26.612M | [Pacers official media guide，NBA Terminology](https://cdn.nba.com/teams/uploads/sites/1610612754/2022/10/2022-23-Pacers-Media-Guide-compressed.pdf) |
| 2023-24 | $136.021M | $165.294M | $29.273M | [NBA official release](https://www.nba.com/news/nba-sets-salary-cap-at-136-million-for-2023-24-season) |

gap 為本次由官方門檻相減計算，並非另一個可直接花用的 Exception。超過 Cap 但未達 Tax Level，仍須符合簽約／交易規定；超過 Tax Level 的部分依級距累進課 Luxury Tax。

以圖中 2021-22 的制度說明，每超額 $1 的 marginal tax rate 如下（未包括 2020-21 COVID 特殊稅額調整）：

| 超出 Tax Level 的薪資區段 | Standard rate | Repeater rate |
|---|---:|---:|
| $0–5M | $1.50 | $2.50 |
| $5–10M | $1.75 | $2.75 |
| $10–15M | $2.50 | $3.50 |
| $15–20M | $3.25 | $4.25 |
| $20–25M | $3.75 | $4.75 |

之後每個 $5M 級距的 rate 再增加 $0.50。Repeater 指當季需納稅且此前四季至少三季超過 Tax Level；逐段累進，不是將最高 rate 套到全部薪資。例如假設官方稅基超過 Tax Level $8M，Standard tax 為 `$5M × 1.50 + $3M × 1.75 = $12.75M`，是薪資之外另繳的稅；這是算例，不是任一球隊的實際稅單。[2017 NBA–NBPA CBA，Article VII §12(f)，printed pp.258–259](https://cosmic-s3.imgix.net/3c7a0a50-8e11-11e9-875d-3d44e94ae33f-2017-NBA-NBPA-Collective-Bargaining-Agreement.pdf)

**Apron 是另一組交易／補強限制門檻，不等同 Tax Level。** 2023-24 First Apron 為 `$172.346M`、Second Apron 為 `$182.794M`；分別高於當季 Tax Level `$7.052M`、`$17.500M`。這些額外差額亦由上述 NBA release 數值相減得到。

依 **2024-25 制度摘要**，First Apron 限制包括接收 sign-and-trade、使用 Non-Taxpayer MLE／Bi-annual Exception；Second Apron 另限制 Taxpayer MLE、部分薪資合併交易與交易送出現金。特定交易會觸發對應 Apron 的 hard cap，並非所有超過 Salary Cap 的隊伍一律 hard-capped。自 2024-25 起，在最後一場 Regular Season 開始時超過 Second Apron，可凍結七屆後的首輪籤；其後四季至少兩季再次超過，該籤移至首輪末。這是後續制度背景，**不能回套到 2021-22 或宣稱全部限制在 2023-24 已完整生效**。2025-26 起稅率也已改制，本研究各季須分開處理。[NBA CBA 101，II.D–II.F，printed pp.6–9](https://cms.nba.com/wp-content/uploads/sites/4/2024/11/2024-25-CBA-101.pdf)

以上官方來源於本次工作查核；研究 CSV 尚未新增官方 tax payroll／tax paid／Apron status，也未推算實際球隊稅額。日後納入模型前，需另建立經稽核的 season-specific tax thresholds 與適用 salary definition。

### 25.3 是否已改成 per-game？

**資料已改建，模型尚未轉換。** 本次唯讀查核 [nba_per_game_classification.csv](../data/processed/nba_per_game_classification.csv)：

- 一列一場 Regular Season，共 4,770 場；各季 1,080／1,230／1,230／1,230 場。
- `season/date/team_A/team_B` 無重複、全表無缺值；A/B 字母序、`A_home`／`A_win` 值域、比分與 target 一致。
- 逐隊比賽數及勝場與 120 筆 team-season baseline 一致；A/B payroll／roster features 與 A-minus-B differences 也吻合 baseline。
- Notebook cell 31 仍以 `winning_team = (win_pct >= 0.5)` 作 target，Figure 1–9 亦是 team-season；AUC `0.812` 不是單場勝負模型結果。
- game-level target 應為 `A_win`。正式 per-game Logistic Regression／Random Forest／XGBoost 仍待實作；整季 features 的 as-of availability 尚未確認，不能僅因 CSV 一列一場就宣稱完成賽前預測分析。`A_pts`／`B_pts` 不得放入 predictors。

簡報建議說法：「已完成四季單場例行賽資料，共 4,770 場；目前展示的圖表及模型是 team-season baseline，下一階段在確認特徵時間可用性後，進行 per-game Out-of-sample Evaluation。」

### 25.4 Reproducibility 與驗證紀錄

- 執行命令（ASML_2026 根目錄）：`.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\make_proposal_feedback_figures.py --run-id proposal_feedback_20261128_v2`。
- [manifest.json](../figures/proposal_feedback_20261128_v2/manifest.json) 保存 interpreter、套件版本、Git commit／dirty 狀態、輸入／原圖 SHA-256、程式及 requirements hash 與新產出 hash；本次無模型 fitting、無 stochastic computation，sorting 及 case selection 均固定。
- [per_game_audit.json](../figures/proposal_feedback_20261128_v2/per_game_audit.json) 保存 game-level 檢查結果與未解除的 leakage 風險；這不是全面來源／salary-definition audit 已完成的宣告。
- 使用單一 CPU worker 及數值庫 thread limits；腳本若 run 目錄已存在即拒絕覆寫。原始資料、baseline CSV、原圖及 Notebook 的執行前後 hashes 相同。
- 尚未修改原 proposal PDF／簡報；新版圖及本節講解可供後續替換。既有未提交 Git 變更保留，沒有新增模型訓練或安裝套件。

## 26. 專案資料夾整理（2026-11-28）

**已完成：** 程式與 Notebook 保留根目錄；研究文件集中於 [docs 文件索引](./README.md)。本狀態文件及 proposal PDF 由專案根目錄移入 docs；原 raw-data README 移為 [DATA_SOURCES.md](./DATA_SOURCES.md)。長期規則集中於 [RESEARCH_RULES.md](./RESEARCH_RULES.md)，根目錄 [AGENTS.md](../AGENTS.md) 保留必要的自動載入入口。

**結果說明：** [figures/README.md](../figures/README.md)、[v1/README.md](../figures/proposal_feedback_20261128_v1/README.md)、[v2/README.md](../figures/proposal_feedback_20261128_v2/README.md)、[data/processed/README.md](../data/processed/README.md) 說明目的、方法、版本差異、重現方式與限制；這些說明隨結果保存。

**圖片格式：** 既有 10 個 SVG 移至 [archive/legacy_svg](./archive/legacy_svg/)，未刪除內容；v1／v2 PNG、CSV、JSON 仍留原位。繪圖腳本改為 PNG-only，未來新 run 自動附 README；本次沒有重新產圖或 fit 模型。修改後 source hash 不同於歷史 manifest，舊 manifest 保留原紀錄。舊 SVG 路徑以 [搬移紀錄](./reorganization_20261128.json) 對照後核對原 hash。

**驗證：** 文件連結隨位置重設；整理前 SHA-256 與 14 個搬移路徑已記錄於上述 manifest。原始 CSV、processed CSV、PNG、Notebook、proposal PDF 與歷史 JSON 內容均保留；未提交 Git 變更未丟棄。程式未重跑，未使用 WSL／GPU、安裝套件或 Git Push。

**下一步不變：** 資料品質與 feature availability 稽核優先，正式 per-game 模型尚待後續研究指示。

## 27. GitHub 交付版本（2026-11-29）

使用者已授權將目前 NBA 專案變更 commit 並 push 至 `Jundian0612/ASML_2026` 的 `main`。本次交付包含獨立環境的版本清單與 Git 忽略規則、per-game 收集程式與 4,770 場 CSV、既有 collection script 的未提交修改、proposal 回饋圖、來源與研究文件、資料夾整理及結果 README；虛擬環境本體不提交。根目錄研究索引的文件連結亦校正為整理後的位置。

這是研究版本保存與同步，不是新模型實驗。正式 per-game 模型與 Out-of-sample Evaluation 尚未完成；優先進行 salary-position coverage、merge cardinality 及 as-of feature availability 稽核，再固定 temporal／season-aware splits，比較 Logistic Regression、Random Forest、XGBoost。既有 AUC 0.812 仍僅為 team-season In-sample 結果。

本節記錄交付範圍與使用者授權；實際 push 成功與 commit ID 以 Git remote refs 及當次操作回報為準，不因本節文字預先假定遠端同步成功。

## Handoff rule

後續 Agent Session 應先閱讀本文件及 [nba_payroll_roster_analysis.ipynb](../nba_payroll_roster_analysis.ipynb)，再檢查資料與環境。除非明確建立新的實驗分支/輸出檔，請不要覆寫本文件列出的 baseline CSV、圖表、模型定義或已保存結果。
