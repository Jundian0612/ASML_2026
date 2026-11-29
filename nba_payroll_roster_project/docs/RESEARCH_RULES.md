# NBA 研究長期工作規則

本文件適用於本目錄及其子目錄的 NBA 研究，不授權操作其他研究專案。每次接續工作前完整閱讀 [RESEARCH_STATUS.md](RESEARCH_STATUS.md)，並檢查 Git 變更及相關程式；狀態文件有過期敘述時，保留歷史脈絡並更新目前狀態。

## 溝通與工作範圍

- 使用繁體中文溝通；程式碼、識別字及統計專有名詞使用英文。
- 僅使用 Windows 本地端。不得操作 WSL 的 Research-Project，也不得操作其他研究專案。
- 不得刪除或覆蓋原始資料、既有實驗結果、baseline CSV、圖表或 Notebook saved outputs。新增研究產出必須使用新的 run ID／檔名，若目的地已存在則停止覆寫。
- 保留所有尚未提交的 Git 變更，不執行會丟失變更的 reset、clean 或 checkout 操作。
- 未經使用者允許，不得 Git Push、修改系統環境或安裝其他套件。發現版本問題先回報，不自行重新安裝系統 Python。
- 目前階段只整理文件與研究計畫，不開始新的模型訓練；後續依使用者授權範圍執行。

## 固定執行環境與 CPU 限制

- 從 ASML_2026 根目錄執行 Python 時，明確使用 [.venv-nba/Scripts/python.exe](../../.venv-nba/Scripts/python.exe)，不依賴 PATH 的 `python`。
- Jupyter Notebook 選擇 **NBA Research (Python 3.14, CPU)**，Kernel ID 為 `nba-cpu`；啟動後檢查 `sys.executable` 指向上述 interpreter。
- Kernel 註冊於新環境內；如外部 Jupyter 未列出，改選上述 interpreter 或從該環境啟動 Jupyter，不自行修改全域 Kernel。
- 保留原 [.venv/](../../.venv)；其 uv Python 基底已不存在，不可當成可執行環境。
- 全部模型使用 CPU，不使用 GPU。XGBoost 明確設定 `device='cpu'`, `tree_method='hist'`, `n_jobs=1`；Random Forest 明確設定 `n_jobs=1`，避免 `n_jobs=-1`。
- 預設單一實驗、單一 worker；Search/Cross-validation 也使用 `n_jobs=1`，避免外層與模型巢狀平行。增加執行緒前先取得使用者同意。
- 在載入數值套件前，僅於當次程序設定 `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`；必要時搭配 `threadpoolctl.threadpool_limits(1)`。不得修改系統或使用者永久環境變數。
- 版本依據為 [requirements-nba.txt](../../requirements-nba.txt)。套件 import 或合成資料 smoke test 成功，不代表 NBA 研究模型已完成。

## Reproducibility 與產出紀錄

- 程式與 Notebook 保留專案根目錄；研究文件集中於 [docs 文件索引](./README.md)。根目錄 [AGENTS.md](../AGENTS.md) 保留 Agent 自動載入入口，指向本規則及研究狀態。
- 每個結果資料夾必須附 README.md，說明目的、方法、相較前版修改、輸入與輸出、重現命令及限制；結果 README 隨產出保存。
- 新圖片只輸出 PNG，不產生 SVG／PDF 圖片副本。既有 SVG 封存於 [legacy_svg](./archive/legacy_svg/)，不刪除歷史成果；既有 proposal PDF 為文件，保留原檔。

- 每個正式實驗先記錄研究問題、資料與特徵版本、target、split、metrics、模型參數、random seed（預設 `42`）、CPU 執行緒限制及執行命令。
- 保存資料來源 URL／取得日期、輸入檔案 SHA-256、Git commit 與 dirty 狀態、套件版本、切分索引／日期邊界及 run ID；不要將尚未確認的來源資訊編造成已知事實。
- 明確設定所有適用的 `random_state`，並記錄 NumPy RNG。固定 seed 不保證跨平台或不同套件版本逐位元一致。
- 新結果寫入新的獨立輸出位置，不因程式方便而直接重跑會覆寫 baseline 的完整 Notebook 或 collection scripts。
- 每次完成重要研究工作後更新 [RESEARCH_STATUS.md](RESEARCH_STATUS.md)：日期、做了什麼、驗證方式、結果路徑、限制、待辦與下一步；區分歷史結果、環境測試與新研究證據。

## Data Quality、Data Leakage 與 Overfitting

- 建模前檢查 missingness、duplicates、season/team uniqueness、合併基數、球隊命名、比賽數、薪資定義、位置覆蓋率、share sums 及異常值。不得將缺值默認為零。
- 目前 baseline 為 2020-21 至 2023-24 的 120 team-season 與 4,770 games；2024-25／2025-26 通過完整性 audit 前不得直接納入。
- 三個 roster shares 合計為 1；含 intercept 的模型不可全部納入。薪資 shares 目前合計不足 1，不得宣稱省略 Center 就得到單純的 Center reference contrast；需考慮 unknown-position salary 與來源分母不一致。
- 對每個 game-level predictor 確認比賽當時是否已知。即使不含 final `win_pct`，整季彙總 payroll／roster 仍可能包含未來資訊；season-aware split 本身不能修復此問題。
- `A_pts`, `B_pts`、賽後結果及其衍生值不得作為賽前預測 features；`A_win` 僅為 target。使用明確的 feature allowlist。
- 先決定 temporal／season-aware split 與 team-season 相依性處理；不得將隨機 game split 當作唯一泛化證據。明確說明是預測新 season、未來 games 或已知球隊，依目標設計驗證。
- Imputation、scaling、feature selection 與 hyperparameter tuning 只能在 training folds 內 fit；holdout 不參與決策。控制模型複雜度與搜尋規模，必要時使用 nested validation。
- 嚴格區分 In-sample 與 Out-of-sample Evaluation。既有 AUC `0.812` 是 In-sample 描述性結果，不可稱為泛化能力。
- 分類比較使用相同 splits 與 features，包含簡單 baseline，報告 ROC-AUC、accuracy、precision、recall、F1、log loss、Brier score 與 calibration，並描述 folds／時間／群組相依性下的不確定性。
- 結論維持 descriptive association；不得將 observational coefficients 或 feature importance 解釋為因果效果。
