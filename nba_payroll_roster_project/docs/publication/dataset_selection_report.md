# Dataset Selection

選擇 A 的既有歷史名單／位置／比賽 JSON ＋ C 的 GitHub 年度薪資補充 CSV。完整保留 2020-21 至 2024-25、150 team-season、6,000 場，沒有重做合約／交易歷史或舊薪資查核。

整合 2,583 個 roster player-season；薪資姓名連結成功 2,505 列，未知 78 列。NBA ID 由 A 提供；姓名連結只用重音／標點／後綴正規化及既有明列別名，要求同季唯一來源列與唯一 roster ID，不用 fuzzy matching，也不宣稱個別外部身分驗證。

**必要研究變數調整：** Team Payroll 改為「已觀測季末名單年度薪資參考總額」；同一 cohort 的 Guard／Forward／Center 金額與 share 分母一致。不是 Cap Hit、實付、Tax Payroll 或包含 Dead Cap 的完整 Team Payroll。Salary Cap Ratio 僅為此薪資參考總額／同季 cap；Payroll Ratio 為同季平均參考總額的倍數。

轉隊球員按 A 的唯一歷史 final-roster snapshot 歸屬一次，不重建逐場在隊日期，不按出場場次分攤年薪。名單外 C 薪資另存 salary_records_outside_roster.csv，不硬塞到球隊、不判為錯誤或 0。位置採 A 的歷史名單欄位，混合 G-F／F-C 等平均分配到不同大類；Unknown 保留。

主分析預先採球員數薪資 coverage ≥80%、位置 coverage ≥95%：149 team-season／5918 games；敏感度採 ≥90% 與完整列，不能根據模型結果調整門檻。這些門檻不是全球員真實薪資金額 coverage。

**立即實驗建議：** 先以 2020-21 至 2023-24 的四季高 coverage core（120 team-season、4,770 games）開始；五季 ≥80% 視為 extension。2024-25 有 74 個未知薪資，≥90% 只剩 1 隊，因此不能宣稱嚴格 coverage 的 2024-25 game holdout 仍可用。五季 extension 的 2024-25 排除 Detroit，保留 29 隊／1,148 場；不以測試結果挑選門檻。

年度特徵重複到所有單場僅支持 retrospective association；沒有當場 roster／availability／薪資期間，不能說賽前預測或球員薪資的因果效果。最重要限制是季末 roster 的選擇與當季結果可能共同決定；更多場次不增加獨立的年度財務樣本數。


Publication note: this historical dataset document precedes the lagged prediction protocol. Same-season eligibility advice is not the final prediction inclusion rule. Raw and integrated rows are not redistributed.
