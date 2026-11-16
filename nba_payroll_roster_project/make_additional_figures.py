"""Regenerate the payroll-efficiency and multiseason figures from the complete sample."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
DATA = pd.read_csv(ROOT / "data" / "processed" / "team_season_complete_analysis.csv")
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

# Figure 5: residual-based payroll efficiency for the latest included season.
model = sm.OLS(DATA["win_pct"], sm.add_constant(DATA[["payroll_ratio"]])).fit()
DATA["payroll_residual"] = model.resid
season = "2023-24"
plot_data = DATA[DATA["season"].eq(season)].sort_values("payroll_residual")
colors = ["#4C78A8" if value >= 0 else "#E45756" for value in plot_data["payroll_residual"]]
fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(plot_data["team"], plot_data["payroll_residual"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title(f"Figure 5. Payroll efficiency based on residuals ({season})")
ax.set_xlabel("Actual win percentage minus payroll-model prediction")
ax.set_ylabel("Team")
fig.tight_layout()
fig.savefig(FIG / "figure_5_payroll_efficiency.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Figure 7: separate payroll-performance regression lines by season.
fig, ax = plt.subplots(figsize=(9, 6))
sns.scatterplot(data=DATA, x="payroll_ratio", y="win_pct", hue="season", palette="tab10", ax=ax, alpha=0.75)
for season, group in DATA.groupby("season", sort=True):
    sns.regplot(data=group, x="payroll_ratio", y="win_pct", scatter=False, ax=ax, label=f"{season} fitted line")
ax.set_title("Figure 7. Payroll and winning percentage across seasons")
ax.set_xlabel("Total payroll / salary cap")
ax.set_ylabel("Winning percentage")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "figure_7_multiseason_payroll_relationship.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print("Saved figure_5_payroll_efficiency.png and figure_7_multiseason_payroll_relationship.png")
