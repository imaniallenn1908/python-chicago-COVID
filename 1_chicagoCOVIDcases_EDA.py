######################################
# Chicago COVID Cases EDA
# Imani Allen
# May 1, 2026
#######################################

#housekeeping
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
from statsmodels.formula.api import ols
import statsmodels.api as sm
from streamlit import latex
from tableone import TableOne, load_dataset

#creating table1
final_df = pd.read_excel("Final Project/final_df.xlsx")

table1_df = final_df.groupby("zip_code").agg(
tot_pop=("tot.Pop", "first"),
    black_pct=("black_pct", "first"),
    hisp_pct=("hisp_pct", "first"),
    white_pct=("white_pct", "first"),
    poverty=("poverty", "first"),
    density=("density", "first"),

    mean_public_transit=("public_transit", "mean"),
    mean_weekly_case_rate=("Case.Rate...Weekly", "mean"),
    mean_weekly_death_rate=("Death.Rate...Weekly", "mean"),
    mean_test_rate=("Test.Rate...Weekly", "mean"),
    mean_percent_positive=("Percent.Tested.Positive...Weekly", "mean"),

    cumulative_case_rate=("Case.Rate...Cumulative", "max")
).reset_index()

#adding labels
table1 = TableOne(
    table1_df,
    rename=dict(tot_pop="Total Population", black_pct="Percent Black", hisp_pct="Percent Hispanic",
               white_pct="Percent White", poverty="Poverty Rate", density="Population Density",
               mean_public_transit="Public Transit Use", mean_weekly_case_rate="Weekly Case Rate",
               mean_weekly_death_rate="Weekly Death Rate", mean_test_rate="Weekly Test Rate",
               mean_percent_positive="Percent Positive", cumulative_case_rate="Cumulative Case Rate",
               zip_code="ZIP Code"),
)

#adding title using LaTeX syntax
latex_table = table1.to_latex(index= True, index_names=True,escape=False)
latex_output = r"""
\documentclass[12pt]{article}
\usepackage{booktabs}

\begin{document}

\begin{center}
\textbf{Table 1. Descriptive Statistics by ZIP Code}
\end{center}
""" + latex_table + r"""

\end{document}
"""

#LaTeX file to save as PDF
with open("table1.tex", "w") as f:
    f.write(latex_output)


#multiple linear regression
covid_mlr = ols(
    "cumulative_cases_per_capita ~ black_pct + hisp_pct + density + poverty + public_transit",
    data=final_df
).fit()

print(covid_mlr.summary())

#checking residuals vs fit for better model
fitted = covid_mlr.fittedvalues
resid = covid_mlr.resid

lowess = sm.nonparametric.lowess(resid, fitted)

plt.figure(figsize=(8, 5))
plt.scatter(fitted, resid, alpha=0.6, edgecolor="k", linewidth=0.3)
plt.plot(lowess[:, 0], lowess[:, 1], color="blue", linewidth=2)
plt.axhline(0, linestyle="--", color="red", linewidth=1)

plt.xlabel("Fitted values")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted (COVID-19 Model)")
plt.tight_layout()
plt.savefig("Final Project/residuals_fitted.png", dpi=300)
plt.close()

#qq plot (normality check)
sm.qqplot(resid, line="45")
plt.title("QQ Plot of Residuals")
plt.tight_layout()
plt.savefig("Final Project/qq_plot.png", dpi=300)
plt.close()

#LaTeX file to save as PDF

latex_table = covid_mlr.summary().as_latex()

with open("table2_regression.tex", "w") as f:

    f.write(r"\documentclass[12pt]{article}")
    f.write("\n")
    f.write(r"\usepackage{booktabs}")
    f.write(r"\usepackage{graphicx}")
    f.write("\n")
    f.write(r"\begin{document}")
    f.write("\n\n")

    # ---------------- Table ----------------
    f.write(r"\section*{Multiple Linear Regression Results}")
    f.write("\n\n")
    f.write(latex_table)

    # ---------------- Plot 1 ----------------
    f.write("\n\newpage\n")
    f.write(r"\section*{Residuals vs Fitted}")
    f.write("\n")
    f.write(r"\begin{center}")
    f.write(r"\includegraphics[width=0.8\textwidth]{residuals_fitted.png}")
    f.write(r"\end{center}")

    # ---------------- Plot 2 ----------------
    f.write("\n\newpage\n")
    f.write(r"\section*{QQ Plot of Residuals}")
    f.write("\n")
    f.write(r"\begin{center}")
    f.write(r"\includegraphics[width=0.8\textwidth]{qq_plot.png}")
    f.write(r"\end{center}")

    f.write("\n\n")
    f.write(r"\end{document}")

