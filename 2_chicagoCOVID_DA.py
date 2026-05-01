######################################
# Chicago COVID Cases Data Analysis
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
import statsmodels.formula.api as smf
import scipy.stats as stats
from streamlit import latex
from tableone import TableOne, load_dataset

final_df = pd.read_excel("Final Project/final_df.xlsx")

#poisson model..qqplot/ residuals = POOR
poisson_model = smf.glm(
    formula="cumulative_cases_per_capita ~ black_pct + hisp_pct + density + poverty + public_transit",
    data=final_df,
    family=sm.families.Poisson(),
).fit()

print(poisson_model.summary())

#interpret coeffs and dispersion
np.exp(poisson_model.params)

#pearson resid
plt.figure(figsize=(8, 5))
plt.scatter(poisson_model.fittedvalues, poisson_model.resid_pearson, alpha= 0.5)
plt.axhline(0, linestyle='--')
plt.xlabel("Fitted values (Poisson)")
plt.ylabel("Pearson Residuals")
plt.title("Residuals vs Fitted (Poisson)")
plt.savefig("Final Project/residuals_fitted_POISSON.png")
plt.close()

#pearson qq plot
plt.figure()
stats.probplot(poisson_model.resid_deviance, dist="norm", plot=plt)
plt.title("QQ Plot of Poisson Deviance Residuals")
plt.savefig("Final Project/qq_plot_POISSON.png")
plt.close()

#LaTeX file to save as PDF

latex_table = poisson_model.summary().as_latex()
latex_table = latex_table.replace('_', r'\_')

with open("table3_regression_poisson.tex", "w") as f:

    f.write(r"\documentclass[12pt]{article}")
    f.write("\n")
    f.write(r"\usepackage{booktabs}")
    f.write(r"\usepackage{graphicx}")
    f.write("\n")
    f.write(r"\usepackage{amsmath}")
    f.write("\n")
    f.write(r"\usepackage{longtable}")
    f.write("\n")
    f.write(r"\begin{document}")
    f.write("\n\n")

    # ---------------- Table ----------------
    f.write(r"\section*{Poisson Regression Results}")
    f.write("\n\n")
    f.write(latex_table)

    # ---------------- Plot 1 ----------------
    f.write("\n\newpage\n")
    f.write(r"\section*{Residuals vs Fitted (Poisson)}")
    f.write("\n")
    f.write(r"\begin{center}")
    f.write(r"\includegraphics[width=0.8\textwidth]{residuals_fitted_POISSON.png}")
    f.write(r"\end{center}")

    # ---------------- Plot 2 ----------------
    f.write("\n\newpage\n")
    f.write(r"\section*{QQ Plot of Poisson Deviance Residuals}")
    f.write("\n")
    f.write(r"\begin{center}")
    f.write(r"\includegraphics[width=0.8\textwidth]{qq_plot_POISSON.png}")
    f.write(r"\end{center}")

    f.write("\n\n")
    f.write(r"\end{document}")