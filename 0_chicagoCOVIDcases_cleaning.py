######################################
# Chicago COVID Cases Data Cleaning
# Imani Allen
# May 1, 2026
#######################################

#housekeeping
from glob import escape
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

print(os.getcwd())
os.chdir('/Users/imaniallen/Desktop/PythonProject')

df = pd.read_csv("Final Project/raw_data.csv")


#cleaning and saving dataset
clean_vars = ["zip_code", "weeknum", "Week.Start", "Week.End", "Cases...Weekly",
              "Cases...Cumulative", "Case.Rate...Weekly", "Case.Rate...Cumulative",
              "Test.Rate...Weekly", "Percent.Tested.Positive...Weekly",
              "Percent.Tested.Positive...Cumulative", "Deaths...Weekly",
              "Deaths...Cumulative", "Death.Rate...Weekly", "Death.Rate...Cumulative",
              "cases_per_capita", "cumulative_cases_per_capita",
              "tot.Pop", "hisp_pct","black_pct", "white_pct", "poverty",
              "public_transit", "density"]

clean_df = df[clean_vars]

#creating sample with unique zipcodes n=800
zips = np.random.choice(
    clean_df["zip_code"].unique(),
    size=800,
    replace=True
)
final_df = clean_df[clean_df["zip_code"].isin(zips)]
final_df.to_excel("Final Project/final_df.xlsx")