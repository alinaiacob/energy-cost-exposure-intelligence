import pandas as pd
import numpy as np
import streamlit as st
from utils.utils_prep import addTimestamp, check_nan_values, all_energy_not_produced_by_country, \
    plot_production_country, heatmap_prod_all_countries, cluster_analysis, normalize_data

all_countries = ["romania", "france", "germany", "spain"]
dict_not_produced = {}
dfs = []

#types of fuels

fuel_cols = ["Fossil Brown coal/Lignite (MW)", "Fossil Coal-derived gas (MW)",
             "Fossil Gas (MW)", "Fossil Hard coal (MW)", "Fossil Oil (MW)"]
renewable_cols = ["Solar (MW)", "Wind Onshore (MW)", "Wind Offshore (MW)",
                  "Hydro Water Reservoir (MW)", "Hydro Run-of-river and pondage (MW)",
                  "Biomass (MW)", "Geothermal (MW)"]
nuclear_cols = ["Nuclear (MW)"]
other_cols = ["Other (MW)", "Other renewable (MW)", "Waste (MW)"]


for country in all_countries:
    df = addTimestamp(country)
    df["country"] = country
    #nan_values = check_nan_values(country)
    #not_energy = all_energy_not_produced_by_country(country)
    #dict_not_produced[country] = not_energy

    df["production_fuel"] = df[fuel_cols].sum(axis=1, skipna=True)
    df["production_renewable"] = df[renewable_cols].sum(axis=1, skipna=True)
    df["production_nuclear"] = df[nuclear_cols].sum(axis=1, skipna=True)
    df["production_other"] = df[other_cols].sum(axis=1, skipna=True)

    #plot_production_country(df, country)
    dfs.append(df)

all_dfs = pd.concat(dfs, ignore_index=True)
#heatmap_prod_all_countries(all_dfs)
#result = normalize_data(all_dfs)
cluster_result = cluster_analysis(all_dfs)
print(cluster_result)




