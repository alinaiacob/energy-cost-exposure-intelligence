import pandas as pd
import numpy as np
import streamlit as st
from utils.utils_prep import addTimestamp, check_nan_values

romania_df = addTimestamp("romania")
france_df = addTimestamp("france")
germany_df = addTimestamp("germany")
spain_df = addTimestamp("spain")

all_vars = romania_df.columns.tolist()
print(all_vars)

nan_values_rom = check_nan_values("romania")
print("nan values for romania \n",nan_values_rom)

nan_values_france = check_nan_values("france")
print("nan values for france\n",nan_values_france)

nan_values_germany = check_nan_values("germany")
print("nan values for germany\n",nan_values_germany)

nan_values_spain = check_nan_values("spain")
print("nan values for spain\n", nan_values_spain)

max_nan_values = len(romania_df)




