import pandas as pd
import matplotlib.pyplot as plt


romania_df = pd.read_csv("./datasets/generation/romania.csv", na_values=["n/e", ""], low_memory=False)
france_df = pd.read_csv("./datasets/generation/france.csv", na_values=["n/e", ""], low_memory=False)
germany_df = pd.read_csv("./datasets/generation/germany.csv", na_values=["n/e", ""], low_memory=False)
spain_df = pd.read_csv("./datasets/generation/spain.csv", na_values=["n/e", ""], low_memory=False)

dfs = {
    "romania":romania_df,
    "france":france_df,
    "germany":germany_df,
    "spain":spain_df
}

def addTimestamp(country):
    df = dfs[country].dropna(subset=["MTU"]).copy()
    df["timestamp"] = pd.to_datetime(
        df["MTU"].str.split(" - ").str[0].str.strip(),
        dayfirst=True,
        errors="coerce"
    )

    tz_map = {
        "romania": "Europe/Bucharest",
        "france": "Europe/Paris",
        "germany": "Europe/Berlin",
        "spain": "Europe/Madrid"
    }
    df["timestamp"] = df["timestamp"].dt.tz_localize(
        tz_map[country],
        ambiguous="NaT",
        nonexistent="NaT"
    )
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].dt.tz_convert("UTC")
    return df

def check_nan_values(country):
    df = dfs[country]
    return df.isna().sum().sort_values(ascending=False)

def all_energy_not_produced_by_country(country, threshold=0.8):
    df = dfs[country]
    df_length = len(df)
    all_nan_values = check_nan_values(country)
    nan_cols = all_nan_values[all_nan_values >= df_length*threshold].index.tolist()
    return nan_cols


def plot_production_country(country):
    all_cat = ["production_fuel", "production_renewable", "production_nuclear","production_other"]
    df = dfs[country]
    plt.figure(figsize=(15, 6))
    for cat in all_cat:
        plt.plot(df["timestamp"], df[cat], label=cat)
    plt.xlabel("Timestamp (UTC)")
    plt.ylabel("Production (MW)")
    plt.title(f"Evolutia productie pe surse pentru {country}")
    plt.legend()
    plt.show()