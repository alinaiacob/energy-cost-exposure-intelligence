import pandas as pd

romania_df = pd.read_csv("datasets/generation/romania.csv", na_values=["n/e", ""], low_memory=False)
france_df = pd.read_csv("datasets/generation/france.csv", na_values=["n/e", ""], low_memory=False)
germany_df = pd.read_csv("datasets/generation/germany.csv", na_values=["n/e", ""], low_memory=False)
spain_df = pd.read_csv("datasets/generation/spain.csv", na_values=["n/e", ""], low_memory=False)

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

def all_energy_produced_by_country(country):
    df = dfs[country]
    all_nan_values = check_nan_values(country)