import os
from sklearn.cluster import KMeans
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

romania_df = pd.read_csv("./datasets/generation/romania.csv", na_values=["n/e", ""], low_memory=False)
france_df = pd.read_csv("./datasets/generation/france.csv", na_values=["n/e", ""], low_memory=False)
germany_df = pd.read_csv("./datasets/generation/germany.csv", na_values=["n/e", ""], low_memory=False)
spain_df = pd.read_csv("./datasets/generation/spain.csv", na_values=["n/e", ""], low_memory=False)
prod_cols = ["production_fuel","production_renewable", "production_nuclear", "production_other"]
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


def plot_production_country(df, country, out_dir="plots"):
    os.makedirs(out_dir, exist_ok=True)


    monthly = (
        df
        .set_index("timestamp")
        .groupby("country")
        .resample("ME")
        [prod_cols]
        .sum()
        .reset_index()
    )
    plt.figure(figsize=(15, 6))
    for col in prod_cols:
        plt.plot(monthly["timestamp"], monthly[col], label=col)

    plt.xlabel("Timestamp (UTC)")
    plt.ylabel("Production (MW)")
    plt.title(f"Evolutia productie pe surse pentru {country}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/production_{country}.png", dpi=150)
    plt.close()

def heatmap_prod_all_countries(all_dfs):
    all_dfs["production_total"] = all_dfs[prod_cols].sum(axis=1)
    monthly = (
        all_dfs
        .set_index("timestamp")
        .groupby("country")
        .resample("ME")["production_total"]
        .sum()
        .reset_index()
    )
    heatmap_df = monthly.pivot(
        index="country",
        columns="timestamp",
        values="production_total"
    )
    heatmap_df.columns = heatmap_df.columns.strftime("%Y-%m")

    plt.figure(figsize=(16, 6))
    sns.heatmap(
        heatmap_df,
        cmap="YlOrRd",
        linewidths=0.5,
        linecolor="gray"
    )
    plt.title("Heatmap lunar - productie lunara pe tari")
    plt.xlabel("Luna")
    plt.ylabel("Tara")
    plt.tight_layout()
    plt.savefig("plots/heatmap_monthly_total.png", dpi=150)
    plt.close()

def normalize_data(df):
    annual =( df
             .groupby("country")
             [prod_cols]
             .sum()
            )

    #normalize date
    annual_pct = annual.div(annual.sum(axis=1), axis=0)
    return annual_pct

def cluster_analysis(df):
   normalized_data = normalize_data(df)
   kmeans = KMeans(n_clusters=3, random_state=42)
   normalized_data["cluster"] = kmeans.fit_predict(normalized_data)
   return normalized_data

def reduce_dimensionality(df):
    annual = cluster_analysis(df)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(annual.drop(columns=['cluster']))
    annual["pct1"] = coords[:, 0]
    annual["pct2"] = coords[:, 1]
    return annual

def visualize_data(df, dir_name="plots"):
   os.makedirs(dir_name, exist_ok=True)
   plt.figure(figsize=(10, 6))
   reduced_dimensionality = reduce_dimensionality(df)
   for cluster in reduced_dimensionality["cluster"].unique():
       subset = reduced_dimensionality[reduced_dimensionality["cluster"]==cluster]
       plt.scatter(subset["pct1"], subset["pct2"], label=f"Cluster {cluster}", s=100)
   for country, row in reduced_dimensionality.itterrows():
       plt.text(row["pct1"], row["pct2"], country, fontsize=10)
   plt.title("Cluster analysis for each country by production type")
   plt.xlabel("PC1")
   plt.ylabel("PC2")
   plt.legend()
   plt.tight_layout()
   # plt.savefig
   plt.close()


