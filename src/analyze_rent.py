import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

CITY_CENTERS = {
    "Lagos": (6.4541, 3.3947),
    "Abuja": (9.0765, 7.3986),
}


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def load_dataset(listings_path, access_path):
    listings = pd.read_csv(listings_path)
    access = pd.read_csv(access_path)
    frame = listings.merge(
        access,
        on=["city", "neighbourhood", "neighbourhood_slug"],
        how="left",
        validate="many_to_one",
    )
    frame["distance_to_center_km"] = frame.apply(
        lambda row: haversine_km(
            row["lat"], row["lon"], CITY_CENTERS[row["city"]][0], CITY_CENTERS[row["city"]][1]
        ),
        axis=1,
    )
    amenity_cols = [
        "schools_within_2_0km",
        "hospitals_within_2_0km",
        "markets_within_2_0km",
        "bus_stops_within_2_0km",
        "schools_nearest_km",
        "hospitals_nearest_km",
        "markets_nearest_km",
        "bus_stops_nearest_km",
    ]
    for col in amenity_cols:
        if col in frame.columns:
            frame[col] = frame.groupby("city")[col].transform(lambda s: s.fillna(s.median()))
            frame[col] = frame[col].fillna(frame[col].median())
    frame["furnishing"] = frame["furnishing"].fillna("unknown")
    frame["property_type"] = frame["property_type"].fillna("flat")
    frame["bedrooms"] = pd.to_numeric(frame["bedrooms"], errors="coerce")
    frame["bedrooms"] = frame["bedrooms"].fillna(
        frame.groupby("property_type")["bedrooms"].transform("median")
    )
    frame["log_annual_rent"] = np.log1p(frame["annual_rent_ngn"])
    return frame


def fit_models(frame):
    formula = (
        "log_annual_rent ~ bedrooms + C(property_type) + C(city) + C(furnishing) "
        "+ distance_to_center_km + schools_within_2_0km + bus_stops_within_2_0km "
        "+ hospitals_within_2_0km + markets_within_2_0km"
    )
    model = smf.ols(formula, data=frame).fit(cov_type="HC3")
    city_models = {}
    for city, group in frame.groupby("city"):
        city_formula = (
            "log_annual_rent ~ bedrooms + C(property_type) + C(furnishing) "
            "+ distance_to_center_km + schools_within_2_0km + bus_stops_within_2_0km "
            "+ hospitals_within_2_0km + markets_within_2_0km"
        )
        if group["furnishing"].nunique() < 2:
            city_formula = city_formula.replace(" + C(furnishing)", "")
        if group["property_type"].nunique() < 2:
            city_formula = city_formula.replace(" + C(property_type)", "")
        city_models[city] = smf.ols(city_formula, data=group).fit(cov_type="HC3")
    return model, city_models


def coefficient_table(model):
    table = pd.DataFrame(
        {
            "term": model.params.index,
            "coef": model.params.values,
            "std_err": model.bse.values,
            "p_value": model.pvalues.values,
            "ci_low": model.conf_int()[0].values,
            "ci_high": model.conf_int()[1].values,
        }
    )
    table["approx_pct_change"] = (np.exp(table["coef"]) - 1) * 100
    return table


def build_neighbourhood_summary(frame):
    grouped = (
        frame.groupby(["city", "neighbourhood", "neighbourhood_slug", "lat", "lon"], as_index=False)
        .agg(
            listings=("listing_id", "count"),
            median_annual_rent_ngn=("annual_rent_ngn", "median"),
            mean_annual_rent_ngn=("annual_rent_ngn", "mean"),
            median_bedrooms=("bedrooms", "median"),
            distance_to_center_km=("distance_to_center_km", "median"),
            schools_within_2_0km=("schools_within_2_0km", "median"),
            hospitals_within_2_0km=("hospitals_within_2_0km", "median"),
            markets_within_2_0km=("markets_within_2_0km", "median"),
            bus_stops_within_2_0km=("bus_stops_within_2_0km", "median"),
        )
        .sort_values(["city", "median_annual_rent_ngn"], ascending=[True, False])
    )
    grouped["log_median_rent"] = np.log1p(grouped["median_annual_rent_ngn"])
    return grouped


def cluster_neighbourhoods(neighbourhoods, n_clusters=4):
    features = [
        "log_median_rent",
        "distance_to_center_km",
        "schools_within_2_0km",
        "bus_stops_within_2_0km",
        "hospitals_within_2_0km",
        "markets_within_2_0km",
    ]
    matrix = neighbourhoods[features].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = model.fit_predict(scaled)
    out = neighbourhoods.copy()
    out["cluster"] = labels
    profiles = (
        out.groupby("cluster")
        .agg(
            median_rent=("median_annual_rent_ngn", "median"),
            distance=("distance_to_center_km", "median"),
            bus=("bus_stops_within_2_0km", "median"),
        )
        .sort_values("median_rent", ascending=False)
    )
    names = {}
    labels_by_rank = [
        "Premium / central access",
        "Upper-mid market",
        "Mid market",
        "Value / outer areas",
    ]
    for rank, cluster_id in enumerate(profiles.index):
        names[cluster_id] = labels_by_rank[rank] if rank < len(labels_by_rank) else f"Cluster {rank+1}"
    out["cluster_label"] = out["cluster"].map(names)
    return out, features, profiles.reset_index()


def plot_rent_by_neighbourhood(neighbourhoods, output_path):
    top = (
        neighbourhoods.sort_values("median_annual_rent_ngn", ascending=False)
        .groupby("city", group_keys=False)
        .head(10)
        .copy()
    )
    top["label"] = top["city"] + " - " + top["neighbourhood"]
    top = top.sort_values("median_annual_rent_ngn")
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = {"Lagos": "#0b6e4f", "Abuja": "#c85a1f"}
    ax.barh(top["label"], top["median_annual_rent_ngn"] / 1_000_000, color=[colors[c] for c in top["city"]])
    ax.set_xlabel("Median annual rent (NGN millions)")
    ax.set_title("Highest-rent neighbourhoods in listing sample (top 10 per city)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_distance_vs_rent(neighbourhoods, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"Lagos": "#0b6e4f", "Abuja": "#c85a1f"}
    for city, group in neighbourhoods.groupby("city"):
        ax.scatter(
            group["distance_to_center_km"],
            group["median_annual_rent_ngn"] / 1_000_000,
            s=30 + group["listings"],
            alpha=0.7,
            label=city,
            color=colors[city],
        )
    ax.set_xlabel("Distance to city center (km)")
    ax.set_ylabel("Median annual rent (NGN millions)")
    ax.set_title("Distance to center and median rent by neighbourhood")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def make_cluster_map(neighbourhoods, output_path):
    fig = px.scatter_map(
        neighbourhoods,
        lat="lat",
        lon="lon",
        color="cluster_label",
        size="median_annual_rent_ngn",
        hover_name="neighbourhood",
        hover_data={
            "city": True,
            "median_annual_rent_ngn": ":,.0f",
            "listings": True,
            "distance_to_center_km": ":.1f",
            "schools_within_2_0km": True,
            "bus_stops_within_2_0km": True,
            "lat": False,
            "lon": False,
        },
        zoom=9,
        center={"lat": 7.7, "lon": 5.3},
        map_style="open-street-map",
        title="Neighbourhood rent clusters (Lagos and Abuja listing sample)",
    )
    fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    fig.write_html(str(output_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--listings", default="data/processed/listings_clean.csv")
    parser.add_argument("--access", default="data/processed/neighbourhood_access.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    figures_dir = Path(args.figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    frame = load_dataset(args.listings, args.access)
    model, city_models = fit_models(frame)
    coeffs = coefficient_table(model)
    coeffs.to_csv(output_dir / "hedonic_coefficients.csv", index=False)

    neighbourhoods = build_neighbourhood_summary(frame)
    clustered, cluster_features, cluster_profiles = cluster_neighbourhoods(neighbourhoods)
    clustered.to_csv(output_dir / "neighbourhood_summary.csv", index=False)
    cluster_profiles.to_csv(output_dir / "cluster_profiles.csv", index=False)

    plot_rent_by_neighbourhood(clustered, figures_dir / "top_neighbourhood_rents.png")
    plot_distance_vs_rent(clustered, figures_dir / "distance_vs_rent.png")
    make_cluster_map(clustered, figures_dir / "rent_cluster_map.html")

    summary = {
        "listings": int(len(frame)),
        "cities": frame["city"].value_counts().to_dict(),
        "neighbourhoods": int(clustered["neighbourhood_slug"].nunique()),
        "overall_model": {
            "r_squared": float(model.rsquared),
            "adj_r_squared": float(model.rsquared_adj),
            "nobs": int(model.nobs),
        },
        "city_models": {
            city: {
                "r_squared": float(m.rsquared),
                "adj_r_squared": float(m.rsquared_adj),
                "nobs": int(m.nobs),
            }
            for city, m in city_models.items()
        },
        "top_coefficients": coeffs.assign(abs_coef=coeffs["coef"].abs())
        .sort_values("abs_coef", ascending=False)
        .head(10)[["term", "coef", "p_value"]]
        .to_dict(orient="records"),
        "cluster_features": cluster_features,
        "notes": [
            "Coefficients are associations from observational listing data, not causal effects.",
            "Amenity features depend on OpenStreetMap coverage and may be sparse in some areas.",
            "Listings are asking rents from one platform and may not represent achieved rents.",
        ],
    }
    (output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
