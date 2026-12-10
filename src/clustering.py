
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/processed/engineered_energy_data.csv"

OUTPUT_PATH = "data/processed/consumption_patterns.csv"

MODEL_DIR = Path("models")


def perform_clustering():

    print("\n========== WATTWISE CLUSTERING ==========")

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    # 2. Select features for clustering
    features = [
        "Appliances",
        "lights",
        "hour",
        "T_out",
        "RH_out",
        "Windspeed"
    ]

    X = df[features].copy()

    # 3. Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Apply K-Means
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    df["consumption_cluster"] = kmeans.fit_predict(
        X_scaled
    )

    print("\nCluster Distribution:")
    print(df["consumption_cluster"].value_counts().sort_index())

    # 5. Understand the clusters
    cluster_summary = df.groupby(
        "consumption_cluster"
    )["Appliances"].agg(
        ["mean", "min", "max", "count"]
    )

    print("\nCluster Consumption Summary:")
    print(cluster_summary)

    # 6. Apply Isolation Forest
    isolation_forest = IsolationForest(
        contamination=0.02,
        random_state=42
    )

    df["anomaly"] = isolation_forest.fit_predict(
        X_scaled
    )

    # -1 = Anomaly, 1 = Normal
    df["anomaly_label"] = df["anomaly"].map({
        1: "Normal",
        -1: "Unusual"
    })

    print("\nAnomaly Distribution:")
    print(df["anomaly_label"].value_counts())

    # 7. Save models
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        scaler,
        MODEL_DIR / "clustering_scaler.pkl"
    )

    joblib.dump(
        kmeans,
        MODEL_DIR / "kmeans_model.pkl"
    )

    joblib.dump(
        isolation_forest,
        MODEL_DIR / "isolation_forest.pkl"
    )

    # 8. Save results
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nConsumption patterns saved successfully!")


if __name__ == "__main__":
    perform_clustering()
