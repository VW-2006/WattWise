
import pandas as pd
from pathlib import Path

DATA_PATH = "data/processed/consumption_patterns.csv"

OUTPUT_PATH = "outputs/reports/energy_recommendations.csv"


def generate_recommendations():

    print("\n========== WATTWISE RECOMMENDATION ENGINE ==========")

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    recommendations = []

    # 2. Analyse hourly consumption
    hourly_usage = df.groupby("hour")["Appliances"].mean()

    peak_hour = int(hourly_usage.idxmax())
    peak_usage = hourly_usage.max()

    average_usage = df["Appliances"].mean()

    if peak_usage > average_usage:

        recommendations.append({
            "Category": "Peak Hour Usage",
            "Finding": f"Highest average usage occurs at hour {peak_hour}",
            "Recommendation": (
                f"Review appliance usage around {peak_hour}:00 "
                "and identify appliances that can be used more efficiently."
            )
        })

    # 3. Analyse time-period consumption
    period_usage = df.groupby(
        "time_period"
    )["Appliances"].mean()

    highest_period = period_usage.idxmax()
    highest_period_usage = period_usage.max()

    recommendations.append({
        "Category": "Time Period Analysis",
        "Finding": (
            f"{highest_period} has the highest average consumption "
            f"({highest_period_usage:.2f} Wh)"
        ),
        "Recommendation": (
            f"Monitor appliance usage during {highest_period} "
            "and avoid unnecessary simultaneous appliance operation."
        )
    })

    # 4. Analyse unusual observations
    unusual_count = (
        df["anomaly_label"] == "Unusual"
    ).sum()

    unusual_percentage = (
        unusual_count / len(df)
    ) * 100

    recommendations.append({
        "Category": "Unusual Consumption",
        "Finding": (
            f"{unusual_count} unusual observations "
            f"({unusual_percentage:.2f}% of records)"
        ),
        "Recommendation": (
            "Review unusual consumption readings and compare them "
            "with surrounding observations before taking action."
        )
    })

    # 5. Analyse clusters
    cluster_usage = df.groupby(
        "consumption_cluster"
    )["Appliances"].mean()

    highest_cluster = int(cluster_usage.idxmax())
    highest_cluster_usage = cluster_usage.max()

    recommendations.append({
        "Category": "Consumption Patterns",
        "Finding": (
            f"Cluster {highest_cluster} has the highest "
            f"average consumption ({highest_cluster_usage:.2f} Wh)"
        ),
        "Recommendation": (
            "Review the observations in this high-consumption "
            "cluster to understand their common usage conditions."
        )
    })

    # 6. Display recommendations
    print("\nGenerated Recommendations:\n")

    for index, item in enumerate(recommendations, start=1):

        print(f"\nRecommendation {index}")
        print("Category:", item["Category"])
        print("Finding:", item["Finding"])
        print("Action:", item["Recommendation"])

    # 7. Save recommendations
    Path("outputs/reports").mkdir(
        parents=True,
        exist_ok=True
    )

    recommendations_df = pd.DataFrame(recommendations)

    recommendations_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nRecommendations saved successfully!")


if __name__ == "__main__":
    generate_recommendations()
