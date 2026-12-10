
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_PATH = "data/processed/engineered_energy_data.csv"
OUTPUT_DIR = Path("outputs/figures")


def perform_eda():

    # Load engineered dataset
    df = pd.read_csv(DATA_PATH)

    print("\n========== WATTWISE EDA ==========")

    # 1. Descriptive Statistics
    print("\n1. DESCRIPTIVE STATISTICS")
    print(df["Appliances"].describe())

    # 2. Average consumption by hour
    hourly_usage = df.groupby("hour")["Appliances"].mean()

    print("\n2. AVERAGE HOURLY CONSUMPTION")
    print(hourly_usage)

    plt.figure(figsize=(10, 5))
    hourly_usage.plot(kind="bar")
    plt.title("Average Appliance Energy Consumption by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Consumption (Wh)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hourly_consumption.png")
    plt.close()

    # 3. Average consumption by day of week
    daily_usage = df.groupby("day_of_week")["Appliances"].mean()

    print("\n3. AVERAGE DAILY CONSUMPTION")
    print(daily_usage)

    plt.figure(figsize=(9, 5))
    daily_usage.plot(kind="bar")
    plt.title("Average Appliance Consumption by Day")
    plt.xlabel("Day of Week (0=Monday)")
    plt.ylabel("Average Consumption (Wh)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "daily_consumption.png")
    plt.close()

    # 4. Average consumption by time period
    period_usage = df.groupby("time_period")["Appliances"].mean()

    print("\n4. TIME PERIOD CONSUMPTION")
    print(period_usage)

    plt.figure(figsize=(8, 5))
    period_usage.plot(kind="bar")
    plt.title("Average Consumption by Time Period")
    plt.xlabel("Time Period")
    plt.ylabel("Average Consumption (Wh)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "period_consumption.png")
    plt.close()

    # 5. Correlation analysis
    numeric_df = df.select_dtypes(include="number")
    correlation = numeric_df.corr()

    print("\n5. CORRELATION WITH APPLIANCES")
    print(correlation["Appliances"].sort_values(ascending=False))

    plt.figure(figsize=(14, 10))
    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0
    )

    plt.title("Energy Dataset Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()

    print("\nAll EDA graphs saved successfully!")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    perform_eda()
