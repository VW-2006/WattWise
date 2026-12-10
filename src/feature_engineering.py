
import pandas as pd
from pathlib import Path

INPUT_PATH = "data/processed/cleaned_energy_data.csv"
OUTPUT_PATH = "data/processed/engineered_energy_data.csv"


def create_features():

    print("Loading cleaned dataset...")

    df = pd.read_csv(INPUT_PATH)

    # Ensure date is in datetime format
    df["date"] = pd.to_datetime(df["date"])

    # Extract date and time features
    df["hour"] = df["date"].dt.hour
    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek

    # 1 = Weekend, 0 = Weekday
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Categorise time periods
    def get_time_period(hour):

        if 5 <= hour < 12:
            return "Morning"

        elif 12 <= hour < 17:
            return "Afternoon"

        elif 17 <= hour < 21:
            return "Evening"

        else:
            return "Night"

    df["time_period"] = df["hour"].apply(get_time_period)

    # Display newly created features
    print("\nNew Features Created:")
    print(df[[
        "date",
        "hour",
        "day",
        "month",
        "day_of_week",
        "is_weekend",
        "time_period"
    ]].head())

    # Save engineered dataset
    Path("data/processed").mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFinal Dataset Shape:", df.shape)

    print("\nEngineered dataset saved successfully!")


if __name__ == "__main__":
    create_features()
