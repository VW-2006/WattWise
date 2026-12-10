
import pandas as pd
from pathlib import Path

RAW_PATH = "data/raw/energydata_complete.csv"
PROCESSED_PATH = "data/processed/cleaned_energy_data.csv"


def preprocess_data():

    print("Loading raw dataset...")

    df = pd.read_csv(RAW_PATH)

    print("\nOriginal dataset shape:", df.shape)

    # 1. Check missing values
    print("\nMissing values:")
    print(df.isnull().sum().sum())

    # 2. Check duplicates
    print("\nDuplicate records:")
    print(df.duplicated().sum())

    # 3. Convert date column
    df["date"] = pd.to_datetime(df["date"])

    # 4. Sort records chronologically
    df = df.sort_values("date").reset_index(drop=True)

    # 5. Remove exact duplicate records
    df = df.drop_duplicates()

    # 6. Check final information
    print("\nCleaned dataset shape:", df.shape)

    print("\nFinal data types:")
    print(df.dtypes)

    # 7. Save processed dataset
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_PATH, index=False)

    print("\nCleaned dataset saved successfully!")


if __name__ == "__main__":
    preprocess_data()
