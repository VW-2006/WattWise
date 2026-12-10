
import pandas as pd

# Step 1: Define dataset path
DATA_PATH = "data/raw/energydata_complete.csv"


def load_dataset():
    """Load the original energy consumption dataset."""
    
    df = pd.read_csv(DATA_PATH)

    return df


if __name__ == "__main__":

    # Step 2: Load dataset
    data = load_dataset()

    # Step 3: Display basic information
    print("\n========== WATTWISE DATASET ==========")

    print("\nFirst 5 Records:")
    print(data.head())

    print("\nDataset Shape:")
    print(data.shape)

    print("\nColumn Names:")
    print(data.columns.tolist())

    print("\nData Types:")
    print(data.dtypes)

    print("\nMissing Values:")
    print(data.isnull().sum())

    print("\nDuplicate Records:")
    print(data.duplicated().sum())

    print("\nDataset Information:")
    data.info()
