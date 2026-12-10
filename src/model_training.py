
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_PATH = "data/processed/engineered_energy_data.csv"
MODEL_DIR = Path("models")


def train_models():

    print("\n========== WATTWISE MODEL TRAINING ==========")

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    # 2. Separate input and target
    excluded_columns = [
        "Appliances",
        "date",
        "rv1",
        "rv2"
    ]

    X = df.drop(columns=excluded_columns)
    y = df["Appliances"]

    # Convert categorical columns into numerical columns
    X = pd.get_dummies(X, drop_first=True)

    # 3. Chronological 80:20 split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # 4. Create models
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 5. Train and evaluate
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test, predictions
        )

        print("\nModel:", name)
        print("MAE:", round(mae, 2))
        print("RMSE:", round(rmse, 2))
        print("R2 Score:", round(r2, 4))

        # 6. Save trained model
        filename = (
            "linear_model.pkl"
            if name == "Linear Regression"
            else "random_forest_model.pkl"
        )

        joblib.dump(
            {
                "model": model,
                "features": X.columns.tolist()
            },
            MODEL_DIR / filename
        )

        print(f"Saved: {filename}")

    print("\nAll models trained successfully!")


if __name__ == "__main__":
    train_models()
