"""
Assessment M16-A1 | Section B - Task 1
Train LinearRegression on dummy delivery data (distance_km, num_items, rain_flag -> delivery_time_min),
print test RMSE, serialise to delivery_model.joblib (print size in KB), reload, and verify identical prediction.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "delivery_model.joblib")


def generate_dummy_delivery_data(n_rows: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic food delivery dataset (>= 100 rows)."""
    rng = np.random.default_rng(seed)
    distance_km = np.round(rng.uniform(0.8, 12.0, size=n_rows), 2)
    num_items = rng.integers(1, 9, size=n_rows)
    rain_flag = rng.choice([0, 1], size=n_rows, p=[0.75, 0.25])

    # Realistic delivery time formula (minutes) + small Gaussian noise
    noise = rng.normal(0.0, 2.2, size=n_rows)
    delivery_time_min = np.round(
        12.0 + 3.2 * distance_km + 1.8 * num_items + 9.5 * rain_flag + noise,
        2,
    )

    return pd.DataFrame({
        "distance_km": distance_km,
        "num_items": num_items,
        "rain_flag": rain_flag,
        "delivery_time_min": delivery_time_min,
    })


def main():
    print("=" * 70)
    print("SECTION B - TASK 1: SAVE & LOAD A DELIVERY TIME PREDICTOR")
    print("=" * 70)

    # 1. Generate dummy dataset (>= 100 rows) and split 80/20
    df = generate_dummy_delivery_data(n_rows=200, seed=42)
    features = ["distance_km", "num_items", "rain_flag"]
    X = df[features]
    y = df["delivery_time_min"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"Dataset generated: {len(df)} rows | Train: {len(X_train)} | Test: {len(X_test)}")

    # 2. Train LinearRegression and print test RMSE before saving
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"Test RMSE (before saving): {rmse:.4f} minutes")

    # 3. Save trained model to delivery_model.joblib and print file size in KB
    joblib.dump(model, MODEL_PATH)
    file_size_kb = os.path.getsize(MODEL_PATH) / 1024.0
    print(f"Model saved successfully to '{MODEL_PATH}' ({file_size_kb:.2f} KB)")

    # 4. Reload model from disk and verify identical prediction on a new sample
    reloaded_model = joblib.load(MODEL_PATH)
    new_sample = pd.DataFrame(
        [{"distance_km": 4.5, "num_items": 3, "rain_flag": 1}]
    )

    original_pred = float(model.predict(new_sample)[0])
    reloaded_pred = float(reloaded_model.predict(new_sample)[0])

    print(f"\nNew sample input: {new_sample.to_dict(orient='records')[0]}")
    print(f"Original model prediction: {original_pred:.6f} min")
    print(f"Reloaded model prediction: {reloaded_pred:.6f} min")

    try:
        assert np.isclose(original_pred, reloaded_pred, atol=1e-9), (
            f"Prediction mismatch: {original_pred} vs {reloaded_pred}"
        )
        print("Verification Result: PASS")
    except AssertionError as exc:
        print(f"Verification Result: FAIL ({exc})")


if __name__ == "__main__":
    main()
