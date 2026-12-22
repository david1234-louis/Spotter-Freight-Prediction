
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "train-test.csv"

OUTPUT_DIR = ROOT / "outputs" / "catboost_richer"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

print("=" * 65)
print("RICH-FEATURE CATBOOST EXPERIMENT")
print("=" * 65)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. TEMPORAL SPLIT
# --------------------------------------------------

train_df = df[df["date"] < "2025-09-01"].copy()

valid_df = df[
    (df["date"] >= "2025-09-01") &
    (df["date"] < "2025-11-01")
].copy()

print("\nTraining rows:", len(train_df))
print("Validation rows:", len(valid_df))


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

def prepare_features(data):

    data = data.copy()

    # Date features
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.day_of_week

    # Invalid or missing weight indicator
    data["weight_invalid_or_missing"] = (
        data["weight"].isna() |
        (data["weight"] < 0)
    ).astype(int)

    # Replace invalid weights with missing values
    data.loc[data["weight"] < 0, "weight"] = np.nan

    # Features
    feature_columns = [
        "pickup",
        "delivery",
        "equipment",
        "distance",
        "weight",
        "weight_invalid_or_missing",
        "month",
        "day_of_week",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
        "quote_signal"
    ]

    X = data[feature_columns].copy()

    categorical_features = [
        "pickup",
        "delivery",
        "equipment"
    ]

    # CatBoost handles missing numerical values natively.
    return X, categorical_features


X_train, categorical_features = prepare_features(train_df)
X_valid, _ = prepare_features(valid_df)

y_train = train_df["posted_rate"]
y_valid = valid_df["posted_rate"]


# --------------------------------------------------
# 5. MODEL
# --------------------------------------------------

model = CatBoostRegressor(
    iterations=2000,
    learning_rate=0.05,
    depth=8,
    loss_function="RMSE",
    eval_metric="MAE",
    random_seed=42,
    early_stopping_rounds=100,
    verbose=100,
    allow_writing_files=False,
    thread_count=-1
)

print("\nStarting model training...")

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features,
    eval_set=(X_valid, y_valid),
    use_best_model=True
)


# --------------------------------------------------
# 6. PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_valid)

# Rates must be positive
predictions = np.maximum(predictions, 0.01)


# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(y_valid, predictions)

rmse = np.sqrt(
    mean_squared_error(y_valid, predictions)
)

r2 = r2_score(y_valid, predictions)

wape = (
    np.sum(np.abs(y_valid.to_numpy() - predictions)) /
    np.sum(np.abs(y_valid.to_numpy()))
) * 100

print("\n" + "=" * 65)
print("RICH-FEATURE CATBOOST RESULTS")
print("=" * 65)

print(f"MAE:  ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"R2:    {r2:.4f}")
print(f"WAPE:  {wape:.2f}%")

print("Best iteration:", model.best_iteration_)


# --------------------------------------------------
# 8. SAVE MODEL AND RESULTS
# --------------------------------------------------

model.save_model(
    str(OUTPUT_DIR / "catboost_richer_model.cbm")
)

metrics = pd.DataFrame([{
    "model": "CatBoost Rich Features",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "WAPE": wape,
    "best_iteration": model.best_iteration_,
    "train_rows": len(train_df),
    "validation_rows": len(valid_df)
}])

metrics.to_csv(
    OUTPUT_DIR / "metrics.csv",
    index=False
)

prediction_results = valid_df[
    ["load_id", "posted_rate"]
].copy()

prediction_results["predicted_rate"] = predictions

prediction_results["absolute_error"] = np.abs(
    prediction_results["posted_rate"] -
    prediction_results["predicted_rate"]
)

prediction_results.to_csv(
    OUTPUT_DIR / "validation_predictions.csv",
    index=False
)

importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

print("\nFeature importance:")
print(importance.to_string(index=False))

print("\nSaved all outputs to:")
print(OUTPUT_DIR)

print("\nExperiment completed.")
