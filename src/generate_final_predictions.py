"""Generate read-only copies of richer-feature CatBoost predictions.

This script loads the existing checkpoint and writes validation and December
prediction files to a separate output directory. It never retrains the model
and never modifies the source datasets or approved submission files.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "outputs" / "catboost_richer" / "catboost_richer_model.cbm"


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the same richer-feature preprocessing used by CatBoost training."""
    data = frame.copy()
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.day_of_week
    data["weight_invalid_or_missing"] = (
        data["weight"].isna() | (data["weight"] < 0)
    ).astype(int)
    data.loc[data["weight"] < 0, "weight"] = np.nan

    columns = [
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
        "quote_signal",
    ]
    for column in ("pickup", "delivery", "equipment"):
        data[column] = data[column].fillna("Unknown").astype(str)
    return data[columns]


def city_coordinate_lookup(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for frame in (train, validation):
        parts.append(
            frame[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={
                    "pickup": "city",
                    "pickup_lat": "lat",
                    "pickup_lon": "lon",
                }
            )
        )
        parts.append(
            frame[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={
                    "delivery": "city",
                    "delivery_lat": "lat",
                    "delivery_lon": "lon",
                }
            )
        )
    return (
        pd.concat(parts, ignore_index=True)
        .dropna()
        .drop_duplicates("city")
        .set_index("city")
        .sort_index()
    )


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate richer-feature CatBoost validation and December prediction copies."
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "generated_predictions"),
        help="Separate output directory; existing submission files are never overwritten.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (ROOT / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "train-test.csv"
    validation_path = DATA_DIR / "validation.csv"
    december_path = DATA_DIR / "december-chart-inputs.csv"
    template_path = DATA_DIR / "validation-predictions-template.csv"

    require_file(MODEL_PATH, "selected CatBoost checkpoint")
    require_file(train_path, "training CSV")
    require_file(validation_path, "validation CSV")
    require_file(december_path, "December chart input CSV")
    require_file(template_path, "validation prediction template")

    train = pd.read_csv(train_path, parse_dates=["date"])
    validation = pd.read_csv(validation_path, parse_dates=["date"])
    december_source = pd.read_csv(december_path, parse_dates=["date"])
    template = pd.read_csv(template_path)

    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))
    feature_names = model.feature_names_

    validation_features = prepare_features(validation)
    if list(validation_features.columns) != feature_names:
        raise RuntimeError(
            "Validation feature mismatch. "
            f"Prepared features={list(validation_features.columns)}; "
            f"checkpoint features={feature_names}"
        )
    validation_predictions = np.clip(
        model.predict(validation_features),
        np.nextafter(0.0, 1.0),
        None,
    )

    if len(template) != len(validation):
        raise RuntimeError(
            "Validation template row count does not match validation.csv "
            f"({len(template)} != {len(validation)})."
        )
    if not template["load_id"].equals(validation["load_id"]):
        raise RuntimeError(
            "Validation template load_id values do not align with validation.csv."
        )

    validation_output = template[["load_id"]].copy()
    validation_output["predicted_rate"] = validation_predictions

    lookup = city_coordinate_lookup(train, validation)
    validation_market = validation.groupby("date")["market_index"].median()
    training_market_median = pd.to_numeric(
        train["market_index"], errors="coerce"
    ).median()
    training_quote_median = pd.to_numeric(
        train["quote_signal"], errors="coerce"
    ).median()

    december = december_source.drop(
        columns=[column for column in ("predicted_rate",) if column in december_source.columns]
    ).copy()
    december["pickup_lat"] = december["pickup"].map(lookup["lat"])
    december["pickup_lon"] = december["pickup"].map(lookup["lon"])
    december["delivery_lat"] = december["delivery"].map(lookup["lat"])
    december["delivery_lon"] = december["delivery"].map(lookup["lon"])
    december["market_index"] = december["date"].map(validation_market)
    december["market_index"] = december["market_index"].fillna(training_market_median)
    december["quote_signal"] = training_quote_median

    december_features = prepare_features(december)
    if list(december_features.columns) != feature_names:
        raise RuntimeError(
            "December feature mismatch. "
            f"Prepared features={list(december_features.columns)}; "
            f"checkpoint features={feature_names}"
        )

    missing_coordinates = december[
        ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    ].isna()
    if missing_coordinates.any().any():
        raise RuntimeError("December city coordinates could not be resolved.")

    december_predictions = np.clip(
        model.predict(december_features),
        np.nextafter(0.0, 1.0),
        None,
    )

    december_output = december_source.copy()
    december_output["predicted_rate"] = december_predictions

    if not np.isfinite(validation_predictions).all() or (
        validation_predictions <= 0
    ).any():
        raise RuntimeError("Generated validation predictions contain invalid values.")
    if not np.isfinite(december_predictions).all() or (
        december_predictions <= 0
    ).any():
        raise RuntimeError("Generated December predictions contain invalid values.")

    validation_output.to_csv(output_dir / "validation_predictions.csv", index=False)
    december_output.to_csv(output_dir / "december_predictions.csv", index=False)

    print(f"Saved 12,000 validation predictions to {output_dir / 'validation_predictions.csv'}")
    print(f"Saved 31 December predictions to {output_dir / 'december_predictions.csv'}")


if __name__ == "__main__":
    main()
