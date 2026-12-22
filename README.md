# Spotter Freight Rate Prediction

## Project overview

This project predicts posted freight rates for US truckload shipments. The final selected model is the **richer-feature CatBoost** checkpoint:

- `outputs/catboost_richer/catboost_richer_model.cbm`
- Implementation: `src/catboost_richer_features.py`

The project uses chronological validation rather than random splitting.

## Assessment datasets

The assessment datasets are excluded from this repository:

- `data/train-test.csv`
- `data/validation.csv`
- `data/validation-predictions-template.csv`
- `data/december-chart-inputs.csv`

Place the supplied CSV files in `data/` before training or regenerating predictions. Do not commit private or assessment-restricted datasets.

## Selected model

The richer-feature CatBoost configuration is:

- CatBoost RMSE loss
- MAE evaluation metric
- Depth 8
- Learning rate 0.05
- Maximum 2,000 iterations
- 100-round early stopping
- Random seed 42
- Best iteration 228

Features:

- pickup
- delivery
- equipment
- distance
- weight
- weight missing/negative indicator
- month
- day of week
- pickup latitude and longitude
- delivery latitude and longitude
- market_index
- quote_signal

Negative weights are replaced with missing values. Pickup, delivery, and equipment remain categorical. CatBoost handles remaining numeric missing values natively.

## Validation results

September-October 2025 holdout, all 9,523 rows:

| Model | MAE | RMSE | R2 | WAPE |
|---|---:|---:|---:|---:|
| Multiple linear regression | $194.85 | $644.34 | 0.8217 | 8.14% |
| Original CatBoost | $121.17 | $632.78 | 0.8281 | 5.06% |
| Richer-feature CatBoost | $108.90 | $632.61 | 0.8282 | 4.55% |
| CatBoost log rich | $114.78 | $635.44 | 0.8266 | 4.80% |

The richer CatBoost remains the selected model because it has the lowest overall MAE.

## High-rate limitation

There are 107 training records and 35 September-October holdout records above $8,000. The richer CatBoost high-rate MAE is $8,972.29, and the high-rate segment is severely underpredicted.

Parameter tuning, target transformations, weighting, route features, absolute-weight handling, and a two-stage residual experiment did not establish a jointly superior model across overall and high-rate performance. The high-rate problem is not claimed to be solved.

## December prediction methodology

December chart inputs omit coordinates, market_index, and quote_signal. The rich-CatBoost prediction workflow derives:

- coordinates from training and validation city-coordinate mappings
- market_index from validation-date median values
- quote_signal from the training median

The richer-CatBoost December audit range is $784.19-$798.57. These are model predictions with documented fallbacks, not actual December observations.

## Installation

Create or activate a virtual environment, then install the required packages:

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

If the project already provides an existing `.venv`, use that environment instead of creating another one.

## Load the model and generate predictions

The standalone inference script loads the selected checkpoint and writes copies to `outputs/generated_predictions/`:

```powershell
& ".\.venv\Scripts\python.exe" "src\generate_final_predictions.py"
```

Optional output location:

```powershell
& ".\.venv\Scripts\python.exe" "src\generate_final_predictions.py" --output-dir "outputs\generated_predictions"
```

The script does not retrain the model or overwrite source datasets or approved submission CSVs.

## Reproduce the richer CatBoost experiment

```powershell
& ".\.venv\Scripts\python.exe" "src\catboost_richer_features.py"
```

This retrains the richer-feature model and writes results under `outputs/catboost_richer/`.

## Submission files

- `submission/validation_predictions.csv`: 12,000 validation predictions
- `submission/december_predictions.csv`: 31 richer-CatBoost December predictions
- `submission/prediction_verification.md`: schema and reproducibility checks

No official `score.py` or assessment-provided scorer was found in the project workspace. A valid local submission format is not a claim that the official assessment scorer passed.

## Repository structure

```text
README.md
.gitignore
requirements.txt
src/
  catboost_richer_features.py
  generate_final_predictions.py
submission/
  validation_predictions.csv
  december_predictions.csv
  prediction_verification.md
outputs/
  catboost_richer/
    catboost_richer_model.cbm
    metrics.csv
  final_report/
  final_audit/
data/
```

## Limitations

- High-rate training and validation observations are sparse.
- December target values are unavailable.
- December market_index and quote_signal values require documented fallbacks.
- Additional repeated lanes and external market signals could improve future forecasting.

## Reproducibility

Use Python 3.12-compatible dependencies. The final model checkpoint is approximately 2.5 MB and below GitHub's standard 100 MB file limit.
