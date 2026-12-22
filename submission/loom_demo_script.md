# Loom Demonstration Script — 2 to 3 Minutes

## 0:00-0:25 — Project objective

- Explain that the project predicts posted freight rates for 12,000 validation loads and 31 December chart rows.
- State that the objective is a scientifically fair chronological forecast, not data fitting.

## 0:25-0:50 — Dataset and features

- Show `data/train-test.csv` and summarize the January-October training window.
- Show the richer CatBoost features: route, equipment, distance, weight, coordinates, market index, quote signal, month, and weekday.
- Explain negative weights, missing values, and unseen categorical handling.

## 0:50-1:15 — Model selection

- Compare linear regression, original CatBoost, richer CatBoost, log-target CatBoost, and LightGBM.
- State the final model: richer-feature CatBoost.
- Report MAE $108.90, RMSE $632.61, R2 0.8282, and WAPE 4.55%.

## 1:15-1:40 — Chronological validation

- Explain the January-August training and September-October holdout.
- Mention earlier expanding chronological folds.
- Explain that no random split or future target is used.

## 1:40-2:15 — Prediction audit

- Show `submission/validation_predictions.csv`: 12,000 rows and exact template IDs.
- Show `submission/december_predictions.csv`: 31 fixed-route December rows.
- Explain that richer-CatBoost predictions were used, not LightGBM predictions.

## 2:15-2:45 — Limitation

- Explain that actual rates above $8,000 are sparse and the model severely underpredicts the high-rate segment.
- State that weighting and residual experiments did not establish a jointly superior model.
- Conclude that richer CatBoost is retained with its known limitation.

## Suggested screen-sharing sequence

1. README.
2. Richer CatBoost source.
3. Comparison table or metrics file.
4. Submission validation output.
5. December prediction table.
6. Final report PDF.
