# Prediction Verification

## Selected Model

- Model: richer-feature CatBoost
- Checkpoint: `outputs/catboost_richer/catboost_richer_model.cbm`
- Implementation: `src/catboost_richer_features.py`
- Checkpoint SHA-256: `723aea4866bd8e915349f791d94c7a8ce493272f49a7c7aaad4090a81b669a78`
- Checkpoint size: 2,612,908 bytes

## Validation Predictions

- File: `submission/validation_predictions.csv`
- Rows: 12000
- Columns: exactly `load_id,predicted_rate`
- Template IDs matched: True
- Validation IDs matched in original order: True
- Missing IDs: 0
- Duplicate IDs: 0
- Unique IDs: 12000
- Finite predictions: True
- Strictly positive predictions: True

The final file is copied from the richer-CatBoost audit prediction file and preserves template row order.

## Reproducibility Against Existing Richer CatBoost

- September-October holdout rows: 9523
- Maximum absolute difference: 0.0
- Exact reproducibility check: True

The loaded checkpoint reproduced the existing richer CatBoost holdout predictions exactly.

## December Predictions

- File: `submission/december_predictions.csv`
- Rows: 31
- Columns: exactly `pickup,delivery,distance,equipment,weight,date,predicted_rate`
- Original input columns and row order preserved: True
- Finite predictions: True
- Strictly positive predictions: True

The richer-CatBoost audit predictions were used, not the earlier LightGBM December predictions.
