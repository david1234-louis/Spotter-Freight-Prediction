# Final Submission Checklist

| Item | Status | Evidence |
|---|---|---|
| Richer CatBoost checkpoint verified | COMPLETE | `outputs/catboost_richer/catboost_richer_model.cbm` |
| Validation CSV created | COMPLETE | `submission/validation_predictions.csv` |
| Validation 12,000 rows verified | COMPLETE | 12,000 unique template-aligned IDs |
| December CSV created | COMPLETE | `submission/december_predictions.csv` |
| December 31 rows verified | COMPLETE | Fixed Lexington-Fort Wayne route, December 1-31 |
| Richer-CatBoost December predictions used | COMPLETE | Audit source documented |
| Official scorer status | PENDING/BLOCKED | No score.py or official scorer found |
| README verification | COMPLETE | Project README updated |
| Git repository verification | PENDING/BLOCKED | Project directory is not initialized as a Git repository; see `repository_preparation.md` |
| Requirements verification | COMPLETE | `requirements.txt` present |
| Technical report availability | COMPLETE | DOCX and PDF in `outputs/final_report/` |
| Loom recording | PENDING | User must record and provide Loom URL |
| Git commit/push | PENDING | Requires explicit approval |

## Outstanding Manual Steps

1. Record the Loom demonstration.
2. Provide the Loom URL.
3. Initialize a Git repository only if desired.
4. Add remote and publish only with explicit approval.
5. Run the official scorer if an assessment-provided scorer is supplied later.
