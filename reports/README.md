# Reports

This directory contains small, reproducible result summaries. Large
document-level prediction exports are generated under `reports/predictions/`
and intentionally ignored by Git.

## Included results

- `baseline_validation.json`: metrics from the default stratified 80/20
  validation run of the TF-IDF and Logistic Regression baseline.
- `current_test_summary.json`: aggregate AI prediction counts and two-sided 95%
  Wilson intervals for the two supplied test sets.

Recreate these results from the repository root:

```bash
python -m ai_text_detector.train

python -m ai_text_detector.predict \
  --model artifacts/tfidf_logistic.joblib \
  --input data/raw/test_Abst_A.csv \
  --output reports/predictions/test_set_a.csv

python -m ai_text_detector.predict \
  --model artifacts/tfidf_logistic.joblib \
  --input data/raw/test_Abst_B.csv \
  --output reports/predictions/test_set_b.csv

python -m ai_text_detector.summarize \
  --input reports/predictions/test_set_a.csv \
  --input reports/predictions/test_set_b.csv \
  --output reports/current_test_summary.json
```
