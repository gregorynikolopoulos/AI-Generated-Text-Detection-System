# Dataset documentation

The repository contains one labeled training file and two unlabeled evaluation
files. All three are stored under `data/raw/` and are used for research and
coursework experiments.

## Files and schemas

| File | Rows | Columns | Purpose |
| --- | ---: | --- | --- |
| `raw/ai_hum_text.csv` | 100,561 | `Text`, `Class` | Supervised training and validation |
| `raw/test_Abst_A.csv` | 1,000 | `clean_abstract` | Unlabeled prediction set A |
| `raw/test_Abst_B.csv` | 1,000 | `clean_abstract` | Unlabeled prediction set B |

`Class` has two values:

- `AI`: text labeled as AI-generated.
- `Human`: text labeled as human-written.

## Known limitations

- The repository does not currently document the original source, collection
  process, or license of these datasets. Those details should be added before
  redistribution or use beyond the original coursework context.
- The training distribution is moderately imbalanced: 62,701 AI samples and
  37,860 human samples.
- Some quoted abstracts contain embedded line breaks. Count logical CSV records
  with a CSV parser rather than a line-counting utility.
- Labels and predictions should not be interpreted as proof of authorship.

## Expected data checks

The reusable baseline validates column names, missing text, empty text, and
unexpected class labels before training or prediction. Future data releases
should also document duplicate handling, provenance, language, collection
dates, and possible overlap between training and evaluation sets.
