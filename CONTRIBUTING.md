# Contributing

Contributions that improve reproducibility, documentation, testing, or model
evaluation are welcome.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

## Before submitting a change

Run:

```bash
ruff check .
pytest
```

Keep reusable logic under `src/ai_text_detector/`, tests under `tests/`, and
exploratory analysis under `notebooks/`. Do not commit generated model files,
prediction exports, credentials, or private data.

For changes to metrics or model claims, include the data revision, random seed,
evaluation method, and enough information to reproduce the result.
