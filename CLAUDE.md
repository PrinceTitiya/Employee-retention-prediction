# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A small ML + Streamlit app that predicts employee churn ("left" the company or not) from HR
metrics, trained on `HR_Dataset2.csv`. There is no test suite, linter, or build system — this is
a two-script project (`Model.py` trains, `App.py` serves).

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model — reads HR_Dataset2.csv, writes employee_churn_model.pkl
python3 Model.py

# Run the web app (requires employee_churn_model.pkl to exist)
python3 -m streamlit run App.py
```

There are no automated tests, lint config, or CI in this repo. `prediction-notebook.ipynb` is the
original exploratory notebook (compares LogisticRegression, DecisionTree, RandomForest, XGBoost)
that `Model.py` was distilled from — it's a reference/scratch artifact, not part of the app.

## Architecture

- **`Model.py`** — training script. Loads `HR_Dataset2.csv`, builds an sklearn `Pipeline`
  (`ColumnTransformer` preprocessing → `RandomForestClassifier`), fits it, prints
  accuracy/precision/recall, and serializes the *entire pipeline* (preprocessing + model) to
  `employee_churn_model.pkl` via `joblib`. Because the fitted object is the full pipeline, raw
  (unscaled/unencoded) feature columns can be passed straight to `.predict()` at inference time —
  `App.py` relies on this.
- **`App.py`** — Streamlit UI. Loads `employee_churn_model.pkl` (fails gracefully with an
  on-screen error + `st.stop()` if it's missing, prompting the user to run `Model.py` first).
  Offers two modes: a single-row form-based prediction, and batch prediction via CSV upload
  (must contain the same raw columns as the training data).
- **Feature schema** (must stay in sync between `Model.py`'s `ColumnTransformer` and `App.py`'s
  input form/CSV expectations):
  - Numeric (StandardScaler): `satisfaction_level`, `last_evaluation`, `number_project`,
    `average_montly_hours`, `time_spend_company`, `Work_accident`, `promotion_last_5years`
  - Nominal (OneHotEncoder): `departments`
  - Ordinal (OrdinalEncoder): `salary` (`low` < `medium` < `high`)
  - Target: `left` (0 = stayed, 1 = churned)
- **Column name normalization**: the raw CSV header is `Departments ` (capitalized, trailing
  space). Both `Model.py` and `App.py` independently rename it to `departments` if present —
  keep this rename in both places if the schema changes.
- **Filename casing gotcha**: `Model.py` reads `HR_dataset2.csv` (lowercase `d`) but the file in
  the repo is `HR_Dataset2.csv` (capital `D`). This only works on case-insensitive filesystems
  (default macOS/Windows); it will `FileNotFoundError` on case-sensitive filesystems (most Linux
  setups, including CI).
