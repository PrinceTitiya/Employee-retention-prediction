# Employee Retention Prediction

A **Machine Learning + Streamlit** web app that predicts whether an employee is likely to
**leave (churn)** or **stay**, based on standard HR metrics (satisfaction, workload, tenure,
department, salary, etc.).

---

## What it does

You give it an employee's HR profile — satisfaction score, last performance evaluation, number
of projects, average monthly hours, years at the company, department, salary band — and it
returns a **stay/leave prediction** along with a **confidence score**. You can predict one
employee at a time through a form, or upload a CSV to score a whole team at once.

---

## How it works (architecture, in plain terms)

Think of this project as two separate stages that never run in the same process:

```
┌─────────────────────┐        ┌──────────────────────────┐
│   1. TRAINING        │        │   2. SERVING              │
│   (Model.py)          │        │   (App.py)                 │
│                        │        │                            │
│  HR_Dataset2.csv       │        │  employee_churn_model.pkl  │
│        │               │        │        │                    │
│        ▼               │        │        ▼                    │
│  clean + preprocess    │        │  load pipeline (joblib)    │
│        │               │  ──▶   │        │                    │
│        ▼               │ saves  │        ▼                    │
│  fit RandomForest       │  the   │  Streamlit form / CSV      │
│        │               │  model │        │                    │
│        ▼               │        │        ▼                    │
│  save pipeline as .pkl │        │  predict() + show result   │
└─────────────────────────┘        └────────────────────────────┘
```

**Stage 1 — Training (`Model.py`)**
Run this offline, whenever you have new data or want to retrain. It:
1. Loads `HR_Dataset2.csv` and drops duplicate rows.
2. Builds a single scikit-learn **`Pipeline`** that bundles *preprocessing and the model
   together* — this is the key design choice. The pipeline internally:
   - Scales numeric columns (satisfaction, evaluation score, hours worked, etc.) with
     `StandardScaler`.
   - One-hot encodes `departments` (no ranking between departments).
   - Ordinally encodes `salary` (`low` < `medium` < `high`, since salary *does* have an order).
3. Fits a `RandomForestClassifier` on the preprocessed data.
4. Saves the **whole pipeline** (preprocessing + model as one object) to
   `employee_churn_model.pkl` using `joblib`.

Because the saved object is the *entire* pipeline and not just the bare model, the serving side
never has to re-implement scaling/encoding logic — it can hand the pipeline raw, untouched
columns and trust it to do the right thing. This avoids the classic bug where training-time and
serving-time preprocessing quietly drift apart.

**Stage 2 — Serving (`App.py`)**
This is what a user actually opens in the browser. It:
1. Loads `employee_churn_model.pkl` on startup (cached via `@st.cache_resource` so it's read
   from disk once, not on every interaction). If the file doesn't exist, it shows an error and
   stops instead of crashing.
2. Renders a form for a **single prediction**, or accepts a **CSV upload** for batch predictions.
3. Calls `pipeline.predict()` (and `predict_proba()` for a confidence score) directly on the raw
   input — no manual preprocessing code lives in `App.py` at all.
4. For batch mode, lets the user download the scored CSV.

`prediction-notebook.ipynb` is the exploratory notebook this was distilled from — it compares
Logistic Regression, Decision Tree, Random Forest, and XGBoost side by side (see
[Model comparison](#model-comparison) below) before landing on Random Forest for `Model.py`. It's
kept for reference, not part of the running app.

---

## Project structure

| File | Purpose |
|---|---|
| `Model.py` | Training script — builds the pipeline, fits it, prints metrics, saves `employee_churn_model.pkl` |
| `App.py` | Streamlit app — loads the saved pipeline and serves predictions (single + batch) |
| `HR_Dataset2.csv` | Training dataset (14,999 employee records) |
| `employee_churn_model.pkl` | Trained pipeline artifact consumed by `App.py` |
| `prediction-notebook.ipynb` | Exploratory notebook comparing multiple model types |
| `requirements.txt` | Python dependencies for training + serving |

---

## Getting started

```bash
# 1. Install dependencies
pip3 install -r requirements.txt

# 2. Train the model (reads HR_Dataset2.csv, writes employee_churn_model.pkl)
python3 Model.py

# 3. Run the web app
python3 -m streamlit run App.py
```

The app will be served locally (Streamlit prints the URL, typically `http://localhost:8501`).

> **Note:** these steps use `pip3`/`python3` explicitly, since plain `pip`/`python` aren't
> guaranteed to exist on every system (e.g. macOS with only the official Python installer).
> If your environment has `pip`/`python` aliased to Python 3, those work too.

---

## Using the app

**Single prediction** — fill in the form (satisfaction level, last evaluation, project count,
average monthly hours, tenure, work accident flag, promotion flag, department, salary band) and
click **Predict**. You'll get a stay/leave label plus a leave-probability percentage.

**Batch prediction** — upload a CSV with the same columns as the training data (including a
`departments`/`Departments ` and `salary` column), and the app scores every row, shows a preview,
and lets you download the full results as CSV.

---

## Feature schema

| Column | Type | Notes |
|---|---|---|
| `satisfaction_level` | numeric | 0.0 – 1.0 |
| `last_evaluation` | numeric | 0.0 – 1.0 |
| `number_project` | numeric | integer count |
| `average_montly_hours` | numeric | average monthly working hours |
| `time_spend_company` | numeric | years at the company |
| `Work_accident` | numeric | 0 = No, 1 = Yes |
| `promotion_last_5years` | numeric | 0 = No, 1 = Yes |
| `departments` | categorical (nominal) | e.g. sales, technical, support, IT, hr, management, ... |
| `salary` | categorical (ordinal) | `low` / `medium` / `high` |
| `left` | target | 0 = stayed, 1 = churned (training data only) |

---

## Results (`python3 Model.py`, Random Forest, `random_state=42`)

| Measure | Value |
|---|---|
| Accuracy when always guessing "stays" | 0.834 |
| 5-fold cross-validation accuracy | 0.985 (std 0.003) |
| 5-fold cross-validation F1 (leavers) | 0.953 (std 0.010) |
| 20% hold-out: precision / recall / F1 | 0.989 / 0.925 / 0.956 |

## Model comparison

The notebook evaluates four algorithms on the same preprocessing pipeline; Random Forest was
chosen for the shipped app because it gives the best overall balance of precision and recall on
this imbalanced dataset (~83% stayed vs. ~17% left):

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 0.84 | 0.52 | 0.22 |
| Decision Tree | 0.97 | 0.89 | 0.93 |
| **Random Forest** | **0.99** | **0.99** | 0.92 |
| XGBoost | 0.98 | 0.97 | **0.93** |

---

## Known limitations & things to check before real production use

This app is a solid working prototype, but a few things are worth knowing:

- **No automated tests, CI, or model versioning.** Retraining silently overwrites
  `employee_churn_model.pkl` with no history of previous versions or metrics.
- **No input validation beyond the Streamlit widgets.** Batch CSV uploads with malformed or
  missing columns will fail with a raw exception message rather than a friendly one.
- **Class imbalance.** Roughly 5x more "stayed" than "left" examples in the training data —
  Random Forest handles this reasonably well, but precision/recall should be re-checked after
  any retrain on new data.
- **Column name quirk.** The raw CSV header is `Departments ` (capitalized, trailing space);
  both `Model.py` and `App.py` rename it to `departments` — keep this in sync if the schema
  changes.
