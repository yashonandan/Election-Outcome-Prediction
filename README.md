# Election Outcome Prediction System Using Machine Learning

This project predicts whether a candidate is likely to win an Indian Lok Sabha election using historical election results from 2009 to 2019.

The repository contains the full process for:
- obtaining and loading election data,
- cleaning and transforming it,
- training and comparing machine learning models,
- analyzing model interpretability with SHAP,
- and delivering an interactive Streamlit dashboard.

This README is written as both a user guide and a project-report blueprint.

## Contents

- [Project overview](#project-overview)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Dataset preparation](#dataset-preparation)
- [Pipeline execution](#pipeline-execution)


- [Modeling approach](#modeling-approach)
- [Feature set](#feature-set)
- [SHAP interpretability](#shap-interpretability)
- [Streamlit dashboard](#streamlit-dashboard)
- [Artifacts and outputs](#artifacts-and-outputs)
- [Report generation guide](#report-generation-guide)
- [Troubleshooting](#troubleshooting)

## Project overview

The system is designed to forecast Lok Sabha election winners at a constituency level using historical election features and candidate vote performance.

Key goals:
- create a clean dataset for Maharashtra Lok Sabha elections,
- build multiple classification models,
- compare model performance with standard metrics,
- explain model decisions with feature importance,
- and present results through an interactive dashboard.

## Project structure

```text
Election_Prediction_System/
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── visualization.py
│   └── utils.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT_OUTLINE.md
├── PPT_OUTLINE.md
└── main.py
```

## Installation

Create and activate a Python environment, then install dependencies:

```bash
cd "Election_Prediction_System"
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -r requirements.txt
```

If you are on macOS/Linux, use:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset preparation

### Local raw dataset path

The current pipeline expects a local raw dataset file at:

```
C:\Users\Yashonandan HM\Downloads\election_result_2009_2019.csv
```

This path is defined in `src/utils.py` by the `prepare_raw_dataset()` function.

### If the file is missing

Place the CSV file at the above path, or update `src/utils.py` to point to your local dataset location.

> Note: The Streamlit dashboard does not download data directly at runtime. It loads the processed file from `data/processed/processed_loksabha_elections.csv`.

## Pipeline execution

Run the complete pipeline from the repository root:

```bash
python main.py
```

This command performs the following steps:

1. Ensure output directories exist.
2. Load the raw dataset from the configured local path.
3. Clean and canonicalize raw columns.
4. Convert numeric and percentage fields.
5. Create the binary `winner` target if needed.
6. Save the cleaned processed dataset.
7. Train candidate models and compare their performance.
8. Persist the selected pipeline and metrics.

### Optional visualization and SHAP

To generate chart artifacts:

```bash
python main.py --visualizations
```

To generate SHAP explainability artifacts:

```bash
python main.py --shap
```

To generate both visualizations and SHAP:

```bash
python main.py --visualizations --shap
```

## Modeling approach

The training pipeline in `src/train.py` builds and evaluates these model candidates:

- `Decision Tree`
- `Random Forest`
- `Support Vector Machine` (SVM with RBF kernel)
- `XGBoost` (if installed)

Each candidate is trained inside a scikit-learn `Pipeline` with:
- preprocessing for numeric scaling,
- one-hot encoding for categorical features,
- imputation for missing values.

### Model selection

Models are compared using:
- accuracy
- precision
- recall
- F1 score
- ROC AUC
- cross-validation F1 (`CV F1`)

The preferred selection order is:
1. F1 score
2. ROC AUC
3. accuracy

The best model is saved to `models/model.pkl` and its schema is saved to `models/feature_schema.json`.

## Feature set

The system uses the following features for model training:

- `state` (categorical)
- `constituency` (categorical)
- `party` (categorical)
- `votes` (numeric)
- `total_voters` (numeric)
- `vote_percentage` (numeric)
- `turnout_percentage` (numeric)
- `year` (numeric)

### Feature engineering

The preprocessing layer also:
- canonicalizes column names from raw data,
- converts strings like `75%` and `2,500` into numeric values,
- derives `vote_percentage` from `votes` and `total_voters` when missing,
- creates the binary `winner` label from available rank/result/vote data.

## SHAP interpretability

The pipeline supports SHAP explainability in `src/train.py`.

### What SHAP does

- SHAP computes feature importance scores for model predictions.
- It assigns each feature a contribution value for every prediction.
- Higher absolute SHAP values indicate stronger influence.
- It helps explain why the model prefers one candidate over another.

### How SHAP is generated

When `--shap` is passed, the pipeline:
- selects a sample of processed training rows,
- transforms them with the trained preprocessing pipeline,
- creates a SHAP explainer for the chosen model,
- computes SHAP values for the positive (winning) class,
- saves global feature importance metrics and plots.

### SHAP outputs

- `reports/shap_feature_importance.csv`
- `reports/figures/shap_summary_plot.png`
- `reports/figures/shap_bar_plot.png`

## Streamlit dashboard

Launch the dashboard after the full pipeline has completed:

```bash
streamlit run app/app.py
```

Open the app at:

```text
http://localhost:8501
```

### Dashboard pages

- **Overview**
  - dataset metrics,
  - constituency counts,
  - average turnout,
  - top party wins,
  - sample historical records.

- **Prediction**
  - choose a constituency,
  - predict the likely winning party,
  - view forecast strength,
  - compare top party probabilities,
  - inspect candidate history and trends.

- **Model comparison**
  - view percentage-formatted metrics,
  - see the selected best model,
  - read the rationale used for selection.

## Artifacts and outputs

The pipeline saves the following artifacts:

### Data outputs
- `data/processed/processed_loksabha_elections.csv`
- `data/processed/eda_summary.json`

### Model artifacts
- `models/model.pkl`
- `models/feature_schema.json`
- `models/preprocessor.pkl` *(if created by training pipeline)*
- `models/encoders.pkl` *(if created by training pipeline)*
- `models/scaler.pkl` *(if created by training pipeline)*

### Evaluation and interpretability
- `reports/model_comparison.csv`
- `reports/feature_importance.csv`
- `reports/shap_feature_importance.csv`

### Visualization outputs
- `reports/figures/party_wise_seat_distribution.png`
- `reports/figures/state_wise_election_analysis.png`
- `reports/figures/constituency_analysis.html`
- `reports/figures/vote_share_distribution.png`
- `reports/figures/candidate_votes_distribution.png`
- `reports/figures/winning_percentage_by_party.png`
- `reports/figures/correlation_heatmap.png`
- `reports/figures/top_parties_by_votes.html`
- `reports/figures/shap_summary_plot.png`
- `reports/figures/shap_bar_plot.png`

## Project report guide

Use this section to build a complete project report directly from the README.

### 1. Introduction
- Describe the project goal: predicting Lok Sabha election winners using historical data.
- Explain the scope: Maharashtra constituency forecasting and model comparison.
- Mention the dataset span: 2009–2019.

### 2. Data collection and preparation
- Document the raw data source and the local path expected by the pipeline.
- Explain how `src/utils.py` loads the CSV and why local access is required.
- Describe the preprocessing steps in `src/preprocessing.py`:
  - canonicalizing columns,
  - numeric conversion,
  - missing-value handling,
  - target creation,
  - vote percentage derivation.

### 3. Feature engineering
- List the features used for modeling.
- Explain derived fields such as `vote_percentage` and `turnout_percentage`.
- Clarify how categorical values are normalized.

### 4. Models and methodology
- List the candidate models: Decision Tree, Random Forest, SVM, XGBoost.
- Describe the training pipeline and use of scikit-learn `Pipeline`.
- Explain preprocessing: median imputation, standard scaling, one-hot encoding.
- State the model selection criteria: F1, ROC AUC, accuracy.

### 5. Evaluation results
- Report the metrics saved in `reports/model_comparison.csv`.
- Include accuracy, precision, recall, F1, ROC AUC, CV F1.
- Mention that the dashboard formats these metrics as percentages.

### 6. Interpretability and SHAP
- Explain what SHAP is and why it is useful.
- Describe how SHAP is generated in `src/train.py`.
- Include the resulting outputs and images.

### 7. Dashboard and user experience
- Describe the Streamlit pages and their purpose.
- Explain how to use the prediction page and the forecast strength indicator.
- Mention the model comparison tab and rationale display.

### 8. Artifacts and reproducibility
- List the generated files and folders.
- Describe how to reproduce the full pipeline using `main.py`.
- Explain the optional flags for visualization and SHAP.

### 9. Conclusion and future work
- Summarize the strengths of the solution.
- Suggest future improvements such as additional datasets, feature selection, or real-time updates.

## Troubleshooting

### Missing raw dataset

If you see:

```text
FileNotFoundError: Local dataset not found at C:\Users\Yashonandan HM\Downloads\election_result_2009_2019.csv
```

then place the dataset at that path or update `src/utils.py`.

### Missing processed data

Run:

```bash
python main.py
```

before launching Streamlit.

### Streamlit launch

Use one of these commands:

```bash
streamlit run app/app.py
```

or:

```bash
python -m streamlit run app/app.py
```

Do not use `python -m run streamlit app/app.py`.
