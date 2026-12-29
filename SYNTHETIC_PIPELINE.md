# The older pipeline: a dataset that was not real

Kept so the earlier results can be checked. The current project uses real patients and is described in the [README](README.md).

The first version trained on a popular Kaggle file. Its own page says the data is synthetic. Checking that file closely led to a second finding, and to dropping it as a source of medical claims.

**The diagnosis label follows one short rule.** Two or more warning signs plus an MMSE below 24 reproduces 95.6% of held-out labels, slightly more than a random forest using all 32 columns (94.9%). Models that score around 95% on it are rediscovering that rule, not learning about Alzheimer's.

![The label switches on at two signs plus a low MMSE](results/label_audit.png)

Full write-up: [LABEL_AUDIT.md](LABEL_AUDIT.md). This page describes the old pipeline.

## What the older pipeline does

- Loads a CSV of 2,149 synthetic patient-like rows
- Validates the expected columns
- Runs exploratory plots
- Splits the data into train / validation / test sets
- Trains logistic regression and a random forest
- Reports accuracy, F1, ROC-AUC, cross-validation, and bootstrap confidence intervals
- Runs a feature-set ablation so the accuracy number can be interpreted honestly
- Audits the label itself and recovers the rule behind it
- Saves plots and metrics under `results/`

## The synthetic dataset

The training file is adapted from:

- **Source:** [Alzheimer's Disease Dataset](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset) by Rabie El Kharoua
- **File:** `alzheimers_disease_data.csv`
- **License:** CC BY 4.0
- **Important:** the Kaggle data card states that this dataset was **synthetically generated for educational use** and may not reflect real-world data

The label is:

- `diagnosis = 0`: No Alzheimer's
- `diagnosis = 1`: Alzheimer's

This is **not** cognitively normal vs early MCI, and the file does **not** contain ADNI records or blood-brain barrier biomarkers such as plasma NfL, GFAP, albumin ratio, IL-6, TNF-α, CRP, or APOE4.

See [YOUR_DATA_GUIDE.md](YOUR_DATA_GUIDE.md) and [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md).

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
```

If Matplotlib cannot write its config directory:

```bash
export MPLCONFIGDIR="$(pwd)/.mplconfig"
python main.py --data-path data/alzheimers_disease_data_adapted.csv --research
```

Label audit and tests:

```bash
python src/label_audit.py
pytest -q
```

## How to read the current results

A high score on this file does **not** mean the model can detect Alzheimer's in real patients.

On the current synthetic data, the useful signal is concentrated in cognitive and functional columns such as `FunctionalAssessment`, `ADL`, `MMSE`, and `MemoryComplaints`. Demographic, lifestyle, history, and lab columns perform near chance when used alone. The ablation output in `results/ablation_metrics.csv` is there to make that visible.

Current numbers and interpretation are in [RESULTS.md](RESULTS.md).

## Limitations of the synthetic pipeline

- The dataset is synthetic and educational, not a real clinical cohort
- Some rows are clinically implausible, including diastolic blood pressure higher than systolic blood pressure
- Cognitive and functional scores are closely tied to the diagnosis label
- There is no external validation set
- Hyperparameters are defaults; this is still in progress
- Results must not be used for diagnosis, screening, or patient care
