# Reading Alzheimer's from handwriting, and testing how much of it is just time

This project uses **real patients**: handwriting measurements from 174 people, 89 with Alzheimer's disease and 85 healthy, in the public [DARWIN dataset](data/DARWIN_SOURCE.md) (CC BY 4.0).

It is a student research project. It is not a clinical tool and must not be used to judge anyone's health.

## Main finding

**One number, how long people take on average, gets most of the way to a model with 450 measurements.**

![Performance of five models, from a stopwatch to a random forest](results/handwriting.png)

| Model | Inputs | AUC (95% interval) | Accuracy |
|---|---:|---:|---:|
| Stopwatch | 1 | 0.91 (0.86 to 0.95) | 82% |
| Time on each task | 25 | 0.95 (0.92 to 0.98) | 86% |
| Everything, logistic regression | 450 | 0.94 (0.91 to 0.97) | 83% |
| Everything, random forest | 450 | **0.96 (0.94 to 0.98)** | **88%** |
| Everything except timing, random forest | 375 | 0.95 (0.93 to 0.98) | 87% |

- **People with Alzheimer's took about 17 seconds on a typical task. Healthy people took about 11.**
- The full model does beat the stopwatch, by 0.06 in AUC (95% interval 0.03 to 0.09).
- Removing every timing column barely hurts, so the pen movements carry information too. Slowness is a shortcut, not the only signal.

## But what if someone is just a slow writer?

Older people, people with sore hands and people with Parkinson's all write slowly too. So I built a second model that **cannot see how fast someone writes**. It rescales every person to their own tempo and looks only at the pattern that is left: which tasks cost them extra time, how big they write, how hard they press.

![Three models tested at equal speed and on altered healthy writers](results/lookalikes.png)

- **It is just as good:** AUC 0.96 and 88% accuracy, the same as using everything.
- **Slowing a healthy person down no longer fools it.** Made 50% slower on the computer, 95% of healthy people were flagged by the full model and 10% by this one.
- **It is not solved.** Among 32 pairs of patients and healthy people who write at the same speed, it drops to an AUC of 0.75. It is also more easily fooled by people who write large.
- **Shape matters.** Size and shape alone, with no timing at all, reach an AUC of 0.93.
- **95% is not reached for everyone, and 174 people could not prove it.** If the model may say "not sure", it answers for 76% of people and is right 94.7% of the time (91% to 98%).

### Tested on real Parkinson's patients

![How each measurement shifts in Alzheimer's and Parkinson's](results/parkinson_check.png)

A small model taught Alzheimer's from circle tracing calls **74% of 61 people with Parkinson's "Alzheimer's"**, about as often as it flags real Alzheimer's patients (69%). Both diseases make people press more lightly and less evenly. This is a rough comparison across two studies with only 15 healthy spiral drawers, but the warning is clear: **these signs show that something is wrong, not which disease it is.** The best lead for telling them apart is how much the drawn line wobbles.

[LOOKALIKES.md](LOOKALIKES.md) has the full results, what other papers found about Parkinson's and Lewy body disease, and which datasets would settle it.

## Why the way you test matters

With 450 columns and 174 people, some columns will match the diagnosis by luck. If you pick the best 20 columns using everyone, and only then split into training and test sets, the test is no longer fair.

| Labels | Best 20 chosen inside each fold | Best 20 chosen on everyone first |
|---|---:|---:|
| Real | 83% | 86% |
| **Shuffled, so 50% is the truth** | **51%** | **64%** (up to 73%) |

The right-hand column finds a "signal" in pure noise. That is one way a small medical dataset can produce impressive accuracy that would not hold up on new patients.

## What is known already

Others have found that timing matters in DARWIN, and several 2026 papers use strict nested testing, including [Fatima and colleagues in PLOS ONE](https://doi.org/10.1371/journal.pone.0361117). What this repository adds is small and specific: a one-number baseline that any new DARWIN model should have to beat, and a shuffled-label test that shows how large the selection error gets on this exact table.

## Limits

- 174 people from one study, measured on one kind of tablet. Nothing here has been checked on a second group.
- About half of this group has Alzheimer's. In the general public the share is far lower, so the accuracy would not carry over.
- Slowness has many causes, such as arthritis, poor eyesight, medication or being unfamiliar with a tablet. The speed-free model helps with this, but Parkinson's patients are still easily confused with Alzheimer's patients.
- Model settings were fixed after a first look at the data, so small differences between models mean little.

## Run it

```bash
pip install -r requirements.txt
python src/handwriting.py     # about 2 minutes
python src/lookalikes.py      # about 10 minutes
python src/parkinson_check.py # about 2 minutes
pytest -q
```

---

# Where this project started: a dataset that was not real

The first version trained on a popular Kaggle file. Its own page says the data is synthetic. Checking that file closely led to a second finding, and to dropping it as a source of medical claims.

**The diagnosis label follows one short rule.** Two or more warning signs plus an MMSE below 24 reproduces 95.6% of held-out labels, slightly more than a random forest using all 32 columns (94.9%). Models that score around 95% on it are rediscovering that rule, not learning about Alzheimer's.

![The label switches on at two signs plus a low MMSE](results/label_audit.png)

Full write-up: [LABEL_AUDIT.md](LABEL_AUDIT.md). The rest of this page describes that older pipeline.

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

## Project structure

```
.
├── data/
│   ├── placeholder_schema.csv
│   └── alzheimers_disease_data_adapted.csv
├── scripts/
│   └── adapt_alzheimers_disease_data.py
├── src/
│   ├── validate_schema.py
│   ├── eda.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── ablation.py
│   ├── handwriting.py
│   ├── lookalikes.py
│   ├── parkinson_check.py
│   ├── label_audit.py
│   └── explain.py
├── tests/
├── results/
├── main.py
├── LOOKALIKES.md
├── LABEL_AUDIT.md
├── RESULTS.md
├── RESEARCH_MODE.md
├── NEXT_STEPS.md
└── README.md
```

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

## What I am working on next

1. Get the raw pen paths for DARWIN and check whether people with Alzheimer's wobble like people with Parkinson's
2. Find a study that recorded both diseases on the same tablet
3. See [LOOKALIKES.md](LOOKALIKES.md) and [NEXT_STEPS.md](NEXT_STEPS.md)

## Data credits

- **DARWIN handwriting:** N. D. Cilia, G. De Gregorio, C. De Stefano, F. Fontanella, A. Marcelli, A. Parziale (2022), [paper](https://doi.org/10.1016/j.engappai.2022.104822), CC BY 4.0. [Details](data/DARWIN_SOURCE.md)
- **Parkinson's spiral drawings:** M. Isenkul, B. Sakar and colleagues (2013), UCI Machine Learning Repository, [doi 10.24432/C5Q01S](https://doi.org/10.24432/C5Q01S), CC BY 4.0. [Details and papers to cite](data/PARKINSON_SOURCE.md)
- **Synthetic Alzheimer's table:** Rabie El Kharoua, [Kaggle](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset), CC BY 4.0

## Disclaimer

This repository is for education and portfolio demonstration only. It is not intended for clinical diagnosis or medical decision-making.
