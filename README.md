# Reading Alzheimer's from handwriting, and testing how much of it is just time

This project uses **real patients**: handwriting measurements from 174 people, 89 with Alzheimer's disease and 85 healthy, in the public [DARWIN dataset](data/DARWIN_SOURCE.md) (CC BY 4.0).

It is a student research project. It is not a clinical tool and must not be used to judge anyone's health.

## The short version

- **Speed alone goes a long way.** One number, average time per task, reaches an AUC of 0.91. All 450 measurements reach 0.96. (0.5 is guessing, 1 is perfect.)
- **Speed is not needed.** A model that cannot see how fast someone writes does just as well: AUC 0.96, 88% accuracy.
- **It is not just age.** The patients are 8 years older on average, but the model works almost as well on people of the same age (AUC 0.94).
- **It cannot tell Alzheimer's from Parkinson's yet.** A small model taught Alzheimer's also flagged 74% of 61 people with Parkinson's.
- **Letting each kind of measurement vote works best so far.** Accuracy goes from 88% to 90%, and false alarms fall from 10% to 7%. Writing large no longer fools it.
- **It does not reach 95% on everyone.** When it may say "not sure", it answers for 85% of people and is right 95.8% of the time (93% to 98%).

## How far does a stopwatch get?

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

Older people, people with sore hands and people with Parkinson's all write slowly too. So there is a second model that **cannot see how fast someone writes**. It rescales every person to their own tempo and looks only at the pattern that is left: which tasks cost them extra time, how big they write, how hard they press.

![Three models tested at equal speed and on altered healthy writers](results/lookalikes.png)

- **It is just as good:** AUC 0.96 and 88% accuracy, the same as using everything.
- **Slowing a healthy person down no longer fools it.** Made 50% slower on the computer, 95% of healthy people were flagged by the full model and 10% by this one.
- **It is not solved.** Among 32 pairs of patients and healthy people who write at the same speed, it drops to an AUC of 0.75. It was also easily fooled by people who write large, which the next section fixes.
- **Shape matters.** Size and shape alone, with no timing at all, reach an AUC of 0.93.
- **95% is not reached for everyone, and 174 people could not prove it.** Even a perfect-looking score on a group this small leaves room for doubt.

### Six small models and a vote

The speed-free model still saw how large people write and how hard they press. Somebody with poor eyesight who writes large could be flagged for that alone. So I took those two habits out as well, by comparing each person with their own average. Then each kind of measurement got its own model: time, speed, tremor, size and shape, pressure, and pen lifts. The six votes count equally.

| | Speed-free, before | Six votes |
|---|---:|---:|
| AUC, everyone | 0.956 | **0.976** |
| Accuracy | 88% | **90%** (86% to 94%) |
| Patients caught | 86% | 87% |
| Healthy people wrongly flagged | 10% | **7%** |
| ...after making them write 30% larger | 34% | **7%** |
| ...after making them press 30% lighter | 31% | **7%** |
| AUC on 32 pairs who write at the same speed | 0.75 | **0.86** |

- **Which kind matters most?** None of them by much. Time gets 22% of the weight and tremor 12%, and weighting the votes that way did no better than counting them equally.
- **The larger writing and lighter pressing are simulated**, so 7% staying at 7% is what the design should do. The real gains are the first four rows and the last one.
- **I tried several versions on the same 174 people.** That makes the best one look a little better than it is. Only new patients can settle it.

### Is it just age?

![The models at equal age, and wobble in both diseases](results/same_age.png)

The DARWIN table gives no ages. The team's [picture set](data/DARWIN_I_SOURCE.md) does, and the Alzheimer's group turns out to be **8 years older** (71.7 against 63.8).

- **Age does not explain it.** In 53 pairs of the same age, the speed-free model still reaches an AUC of 0.94.
- **Older healthy people are flagged more often:** 19% of those 70 and over, against 1% of those under 60.

### Tested on real Parkinson's patients

![How each measurement shifts in Alzheimer's and Parkinson's](results/parkinson_check.png)

A small model taught Alzheimer's from circle tracing calls **74% of 61 people with Parkinson's "Alzheimer's"**, about as often as it flags real Alzheimer's patients (69%). Both diseases make people press more lightly and less evenly. This is a rough comparison across two studies with only 15 healthy spiral drawers, but the warning is clear: **these signs show that something is wrong, not which disease it is.**

I hoped wobbly lines would tell the two apart. They do not: people with Alzheimer's wobble too.

[LOOKALIKES.md](LOOKALIKES.md) has the full results, what other papers found about Parkinson's and Lewy body disease, and which datasets would settle it.

### Tested on people from another country

Researchers in Milan recorded [210 healthy people and 12 people with dementia](data/MILAN_SOURCE.md) signing, writing words and writing a sentence. I taught a small model on DARWIN only, using the two measurements both studies share (time and pressure), and then scored Milan.

- **It ranks people well.** Against healthy people aged 80 and over, the AUC is 0.97 (95% interval 0.91 to 1.00). With only 12 patients, that could easily be luck in part.
- **It cannot be used on very old people as it is.** It flagged all 12 people with dementia, but also **13 of the 21** healthy people aged 80 and over. Among healthy people under 40 it flagged 7 of 85.

So slow, light writing shows up in dementia in a second country too, but the cut-off learned on people in their 60s and 70s is wrong for people in their 80s. This is a two-measurement model, not the six-model vote, because Milan did not record what the others need.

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

- The main results come from 174 people in one study, on one kind of tablet. The full model has not been tested on a second group. The Milan check uses a much smaller model, and only 12 people with dementia of an unstated kind. The Parkinson's comparison is rough, because it joins two studies.
- About half of this group has Alzheimer's. In the general public the share is far lower, so the accuracy would not carry over.
- The patients are older than the healthy people. The same-age test above deals with that, but it leaves only 53 pairs.
- Slowness has many causes, such as arthritis, poor eyesight, medication or being unfamiliar with a tablet. The speed-free model helps with this, but Parkinson's patients are still easily confused with Alzheimer's patients.
- Model settings were fixed after a first look at the data, so small differences between models mean little.

## How I worked on this

I chose the question and set the direction. I wanted to separate Alzheimer's from the other reasons people write slowly, look at shape and not only speed, and judge every part of the writing together. That last idea became the six-way vote, which took accuracy from 88% to 90% and cut false alarms from 10% to 7%. I also pushed on what the model gets wrong: slow writers, older people, and people who write large.

Claude, an AI model, was my coding partner. It wrote the code, ran the tests and suggested several of the methods, including the stopwatch baseline and the same-age test.

## Run it

```bash
pip install -r requirements.txt
python src/handwriting.py     # about 2 minutes
python src/lookalikes.py      # about 10 minutes
python src/own_hand.py        # about 20 minutes
python src/parkinson_check.py # about 2 minutes
python src/second_group.py    # a few seconds
python src/same_age.py path/to/archive.zip   # needs a Kaggle download, about 2 minutes
pytest -q
```

| File | What it does |
|---|---|
| `src/handwriting.py` | stopwatch against the full models |
| `src/lookalikes.py` | the speed-free model, same-speed pairs, "not sure" answers |
| `src/own_hand.py` | takes out writing size and pressure habits, then lets six small models vote |
| `src/parkinson_check.py` | real Parkinson's patients |
| `src/second_group.py` | a small model taught on DARWIN and scored on people in Milan |
| `src/same_age.py` | people of the same age, and wobble in both diseases |
| `data/` | the datasets, each with a page on its source and licence |
| `results/` | every number and figure on this page |

## Where this project started

The first version trained on a popular Kaggle file whose own page says the data is synthetic. Checking it showed that [the diagnosis label follows one short rule](LABEL_AUDIT.md): two or more warning signs plus an MMSE below 24 reproduces 95.6% of held-out labels. Models that score around 95% on that file are rediscovering the rule, not learning about Alzheimer's. I moved to real patients after that.

The old code still runs. [SYNTHETIC_PIPELINE.md](SYNTHETIC_PIPELINE.md) describes it.

## What I am working on next

1. Test the six votes on people from a second study
2. Find a study that recorded several diseases on the same tablet, with ages
3. Make fewer mistakes on healthy people over 70
4. More in [NEXT_STEPS.md](NEXT_STEPS.md)

## Data credits

- **DARWIN handwriting:** N. D. Cilia, G. De Gregorio, C. De Stefano, F. Fontanella, A. Marcelli, A. Parziale (2022), [paper](https://doi.org/10.1016/j.engappai.2022.104822), CC BY 4.0. [Details](data/DARWIN_SOURCE.md)
- **DARWIN-I pictures and ages:** T. D'Alessandro and the DARWIN team, [Kaggle](https://www.kaggle.com/datasets/tizianadalessandro/darwin-i), [paper](https://doi.org/10.1109/JBHI.2021.3101982). Not copied here. [Details](data/DARWIN_I_SOURCE.md)
- **Parkinson's spiral drawings:** M. Isenkul, B. Sakar and colleagues (2013), UCI Machine Learning Repository, [doi 10.24432/C5Q01S](https://doi.org/10.24432/C5Q01S), CC BY 4.0. [Details and papers to cite](data/PARKINSON_SOURCE.md)
- **Milan handwriting:** A. N. Preti and N. Bolognini (2026), [doi 10.5281/zenodo.19498305](https://doi.org/10.5281/zenodo.19498305), CC BY 4.0, cut down to the columns used here. [Details](data/MILAN_SOURCE.md)
- **Synthetic Alzheimer's table:** Rabie El Kharoua, [Kaggle](https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset), CC BY 4.0

## Disclaimer

This repository is for education only. It is not intended for clinical diagnosis or medical decision-making.
