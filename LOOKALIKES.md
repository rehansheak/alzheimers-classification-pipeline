# What else could make someone write like this?

Slow writing is not Alzheimer's. Age, sore hands, poor eyesight, Parkinson's disease or just being a careful writer can all cause it. This page covers three things: what I tested, what other people have already found, and what it would take to reach 95% on 1,000 real patients.

All numbers are in [results/lookalikes.json](results/lookalikes.json) and [results/parkinson_check.json](results/parkinson_check.json).

## 1. A model that cannot see speed

Run it with `python src/lookalikes.py`.

If someone makes the same movements 1.5 times slower, physics fixes what happens to every measurement. Times grow 1.5 times. Speeds shrink by 1.5, accelerations by 1.5², jerks by 1.5³. Sizes, pressure and pen lifts stay the same.

So I rescaled every person to **their own** average tempo. What is left is the pattern: which tasks cost *this* person extra time, how big they write, how hard they press, how often they lift the pen.

![Three models tested at equal speed and on altered healthy writers](results/lookalikes.png)

| Model | AUC, everyone (95% interval) | Accuracy | AUC, 32 pairs who write at the same speed |
|---|---:|---:|---:|
| Stopwatch | 0.91 (0.86 to 0.95) | 82% | 0.50, a coin flip |
| All 450 measurements | 0.96 (0.94 to 0.98) | 88% | 0.79 (0.66 to 0.89) |
| **Speed-free** | **0.96 (0.93 to 0.98)** | **88%** | 0.75 (0.65 to 0.85) |

**Throwing away a person's overall speed costs almost nothing.** The model beats the stopwatch without ever being told who is slow.

**The harder test is the last column.** Those 32 pairs are the fastest patients and the slowest healthy people. The speed-free model still beats a coin flip there, but it drops a long way. That is the honest answer to "what about a healthy slow writer?": better than before, not solved.

### Trying to fool it

I took the real healthy people and changed their numbers, then counted how many were wrongly flagged.

| Healthy people changed to be... | Stopwatch | All 450 | Speed-free |
|---|---:|---:|---:|
| unchanged | 16% | 12% | **10%** |
| 25% slower | 51% | 60% | **10%** |
| 50% slower | 74% | 95% | **10%** |
| older: 25% slower, 15% fainter | 51% | 76% | **18%** |
| Parkinson-like: 30% slower, 20% smaller | 52% | 91% | **4%** |
| writing 30% larger | **16%** | 16% | 34% |
| pressing 30% lighter | **16%** | 35% | 31% |

The first rows are the point of the design, so 10% staying at 10% is expected, not a discovery. The last two rows are the new weak spot: **the speed-free model leans on size and pressure**, so someone who writes large because they cannot see well could still be flagged.

**Do not trust the Parkinson-like row.** Section 2 tests real Parkinson's patients, and they are confused with Alzheimer's far more often than 4%. My simulation made writing slower and smaller but left pressure alone, and pressure turned out to matter most.

These are made-up changes to real people. They are **not** patients with Parkinson's or arthritis. How much to slow or shrink the writing was my choice. The direction comes from papers: older people write [slower and lighter](https://doi.org/10.1007/BF03324840) (abstract only), and people with Parkinson's write [slower and smaller](https://doi.org/10.1371/journal.pone.0097614).

## 2. Real Parkinson's patients

Run it with `python src/parkinson_check.py`. The recordings are [spiral tracings from 61 people with Parkinson's and 15 healthy people](data/PARKINSON_SOURCE.md) (Isenkul, Sakar and colleagues, [UCI dataset 395](https://doi.org/10.24432/C5Q01S), CC BY 4.0). They are set against DARWIN's two circle-tracing tasks.

The two studies used different tablets and shapes, so each patient group is compared only with the healthy people from its own study.

![How each measurement shifts in Alzheimer's and Parkinson's](results/parkinson_check.png)

**The two diseases look alike where I had hoped they would not.** A small model taught to spot Alzheimer's from circle tracing (time, speed and pressure) was shown the spirals:

| Who | People | Called "Alzheimer's" |
|---|---:|---:|
| People with Alzheimer's | 89 | 69% |
| **People with Parkinson's** | **61** | **74%** |
| Healthy, circles | 85 | 20% |
| Healthy, spirals | 15 | 33% |

It is really a "something is wrong with this person's hand" detector.

- **Pressure is the main reason.** Both groups of patients press more lightly and less evenly than healthy people, by about the same amount. A model using pressure alone flags 90% of the Parkinson's patients.
- **Speed is no help either.** One folder of Parkinson's patients was about as fast as the healthy people, and the other was faster.
- **Shape is the best lead.** How far the line wobbles from a smooth spiral separates Parkinson's from healthy in both folders (AUC 0.81 and 0.92), better than anything else measured. DARWIN's published table has no wobble measurement, so I cannot yet say whether people with Alzheimer's wobble too. **If they do not, wobble is the pattern that tells the two apart.**
- **The full model can do without pressure.** Taking all 50 pressure columns out of the 25-task speed-free model only moves its AUC from 0.96 to 0.95, and its accuracy from 88% to 86%. That removes the biggest known overlap at a small cost.

**How far to trust this.** It is a rough test. Only 15 healthy people drew spirals, so the ranges are wide: 76% (52% to 100%) in the first Parkinson's folder and 72% (36% to 94%) in the second. Tracing a spiral on a screen is not the same as tracing a circle on paper. The spiral data gives no ages. And this is the small tracing model, not the full 25-task one, which cannot be run on spirals.

**A trap in that dataset.** In its main folder, all 25 patients were recorded at one sampling rate and 14 of the 15 healthy people at another. That setting alone sorts 39 of 40 people correctly without looking at the drawing. Any model trained on the raw files could score about 97% and have learned nothing about Parkinson's. Here everyone is converted to the same rate and page shape first.

## 3. Shapes, pressure and everything beyond time

Each kind of measurement was given its own model.

| Kind | Columns | AUC alone |
|---|---:|---:|
| Time | 75 | 0.97 |
| Time, with overall speed removed | 75 | 0.95 |
| Pen lifts | 25 | 0.94 |
| Size and shape | 75 | 0.93 |
| Pressure | 50 | 0.92 |
| Tremor | 75 | 0.92 |
| Speed and smoothness | 150 | 0.91 |

**Size and shape alone reach 0.93 with no timing at all.** But putting everything together (0.96) does not beat timing alone (0.97). The factors mostly repeat each other, at least for this group of people.

One idea failed. I expected patients to be slow at *thinking* tasks but normal at simple tracing, which would separate a slow hand from a slow mind. The gap between the two gave an AUC of 0.51, which is nothing. In this dataset patients are slower at both by about the same amount.

**Fewer tasks.** With tasks chosen inside each training fold, 3 of the 25 give an AUC of 0.90, 5 give 0.92 and 10 give 0.94. The ones picked most often were writing a phone number from dictation (23), copying a postal form (19) and copying a set of words (17).

## 4. Has this been done before?

Parts of it have. I did not find another study that rescales DARWIN to each person's own tempo, but I may have missed one.

| Question | What was found | Source |
|---|---|---|
| Alzheimer's or Lewy body disease, from drawing | AUC 0.77 (47 and 27 patients). Alzheimer's against healthy was 0.80 | [Yamada 2022](https://doi.org/10.3233/JAD-220546) |
| Alzheimer's or Parkinson's, from handwriting | up to 91% on the best single task, but only about 21 patients (Alzheimer's or early memory loss) and 35 with Parkinson's, and the best of many tries | [Thebaud 2025](https://doi.org/10.1109/jbhi.2025.3625816) |
| Parkinson's or other tremors | 82% for essential tremor, 70% for functional tremor | [Tolonen 2015](https://doi.org/10.1109/bibe.2015.7367690) (abstract only) |
| Which tasks show memory problems in older adults | dictation did, simple dots and lines did not | [Galrinho 2026](https://doi.org/10.3389/fnhum.2026.1820193) (abstract only) |
| DARWIN, tested strictly | AUC 0.94 to 0.96 | [Fatima 2026](https://doi.org/10.1371/journal.pone.0361117) (abstract only) |
| DARWIN from raw pen data, 48 measurements per task | best of many set-ups 94.2%, the average of their strongest method 87.1% | [Akyürek Anacur 2026](https://doi.org/10.3390/diagnostics16050697) |

## 5. The 95% goal

**This project does not reach 95% on everyone. It gets 88%.** Two results are worth having instead.

**It reaches about 95% when it is allowed to say "not sure".** The model sets its own confidence cut-off inside the training data. It then answers for 76% of people and is right **94.7%** of the time (95% interval 91% to 98%). The other 24% would go to a doctor. For a screening tool that is a sensible design, and it is the closest I can honestly get to the target today.

**Nobody can prove 95% with 174 people.** To be confident the true figure is above 95%, a model would need 171 of 174 right. With 1,000 people it would need 964.

There are three reasons to doubt any 95% claim here, including mine if I ever make one.

1. **The labels are not 95% right.** Checked against autopsies, doctors' diagnoses of Alzheimer's caught [71% to 87% of true cases and correctly ruled out 44% to 71% of the others](https://doi.org/10.1097/NEN.0b013e31824b211b) (abstract only). A model trained on doctors' labels inherits their mistakes.
2. **Bigger studies score lower, not higher.** Two teams used tens of thousands of real clock drawings from a US national survey. They reached [77%](https://doi.org/10.3389/fneur.2022.896403) and [76.5%](https://doi.org/10.1002/alz70858_097670) balanced accuracy (both abstract only). The second one was tested at a different clinic.
3. **95% sounds better than it is.** If 1 person in 50 has the disease, a test that is right 95% of the time for both groups would still be wrong in 72% of its alarms.

## 6. The data that would settle it

| Dataset | Who | Why it matters | Access |
|---|---|---|---|
| [DARWIN 48-feature files](https://zenodo.org/records/18413419) | the same 174 people | more shape and curve measurements, may include the raw pen paths | free download, 1.8 GB |
| PaHaW | 37 Parkinson's, 38 healthy | words and sentences on a tablet | on request |
| NHATS clock drawings | tens of thousands of drawings from older Americans | the only realistic route to more than 1,000 people | free after registering |

None of these has been used here yet. The next test is simple to state: get DARWIN's raw pen paths, measure wobble on the circle tasks, and see whether people with Alzheimer's draw smooth circles.

**A correction.** An earlier version of this page listed [Smits 2014](https://doi.org/10.1371/journal.pone.0097614) as a free download of raw pen paths. It is not. The [public file](https://plos.figshare.com/articles/dataset/_Standardized_Handwriting_to_Assess_Bradykinesia_Micrographia_and_Tremor_in_Parkinson_s_Disease_/1034789) holds three supplementary figures and a methods document, with no recordings.
