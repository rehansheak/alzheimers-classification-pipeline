# What else could make someone write like this?

Slow writing is not Alzheimer's. Age, sore hands, poor eyesight, Parkinson's disease or just being a careful writer can all cause it. This page covers three things: what I tested, what other people have already found, and what it would take to reach 95% on 1,000 real patients.

All numbers are in [results/lookalikes.json](results/lookalikes.json), [results/parkinson_check.json](results/parkinson_check.json) and [results/same_age.json](results/same_age.json).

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

The first rows are the point of the design, so 10% staying at 10% is expected, not a discovery. The last two rows are the new weak spot: **the speed-free model leans on size and pressure**, so someone who writes large because they cannot see well could still be flagged. Section 1b fixes that.

**Do not trust the Parkinson-like row.** Section 2 tests real Parkinson's patients, and they are confused with Alzheimer's far more often than 4%. My simulation made writing slower and smaller but left pressure alone, and pressure turned out to matter most.

These are made-up changes to real people. They are **not** patients with Parkinson's or arthritis. How much to slow or shrink the writing was my choice. The direction comes from papers: older people write [slower and lighter](https://doi.org/10.1007/BF03324840) (abstract only), and people with Parkinson's write [slower and smaller](https://doi.org/10.1371/journal.pone.0097614).

## 1b. Taking out size and pressure too, then voting

Run it with `python src/own_hand.py`. Everything is in [results/own_hand.json](results/own_hand.json).

Each person is now compared with their own average tempo, size and pressure. Then there are six models, one for each kind of measurement, and they vote.

| Healthy people wrongly flagged when changed to be... | Speed-free | Speed and size out | All three out | Six votes |
|---|---:|---:|---:|---:|
| unchanged | 10% | 10% | 11% | **7%** |
| 50% slower | 10% | 10% | 11% | **7%** |
| writing 30% larger | 34% | 10% | 11% | **7%** |
| writing 60% larger | 52% | 10% | 11% | **7%** |
| pressing 30% lighter | 31% | 31% | 11% | **7%** |
| large, slow and light together | 52% | 31% | 11% | **7%** |

| Model | AUC, everyone | Accuracy | AUC, 63 pairs of the same size | AUC, 32 pairs of the same speed |
|---|---:|---:|---:|---:|
| Speed-free | 0.956 (0.930 to 0.980) | 87.8% | 0.95 | 0.75 (0.65 to 0.85) |
| All three out | 0.958 (0.932 to 0.979) | 86.4% | 0.96 | 0.74 (0.62 to 0.83) |
| **Six equal votes** | **0.976 (0.961 to 0.993)** | **89.9%** | **0.98** | **0.86 (0.78 to 0.93)** |
| Six weighted votes | 0.977 (0.961 to 0.992) | 89.8% | 0.98 | 0.86 (0.78 to 0.93) |

The votes beat the speed-free model by 0.021 in AUC (95% interval 0.009 to 0.037).

**How much each kind counts** when the weights are learned: time 22%, size and shape 19%, pressure 17%, speed and smoothness 16%, pen lifts 14%, tremor 12%. No kind stands out, which is why equal votes do just as well.

**How far to trust this.** The changes are simulated. One column, the dispersion index, should also change with size, but the dataset does not say how, so it was left alone. And this is the best of several designs tried on the same people, so expect it to do a little worse on new ones. It has not been tested against Parkinson's patients, because the spiral recordings do not have the 25 tasks.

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
- **Wobble does not settle it either.** How far the line strays from a smooth spiral separates Parkinson's from healthy in both folders (AUC 0.81 and 0.92). I had hoped people with Alzheimer's would draw smooth circles. They do not (section 3).
- **The full model can do without pressure.** Taking all 50 pressure columns out of the 25-task speed-free model only moves its AUC from 0.96 to 0.95, and its accuracy from 88% to 86%. That removes the biggest known overlap at a small cost.

**How far to trust this.** It is a rough test. Only 15 healthy people drew spirals, so the ranges are wide: 76% (52% to 100%) in the first Parkinson's folder and 72% (36% to 94%) in the second. Tracing a spiral on a screen is not the same as tracing a circle on paper. The spiral data gives no ages, so age cannot be ruled out there. And this is the small tracing model, not the full 25-task one, which cannot be run on spirals.

**A trap in that dataset.** In its main folder, all 25 patients were recorded at one sampling rate and 14 of the 15 healthy people at another. That setting alone sorts 39 of 40 people correctly without looking at the drawing. Any model trained on the raw files could score about 97% and have learned nothing about Parkinson's. Here everyone is converted to the same rate and page shape first.

## 3. Is it just age? And who wobbles?

Run it with `python src/same_age.py path/to/archive.zip`. It needs the team's own picture set, [DARWIN-I](data/DARWIN_I_SOURCE.md), which comes with everyone's age.

![The models at equal age, and wobble in both diseases](results/same_age.png)

**The two groups are not the same age.** The Alzheimer's group averages 71.7 years and the healthy group 63.8. Some papers that use DARWIN describe the groups as matched for age. The information sheet says otherwise, and so does [a thesis from the team](https://iris.unicas.it/retrieve/b697c663-3f2f-434c-9f81-07921a87f335/Tesi_dottorato_Unicas_36_DALESSANDRO_Tiziana.pdf). Age alone reaches an AUC of 0.70, and older healthy people do write more slowly (correlation 0.46). So any model trained on DARWIN could be reading age in part.

**Age does not explain the result.** I paired each patient with a healthy person within two years of the same age:

| Model | Everyone | 53 pairs of the same age | 31 pairs of the same age **and** speed |
|---|---:|---:|---:|
| Age alone | 0.70 | 0.50, a coin flip | 0.49 |
| Stopwatch | 0.91 | 0.88 (0.83 to 0.93) | 0.52 |
| All 450 measurements | 0.97 | 0.95 (0.91 to 0.98) | 0.80 (0.70 to 0.89) |
| **Speed-free** | **0.96** | **0.94 (0.89 to 0.97)** | 0.77 (0.67 to 0.86) |

Matching on years of school as well barely changes it (0.93). (This test used 5 repeats instead of 10, so the "everyone" column can differ from section 1 by 0.01.)

**But older healthy people pay for the mistakes.** Share of healthy people wrongly flagged:

| Age | People | Stopwatch | All 450 | Speed-free |
|---|---:|---:|---:|---:|
| Under 60 | 34 | 6% | 4% | 1% |
| 60 to 69 | 22 | 14% | 6% | 12% |
| 70 and over | 29 | 29% | 28% | **19%** |

An overall false alarm rate of about 10% hides this. The people most likely to take such a test are the ones it gets wrong most often.

**People with Alzheimer's wobble too.** I measured the circles in the pictures in two ways: how far the line strays from a true circle, and how much a single stroke shakes over a short stretch. Both are higher in Alzheimer's (AUC 0.78 and 0.79 on the large circle, 0.73 and 0.70 on the small one). Among people of the same age they still are (0.75 and 0.76). Parkinson's patients stray as well, so **a wobbly line alone cannot tell the two diseases apart**.

One hint is left. Parkinson's patients did not clearly shake more than healthy people over short stretches (0.63 and 0.52, with wide ranges). That could be a real difference, or it could be the 15 healthy spiral drawers and the different tablet.

**How far to trust this.** The UCI table lists the healthy people in a different order from the information sheet, so I had to work out who is who from pressure and speed. The match is strong (correlations of 0.80 to 0.93), but about eight people could be one row off. Leaving them out changes nothing (0.94). Strokes that cross cannot be measured for shake, which leaves out about 9% of the circles.

## 3b. A second group, in Milan

The Milan file has 210 healthy adults and 12 people with dementia ([source](data/MILAN_SOURCE.md)). The patients are 82 to 96 years old. The file does not say which kind of dementia they have.

**What I did.** The two studies share three tasks (signature, words, sentence) and two tablet measurements (time and average pressure). A model learned from DARWIN's 174 people only. The tablets use different units, so each study was measured against its own healthy people. For Milan those were the 50 healthy people aged 55 to 74, and they were not scored.

| Group in Milan | Flagged |
|---|---:|
| People with dementia, 82 to 96 | 12 of 12 |
| Healthy, 80 and over | 13 of 21 |
| Healthy, 75 to 79 | 6 of 9 |
| Healthy, 40 to 54 | 4 of 45 |
| Healthy, under 40 | 7 of 85 |

**The order is right.** Against healthy people of 80 and over the AUC is 0.97 (95% interval 0.91 to 1.00). Time alone gives 0.95 and pressure alone 0.94. Among people with eight or fewer years of school it is 0.95, and among people of 85 and over it is also 0.95, with only 8 healthy people and 7 patients.

**The cut-off is wrong for this age.** A tool that alarms on 13 of the 21 healthy people over 80 is no use. It would need its own cut-off for that age, set on far more people than this.

**What to keep in mind.**

- Twelve patients is very few.
- They are still about four years older than the healthy group they are compared with (89 against 84), and had less schooling.
- I had already seen how each measurement differed between the groups before I built this model, so it was not a blind test. I chose time and pressure because both studies have them, before seeing any score.
- It tests a small model, not the 25-task one.

## 4. Shapes, pressure and everything beyond time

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

## 5. Has this been done before?

Parts of it have. I did not find another study that rescales DARWIN to each person's own tempo, but I may have missed one.

| Question | What was found | Source |
|---|---|---|
| Alzheimer's or Lewy body disease, from drawing | AUC 0.77 (47 and 27 patients). Alzheimer's against healthy was 0.80 | [Yamada 2022](https://doi.org/10.3233/JAD-220546) |
| Alzheimer's or Parkinson's, from handwriting | up to 91% on the best single task, but only about 21 patients (Alzheimer's or early memory loss) and 35 with Parkinson's, and the best of many tries | [Thebaud 2025](https://doi.org/10.1109/jbhi.2025.3625816) |
| Parkinson's or other tremors | 82% for essential tremor, 70% for functional tremor | [Tolonen 2015](https://doi.org/10.1109/bibe.2015.7367690) (abstract only) |
| Which tasks show memory problems in older adults | dictation did, simple dots and lines did not | [Galrinho 2026](https://doi.org/10.3389/fnhum.2026.1820193) (abstract only) |
| DARWIN, tested strictly | AUC 0.94 to 0.96 | [Fatima 2026](https://doi.org/10.1371/journal.pone.0361117) (abstract only) |
| DARWIN from raw pen data, 48 measurements per task | best of many set-ups 94.2%, the average of their strongest method 87.1% | [Akyürek Anacur 2026](https://doi.org/10.3390/diagnostics16050697) |

## 6. The 95% goal

**This project does not reach 95% on everyone. It gets 90%.** Two results are worth having instead.

**It reaches about 95% when it is allowed to say "not sure".** The model sets its own confidence cut-off inside the training data. With the six votes it answers for 85% of people and is right **95.8%** of the time (95% interval 93% to 98%). The other 15% would go to a doctor. (The older speed-free model managed 94.7% on 76% of people.) For a screening tool that is a sensible design, and it is the closest I can honestly get to the target today.

**Nobody can prove 95% with 174 people.** To be confident the true figure is above 95%, a model would need 171 of 174 right. With 1,000 people it would need 964.

There are three reasons to doubt any 95% claim here, including mine if I ever make one.

1. **The labels are not 95% right.** Checked against autopsies, doctors' diagnoses of Alzheimer's caught [71% to 87% of true cases and correctly ruled out 44% to 71% of the others](https://doi.org/10.1097/NEN.0b013e31824b211b) (abstract only). A model trained on doctors' labels inherits their mistakes.
2. **Bigger studies score lower, not higher.** Two teams used tens of thousands of real clock drawings from a US national survey. They reached [77%](https://doi.org/10.3389/fneur.2022.896403) and [76.5%](https://doi.org/10.1002/alz70858_097670) balanced accuracy (both abstract only). The second one was tested at a different clinic.
3. **95% sounds better than it is.** If 1 person in 50 has the disease, a test that is right 95% of the time for both groups would still be wrong in 72% of its alarms.

## 7. The data that would settle it

| Dataset | Who | Why it matters | Access |
|---|---|---|---|
| DARWIN raw pen paths | the same 174 people | true speed and shake along every stroke. Papers use them, but I found no public download | ask the DARWIN team |
| [Johns Hopkins](https://arxiv.org/abs/2409.08303) | 21 Alzheimer's, 35 Parkinson's, 15 people with diseases that mimic Parkinson's, 42 healthy | **several diseases on the same tablet**, which is what this project needs most | not public yet |
| PaHaW | 37 Parkinson's, 38 healthy | words and sentences on a tablet | on request |
| NHATS clock drawings | tens of thousands of drawings from older Americans | the only realistic route to more than 1,000 people | free after registering |

None of these has been used here yet. The Milan data, which used to be on this list, is now in section 3b. What would settle Alzheimer's against Parkinson's is **one study that recorded both diseases on the same tablet, with ages**.

**Corrections.** An earlier version of this page called wobble the best lead for telling the two diseases apart. Section 3 shows it is not. An earlier version also listed [Smits 2014](https://doi.org/10.1371/journal.pone.0097614) as a free download of raw pen paths. It is not. The [public file](https://plos.figshare.com/articles/dataset/_Standardized_Handwriting_to_Assess_Bradykinesia_Micrographia_and_Tremor_in_Parkinson_s_Disease_/1034789) holds three supplementary figures and a methods document, with no recordings. The [18-measurement files on Zenodo](https://zenodo.org/records/18413419) looked like they might hold pen paths, but the folders are named as datasets and model results.
