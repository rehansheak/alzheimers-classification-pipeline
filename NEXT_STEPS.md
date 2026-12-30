# Next steps

## Done

- Moved from a synthetic Kaggle file to real patients (DARWIN)
- One-number stopwatch baseline that any model has to beat
- Speed-free model, tested on slow writers and on same-speed pairs
- Rough comparison with 61 real Parkinson's patients
- Same-age test: the model holds up, but flags healthy people over 70 more often
- Took out writing size and pressure habits, and let six small models vote. Large writing no longer fools it
- Second group: a small model taught on DARWIN puts 12 people with dementia in Milan above nearly every healthy person over 80, but it also flags most of those healthy people
- Wobble test: people with Alzheimer's wobble too, so wobble alone does not separate the diseases

## Next, in order

1. **Find one study that recorded several diseases on the same tablet, with ages.** Johns Hopkins has one that is not public yet. Joining two studies, as this project does now, can only give a rough answer.
2. **Make fewer mistakes on healthy older people.** In DARWIN's picture set 19% of those over 70 are wrongly flagged. In Milan it was 13 of 21 of those over 80. The fix is probably a cut-off that depends on age, and that needs more healthy people in their 80s.
3. **Ask the DARWIN team for the raw pen paths.** They would show whether the *kind* of shake differs between the two diseases.

## What would count as success

A model that tells Alzheimer's from Parkinson's, on people from a study it has never seen, with the uncertainty shown beside the number. [LOOKALIKES.md](LOOKALIKES.md) explains why 95% on 1,000 people is not something this data can show.
