# Next steps

## Done

- Moved from a synthetic Kaggle file to real patients (DARWIN)
- One-number stopwatch baseline that any model has to beat
- Speed-free model, tested on slow writers and on same-speed pairs
- Rough comparison with 61 real Parkinson's patients
- Same-age test: the model holds up, but flags healthy people over 70 more often
- Wobble test: people with Alzheimer's wobble too, so wobble alone does not separate the diseases

## Next, in order

1. **Find one study that recorded both diseases on the same tablet, with ages.** Joining two studies, as this project does now, can only give a rough answer.
2. **Make fewer mistakes on healthy people over 70.** They are wrongly flagged 19% of the time.
3. **Test on a second group of Alzheimer's patients.** Every main result here comes from one study of 174 people.
4. **Ask the DARWIN team for the raw pen paths.** They would show whether the *kind* of shake differs between the two diseases.

## What would count as success

A model that tells Alzheimer's from Parkinson's, on people from a study it has never seen, with the uncertainty shown beside the number. [LOOKALIKES.md](LOOKALIKES.md) explains why 95% on 1,000 people is not something this data can show.
