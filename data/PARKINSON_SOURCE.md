# Parkinson's spiral drawings

- **What it is:** pen recordings (position, pressure, grip angle, time) of people tracing a spiral on a Wacom Cintiq 12WX tablet. 62 people with Parkinson's disease and 15 healthy people, recorded at the Cerrahpaşa Faculty of Medicine, Istanbul University.
- **Source:** [UCI Machine Learning Repository, dataset 395](https://archive.ics.uci.edu/dataset/395/parkinson+disease+spiral+drawings+using+digitized+graphics+tablet)
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `uci_parkinson_spirals.zip` is the original download, renamed and otherwise unchanged.
- **Credit the data:** M. Isenkul, B. Sakar and colleagues (2013). *Parkinson Disease Spiral Drawings Using Digitized Graphics Tablet* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5Q01S
- **Papers its authors ask people to cite:**
  - M. E. Isenkul, B. E. Sakar, O. Kursun. Improved spiral test using digitized graphics tablet for monitoring Parkinson's disease. *ICEHTM 2014*, pp. 171–175.
  - B. Erdogdu Sakar, M. E. Isenkul, C. O. Sakar, and others. Collection and analysis of a Parkinson speech dataset with multiple types of sound recordings. *IEEE Journal of Biomedical and Health Informatics* 17(4), 828–834 (2013). https://doi.org/10.1109/JBHI.2013.2245674
- **SHA-256:** `4181243d64c29382a0035a9bca3ebcf446079b65c70a0b343fe7975372dc92e6`

## Things to know before using it

- **The recording settings nearly give away the answer.** In `hw_dataset`, all 25 patients were sampled every 9 ms and 14 of the 15 healthy people every 7 ms. That one number sorts 39 of 40 people correctly without looking at a single drawing.
- The other 37 patients are in `new_dataset`, where no healthy people were recorded alongside them. One of them (`H_p000-0017`) has no static spiral, so 36 are used here.
- In 14 patients and no healthy people, the screen stretched the spiral sideways.
- Ages are not given, so the healthy group may be younger.
