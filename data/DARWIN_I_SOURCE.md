# DARWIN-I: pictures of the drawings, with ages

- **What it is:** pictures of what the DARWIN participants drew and wrote, plus an information sheet with each person's age, sex, years of school and type of job. Some pictures are scans of the paper. Others were redrawn from the pen recording, with pressure, speed and jerk stored as red, green and blue.
- **Source:** [DARWIN-I on Kaggle](https://www.kaggle.com/datasets/tizianadalessandro/darwin-i), by Tiziana D'Alessandro of the DARWIN team
- **Not included here.** I could not confirm the license, so neither the pictures nor anyone's age is copied into this repository. Only group results are in `results/same_age.json`. Download `archive.zip` from Kaggle to run `src/same_age.py`.
- **Cite:** N. D. Cilia, T. D'Alessandro, C. De Stefano, F. Fontanella, M. Molinara. From Online Handwriting to Synthetic Images for Alzheimer's Disease Detection Using a Deep Transfer Learning Approach. *IEEE Journal of Biomedical and Health Informatics* 25(12), 4243-4254 (2021). https://doi.org/10.1109/JBHI.2021.3101982
- **How the colors were made:** T. D'Alessandro, [PhD thesis, University of Cassino](https://iris.unicas.it/retrieve/b697c663-3f2f-434c-9f81-07921a87f335/Tesi_dottorato_Unicas_36_DALESSANDRO_Tiziana.pdf), section 3.2.2

## Traps

1. **The healthy people are in a different order** from the DARWIN table on UCI. Two people are listed last there. Joining the files row by row gives most healthy people someone else's age. `check_order` in `src/same_age.py` shows how the order was recovered.
2. **Picture numbers drift.** In some tasks a missing recording was skipped, so the same number means different people in different tasks. Tasks 4 and 24 fit the recovered order best.
