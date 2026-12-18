# Parkinson's Disease Detection from Typing Dynamics: Independent Study

This notebook compares three machine-learning techniques for detecting Parkinson's disease (PD) from keystroke timing, on two datasets.

| | **SVR ensemble** (7 nQi features) | **Random forest** | **2D CNN** (GEN-ASYM-NET) | **Dataset** |
|---|---|---|---|---|
| **MIT in-clinic dataset** (CS1PD + CS2PD, 85 subjects) | 3.1 | 4.1, 4.2 | 5.1 | [Download MIT dataset](https://physionet.org/content/nqmitcsxpd/1.0.0/) |
| **Tappy longitudinal dataset** | 3.2 | 4.3, 4.4 | 5.2 | [Download Tappy dataset](https://physionet.org/content/tappy/1.0.0/) |

**References followed:** Giancardo et al., *Sci Rep* 2016 (nQi score and the MIT data), Adams et al. (27 hold/latency features), Tripathi et al., *IEEE TBME* 2023 (CNN, cleaning bounds).

## How to run

1. Put the data in your Google Drive "My Drive" (or set `LOCAL_DATA_DIR` in 0.1 to run elsewhere). The expected folder layout is listed in cell 0.1.
2. Run **0.1** and **0.2** once per session.
3. Run the data section for the dataset you want (**Part 1** for MIT, **Part 2** for Tappy).
4. Run any technique cell in **Parts 3-5** on its own, in any order. Each one lists what it needs in its first comment line.

| Section | What it does | Run these first |
|---|---|---|
| 0.1, 0.2 | Setup and shared helpers | none |
| 1.1 - 1.3 | MIT: loader, file check, cleaning, 90 s windows, 7 features | 0.1, 0.2 |
| 2.1 - 2.2 | Tappy: metadata, raw-log loading and cleaning | 0.1, 0.2 |
| 2.3 | Tappy: 90 s windows + 7 features | 0.1, 0.2 |
| 3.1 | SVR on MIT | 1.1 - 1.3 |
| 3.2 | SVR on Tappy | 2.3 |
| 4.0 | Adams feature extractor (definitions only) | 0.1, 0.2 |
| 4.1 | RF on MIT, 7 nQi features | 1.1 - 1.3 |
| 4.2 | RF on MIT, 27 Adams features | 1.1 - 1.3, 4.0 |
| 4.3 | RF on Tappy, 27 summary features (+ example tree) | 2.1 - 2.2 |
| 4.4 | RF on Tappy, Adams cohort filters + model comparison | 2.1 - 2.2, 4.0 |
| 5.1a, 5.1b | CNN on MIT | 1.1 - 1.3 |
| 5.2 | CNN on Tappy (self-contained) | 0.1, 0.2 |

**Requirements:** Python 3, numpy, pandas, scipy, scikit-learn, matplotlib, tqdm, joblib. PyTorch is needed only for the CNN sections (5.x). CNN cells run much faster on a GPU (Colab: Runtime > Change runtime type).
