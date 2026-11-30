# Human Activity Recognition: Comparative Study and PCA-Based Experiment

Group 8 · CSCE 4205 / CSCE 5215 · Fall 2026

Classify six daily activities (walking, walking upstairs, walking downstairs, sitting, standing, laying) from smartphone accelerometer and gyroscope data, using the UCI Human Activity Recognition dataset. The goal is to recognize activities of participants not seen during training.

See the proposal for the full protocol. In short:
- **Methods:** KNN, random forest, PCA + RBF-SVM
- **Focused question:** how the number of PCA components affects macro-F1 and prediction time for the SVM
- **Split:** official participant split (21 training participants, 9 test participants). Hyperparameters use grouped 7-fold CV over training participants. The test set is used once.
- **Primary metric:** macro-F1

## Setup

1. Download and extract the dataset from the official UCI archive:

```bash
python scripts/setup_data.py
```

The script installs `data/UCI HAR Dataset/` and skips the download if the
required dataset files are already present. The data directory is gitignored;
each person running the project downloads their own copy.

2. Create an environment and install the pinned versions:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

```
src/
  data.py                   shared loading and participant-grouped folds
  evaluate.py               shared metrics, per-participant scores, bootstrap CIs, timing
  knn_pipeline.py           KNN
  random_forest_pipeline.py random forest
  svm_pca_pipeline.py       PCA + RBF-SVM
  focused_study.py          PCA-components experiment
  pca_numpy.py              student-written PCA (NumPy)
tests/
  test_pca_numpy.py         PCA parity and validation tests
results/                    metrics and figures (generated)
reports/                    proposal and final report
```

Run scripts from the repo root, for example `python -m src.knn_pipeline`.
Run the focused PCA checks with `python -m unittest discover -s tests`.
The random forest and PCA-SVM pipelines can also be run with
`python -m src.random_forest_pipeline` and `python -m src.svm_pca_pipeline`.
Run `python -m src.focused_study` after the PCA-SVM pipeline.

## Reproducibility

- Random seed: `SEED = 42` in `src/data.py`
- Call `set_random_seed()` before NumPy/scikit-learn experiments.
- Splits are defined in `src/data.py`. Do not change them without team agreement.
- Preprocessing and PCA are fit inside each training fold only.
- Use `score_predictions()` and `analyze_errors()` in `src/evaluate.py` for metrics
  and reproducible confusion/error summaries.

## Team

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
