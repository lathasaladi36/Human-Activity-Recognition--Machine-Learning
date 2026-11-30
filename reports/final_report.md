# Human Activity Recognition: Comparative Study and PCA-Based Experiment

Group 8 · CSCE 4205 / CSCE 5215 · Fall 2026

Madhavi Latha Saladi · Sahila Sariyeva · Serene Plummer · Shreya Shah

## 1. Introduction

We classify six everyday activities (walking, walking upstairs, walking downstairs, sitting, standing, laying) from smartphone accelerometer and gyroscope signals, using the UCI Human Activity Recognition (HAR) dataset. The practical goal is to recognize the activities of **participants the model has never seen**, so every design decision in this study is made with participants, not individual windows, as the unit of separation.

We compare three methods that make very different assumptions about the data: K-nearest neighbors (KNN), a random forest, and an RBF-kernel support vector machine preceded by PCA (PCA + SVM). We then use the PCA + SVM for a focused experiment: how does the number of PCA components affect macro-F1 and prediction time?

## 2. Data and protocol

**Dataset.** The UCI HAR dataset [1, 2] (Reyes-Ortiz, Anguita, Ghio, Oneto and Parra) comes from 30 volunteers aged 19–48, each performing the six activities while wearing a smartphone (Samsung Galaxy S II) on the waist. Its accelerometer and gyroscope recorded 3-axial linear acceleration and angular velocity at 50 Hz, and the activities were labelled from video. The signals were filtered and cut into fixed-width sliding windows of 2.56 s (128 readings) with 50% overlap. Each example is one window, summarized as 561 engineered time- and frequency-domain features. The 50% overlap means neighbouring windows of the same person share half their readings, which is why we group all splits and cross-validation folds by participant.

**Split.** We use the official participant split: 21 training participants (7,352 windows) and 9 test participants (2,947 windows), with no participant in both. The test set is used **once**, after every design choice is fixed.

**Tuning.** Hyperparameters are chosen with grouped 7-fold cross-validation (CV) over the training participants, so each fold holds out 3 whole participants (21 / 7 = 3). Grouping by participant prevents leakage from the overlapping windows of one person appearing on both sides of a split. Scaling and PCA are steps inside each pipeline, so in every fold they are fit on that fold's training participants only.

**Metric.** The primary metric is **macro-F1**, which averages the F1 score of the six classes equally, so no activity can hide behind the others. We also report accuracy. Uncertainty on the test score is a 95% bootstrap confidence interval (CI) that resamples the 9 test participants with replacement (1,000 resamples).

**Reproducibility.** Seed 42 everywhere, shared loading and splitting code in `src/data.py`, shared evaluation code in `src/evaluate.py`, and a dataset setup script (`scripts/setup_data.py`).

## 3. Methods

The KNN, random forest and SVM models come from scikit-learn [3]; the PCA step in the SVM pipeline is our own NumPy implementation.

### 3.1 K-nearest neighbors

A `StandardScaler` followed by `KNeighborsClassifier` in one pipeline. KNN classifies a window by voting among its k most similar training windows. We searched 36 settings: k ∈ {1, 3, 5, 7, 9, 11, 15, 21, 31}, uniform or distance-weighted votes, and Euclidean or Manhattan distance, each scored by grouped 7-fold CV. The best setting was **k = 21, distance weighting, Manhattan distance** (CV macro-F1 0.899 ± 0.031). Manhattan distance beat Euclidean at every k we checked (Figure 1).

### 3.2 Random forest

A `RandomForestClassifier` selected by grouped 7-fold CV over four configurations: 50 or 100 trees, with maximum depth unlimited or 20. The best was **100 trees, maximum depth 20, minimum leaf size 1** (CV macro-F1 0.905 ± 0.039). The four configurations scored within about 0.002 of each other, so the forest is not sensitive to these choices.

### 3.3 PCA + RBF-SVM

`StandardScaler` → PCA (our own NumPy implementation, checked against scikit-learn's PCA in the unit tests) → `SVC(kernel="rbf", gamma="scale")`. Following the protocol, C was first chosen by grouped CV on the full 561-feature SVM (best **C = 10**, CV 0.933) and then frozen. With C frozen, the number of PCA components was chosen by the same grouped CV from {20, 50, 100, 200}, and **200 components** won (CV macro-F1 0.9315 ± 0.023; 99.4% of the variance retained).

![KNN CV curve](../results/knn_cv_curve.png)
*Figure 1. KNN grouped-CV macro-F1 (mean ± std over 7 folds) against k, for each weighting and distance metric.*

## 4. Three-method comparison

All three methods were evaluated on the same 9 held-out participants, using the same protocol.

| Method | CV macro-F1 | Test macro-F1 (95% CI) | Test accuracy | Predict time |
|---|---|---|---|---|
| KNN (k=21, distance, Manhattan) | 0.899 ± 0.031 | 0.902 (0.869–0.928) | 0.906 | 0.89–1.46 s* |
| Random forest (100 trees, depth 20) | 0.905 ± 0.039 | 0.926 (0.888–0.958) | 0.928 | 0.067 s† |
| PCA + SVM (200 components, C=10) | 0.932 ± 0.023 | **0.951 (0.927–0.972)** | **0.952** | 0.43 s |

\* The same pipeline gave 0.89 s on one machine and 1.46 s on another, so timings are only indicative.
† Measured on a different machine (a Linux CPU runtime) from the KNN and SVM runs (Apple arm64), so cross-method timing comparisons are rough. Training times: KNN 0.012 s, SVM 0.53 s, random forest 18.0 s.

**What the numbers say.**
- The ranking by test macro-F1 is SVM (0.951) > random forest (0.926) > KNN (0.902), and the CV ranking is the same. The test scores are slightly higher than the CV scores for the forest and the SVM, which is consistent with the 9 test participants being somewhat easier than the average training fold; the CV standard deviations (0.02–0.04) show how much a handful of participants can move a score.
- With only 9 test participants, the confidence intervals are wide and overlap. The SVM's interval (0.927–0.972) and KNN's (0.869–0.928) just touch at the edge, so the SVM's advantage over KNN is suggestive but not conclusive. The forest cannot be separated from either neighbor.
- The methods trade accuracy against cost differently. KNN trains almost instantly but must compare every new window with all 7,352 training windows. The forest is the slowest to train (18 s) but predicts very quickly. The SVM sits between them.

**Error patterns.** All three models separate the static postures from the moving activities easily: laying is almost perfect (the forest and the SVM get all 537 laying windows right). The errors concentrate in two groups of similar activities:

| | Total errors | Sitting ↔ standing | Among the 3 walking classes |
|---|---|---|---|
| KNN | 277 | 114 | 153 |
| Random forest | 213 | 95 | 118 |
| PCA + SVM | 141 | 74 | 64 |

The SVM's advantage comes mostly from the walking classes (64 errors against 153 for KNN). Sitting versus standing is hard for every method, and it makes up more than half of the SVM's remaining errors. These two postures differ in subtle orientation of the phone, with almost no motion to tell them apart.

![KNN confusion matrix](../results/knn_confusion_matrix.png)![Random forest confusion matrix](../results/rf_confusion_matrix.png)![SVM confusion matrix](../results/svm_confusion_matrix.png)
*Figure 2. Test-set confusion matrices for KNN (left), random forest (middle) and PCA + SVM (right). Rows are true activities and columns are predictions.*

**Per-participant variation.** Scores vary across people. KNN's weakest participant (18) scores macro-F1 0.78, whereas the SVM's weakest (participant 9) scores 0.89, and its best (participant 24) scores 0.995. A single participant can therefore change an aggregate score noticeably.

**Choice for the focused study.** We chose the **PCA + SVM**. It had the best accuracy, and it offers a natural experimental knob: the number of retained PCA components directly controls the input dimension and so should trade accuracy against prediction cost.

## 5. Focused experiment: how many PCA components?

**Research question.** How does the number of PCA components affect macro-F1 and prediction time for an RBF-SVM classifying unseen participants?

**Expectation.** We expected moderate compression to keep most of the macro-F1 while possibly reducing prediction time, and aggressive compression (20 components) to cause a larger drop in macro-F1, because fewer features of the signal are retained.

**What we changed, held fixed, and measured.**
- *Changed:* the number of PCA components k ∈ {20, 50, 100, 200}, plus the 561-feature SVM with no PCA as the baseline. These values were fixed in the proposal before any test result was seen, so reporting a test score for every k is the experiment itself, not model selection.
- *Held fixed:* the participant split, the seed, the scaler, C = 10 (from the full-feature CV), `gamma="scale"`, the metric, and the timing method (scaling + PCA transform + SVM prediction over the full test set).
- *Measured:* test macro-F1 with a participant-bootstrap 95% CI, per-class F1, and median prediction time.

**Main result.**

| Components | Variance kept | Test macro-F1 (95% CI) | Predict time | Speed-up vs. 561 |
|---|---|---|---|---|
| 20 | 77.4% | 0.877 (0.844–0.906) | 0.17 s | 6.2× |
| 50 | 87.5% | 0.915 (0.877–0.947) | 0.21 s | 4.8× |
| 100 | 94.9% | 0.939 (0.911–0.963) | 0.32 s | 3.2× |
| 200 | 99.4% | 0.951 (0.927–0.971) | 0.43 s | 2.4× |
| 561 (no PCA) | 100% | 0.954 (0.929–0.975) | 1.03 s | 1.0× |

![Macro-F1 against number of PCA components](../results/focused_study_f1_vs_k.png)![Prediction time against number of PCA components](../results/focused_study_time_vs_k.png)
*Figure 3. Focused study. Left: test macro-F1 with 95% CI against the number of PCA components, with the 561-feature SVM as the dashed baseline. Right: median prediction time (blue, left axis) and number of support vectors (orange, right axis) against the input dimension.*

**What it shows.**
- Macro-F1 rises steeply up to about 100 components and then flattens: 20 → 50 gains 0.038, 100 → 200 gains only 0.013, and 200 → 561 gains 0.003.
- At **200 components the SVM scores 0.951 against 0.954 for the full 561 features**, a difference far smaller than the width of either confidence interval, while predicting **2.4× faster** (0.43 s against 1.03 s). Keeping about 200 components loses essentially nothing for this task.
- Prediction time grows with the dimension, as expected, but it does not shrink in proportion. At 20 components it is still 0.17 s. The time we measured includes the scaling and PCA projection steps, not only the SVM itself, so there is a floor.
- **Which classes pay for compression:** per-class F1 shows the cost lands on the hard classes. From 561 features to 20 components, sitting drops from 0.928 to 0.784 and standing from 0.941 to 0.841, while laying barely moves (0.998 to 0.978). Compression discards the subtle signal that separates similar postures first.

**Sensitivity check.** C was frozen from the full-feature model, so we re-tuned C and gamma by grouped CV at k = 20 and k = 200. Test macro-F1 changed by only +0.007 at k = 20 and +0.001 at k = 200, so the conclusion does not depend on the frozen value of C.

## 6. Interpretation and limitations

**Main takeaway.** For this dataset, the PCA + SVM is the most accurate of the three methods, and about 200 PCA components preserve almost all of its accuracy (0.951 against 0.954) with 2.4× faster prediction. If prediction speed matters more than the last bit of accuracy, 100 components (0.939, 3.2× faster) is a reasonable compromise; going below that mostly costs the sitting and standing classes.

**Limitations that affect what we can conclude.**
- *Small test set.* Only 9 test participants, so the intervals are wide. Differences between methods smaller than about 0.03 macro-F1 should not be treated as real, and the ranking of the three methods is suggestive, not conclusive.
- *Timing is machine-dependent.* Runs came from different machines (KNN's prediction time was 0.89 s in one run and 1.46 s in another; the random forest was timed on a Linux CPU runtime). Timing comparisons are useful as orders of magnitude, not exact values.
- *The remaining errors are structural.* Sitting and standing are confused by every method, and PCA makes this slightly worse at low k. Better features or a model that uses the signal over time, rather than summary features, would be needed to separate them.
- *One dataset, one split.* All results use the official split of a single dataset, with participants who wore the phone at the waist. We cannot say how the conclusions would hold for a different placement or population.
- *Tuning-grid size.* The random forest grid was small (four configurations) and the KNN grid stopped at k = 31. Larger searches might shift scores slightly. KNN's CV score had already started to fall at k = 31 (0.8987 at k = 21 against 0.8945 at k = 31), and the four forest configurations scored within 0.002 of each other, so we expect any gains to be small.

## 7. Reproducibility and instructions for the submitted code

**Environment.** Python 3.13 (our runs used 3.13 and 3.14). The pinned requirements are `numpy==2.4.6` and `scikit-learn==1.8.0`, plus `pandas` and `matplotlib`. All randomness uses seed 42 (`SEED` in `src/data.py`), and the splits are fixed in `src/data.py`.

**Setup.** From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_data.py          # download the UCI HAR dataset into data/
```

The setup script installs `data/UCI HAR Dataset/` and skips the download if the files are already present. The `data/` folder is gitignored, so each person downloads their own copy. If an empty placeholder file named `data` exists, the script removes it before creating the folder.

**Run order.** All commands run from the repository root:

```bash
python -m src.knn_pipeline            # KNN
python -m src.random_forest_pipeline  # random forest
python -m src.svm_pca_pipeline        # PCA + SVM
python -m src.focused_study           # run after the SVM pipeline (reads svm_metrics.json)
python -m unittest discover -s tests  # unit tests
```

| Script | Main outputs in `results/` |
|---|---|
| `src.knn_pipeline` | `knn_metrics.json`, `knn_cv_results.csv`, `knn_cv_curve.png`, `knn_confusion_matrix.png` |
| `src.random_forest_pipeline` | `rf_metrics.json`, `rf_cv_results.csv`, `rf_cv_curve.png`, `rf_confusion_matrix.png`, `rf_error_analysis.json`, per-participant tables and plots |
| `src.svm_pca_pipeline` | `svm_metrics.json`, `svm_cv_results.csv`, `svm_pca_cv_results.csv`, `svm_cv_curve.png`, `svm_confusion_matrix.png` |
| `src.focused_study` | `focused_study_results.csv`, `focused_study_per_class_f1.csv`, `focused_study_sensitivity.csv`, `focused_study.json`, and the three focused-study figures |

Each script uses the participant-grouped folds and the single test evaluation described in Section 2, and records the hardware and library versions in its metrics file. Re-running a script reproduces the scores exactly, because the seed is fixed. Only the timings change from run to run and from machine to machine.

**Code layout.** `src/data.py` (loading and grouped folds), `src/evaluate.py` (metrics, bootstrap CI, error analysis, timing), one pipeline file per method, `src/pca_numpy.py` (our NumPy PCA), and `tests/` (unit tests for the PCA, the KNN and SVM pipelines, the random forest pipeline and the data setup script).

## References

1. Anguita, D., Ghio, A., Oneto, L., Parra, X., and Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. *Proceedings of the 21st European Symposium on Artificial Neural Networks (ESANN)*.
2. Reyes-Ortiz, J. L., Anguita, D., Ghio, A., Oneto, L., and Parra, X. *Human Activity Recognition Using Smartphones* [dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
3. Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

## Appendix A. Contribution statements

- **Madhavi Latha Saladi:** KNN pipeline: scaler + KNN, 36-setting grouped-CV tuning, test evaluation with bootstrap CI and timing, and unit tests. Also compiled the results and authored the final report.
- **Sahila Sariyeva:** Random forest pipeline: grouped-CV tuning of tree count and depth, test evaluation with bootstrap CI and timing, error analysis, unit tests, and methodology documentation.
- **Serene Plummer:** PCA + RBF-SVM pipeline and focused study: grouped-CV selection of C and component count, PCA-component sweep with per-class F1 and prediction time, sensitivity re-tuning, and unit tests.
- **Shreya Shah:** Implemented PCA from scratch in NumPy (SVD-based, with input validation) and verified it against scikit-learn's PCA in unit tests. Added the shared reproducibility and error-analysis utilities and the dataset setup.
