"""PCA + RBF-SVM pipeline (owner: Serene Plummer).

Method 3 of the three-method comparison.

    StandardScaler -> PCA (student-written NumPy PCA) -> SVC(kernel="rbf", gamma="scale")

Protocol (from the proposal):
  1. C is chosen by grouped 7-fold CV (by participant) on the full-feature SVM
     (StandardScaler -> SVC, no PCA). That C is then frozen.
  2. With C frozen, the number of PCA components used for the three-method
     comparison is chosen by the same grouped CV from N_COMPONENTS_GRID.
  3. The chosen PCA + SVM pipeline is refit on all training participants and the
     test set is used once.

Scaling and PCA are steps inside the Pipeline, so in every CV fold they are fit
on that fold's training participants only.

Run from the repo root: python -m src.svm_pca_pipeline
Outputs (results/): svm_cv_results.csv, svm_cv_curve.png, svm_pca_cv_results.csv,
svm_confusion_matrix.png, svm_metrics.json
"""

import json
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import (
    ACTIVITY_NAMES,
    REPO_ROOT,
    SEED,
    load_train_test,
    participant_folds,
    set_random_seed,
)
from src.evaluate import LABELS, bootstrap_ci, median_time, score_predictions
from src.pca_numpy import NumpyPCA

RESULTS_DIR = REPO_ROOT / "results"

C_GRID = [0.1, 1, 10, 100, 1000]
N_COMPONENTS_GRID = [20, 50, 100, 200]


class PCATransformer(BaseEstimator, TransformerMixin):
    """scikit-learn adapter around the student-written NumpyPCA.

    NumpyPCA.fit takes only X and has no get_params, so it cannot go into a
    Pipeline or be clone()d directly. This adapter accepts (X, y), ignores y,
    and exposes n_components as a parameter so clone() works in every CV fold.
    """

    def __init__(self, n_components=50):
        self.n_components = n_components

    def fit(self, X, y=None):
        self.pca_ = NumpyPCA(self.n_components).fit(X)
        self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_
        self.n_features_in_ = self.pca_.n_features_in_
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def make_pipeline(C=1.0, gamma="scale", n_components=None):
    """Scaler (+ PCA if n_components is set) + RBF-SVM in one Pipeline.

    n_components=None gives the 561-feature baseline with no PCA step.
    """
    steps = [("scaler", StandardScaler())]
    if n_components is not None:
        steps.append(("pca", PCATransformer(n_components=n_components)))
    steps.append(("svm", SVC(kernel="rbf", C=C, gamma=gamma)))
    return Pipeline(steps)


def grouped_cv_score(template, X, y, folds):
    """Mean and std macro-F1 of a pipeline over participant-grouped folds."""
    scores = []
    for train_idx, val_idx in folds:
        model = clone(template).fit(X[train_idx], y[train_idx])
        pred = model.predict(X[val_idx])
        scores.append(f1_score(y[val_idx], pred, labels=LABELS, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def choose_C(X, y, folds):
    """Grouped CV over C for the full-feature SVM (no PCA), gamma='scale'."""
    rows = []
    for C in C_GRID:
        mean, std = grouped_cv_score(make_pipeline(C=C), X, y, folds)
        rows.append({"C": C, "cv_macro_f1_mean": mean, "cv_macro_f1_std": std})
        print(f"  full-feature SVM  C={C:<7} macro-F1={mean:.4f} +/- {std:.4f}")
    df = pd.DataFrame(rows)
    # Ties go to the smaller C (simpler model).
    best = df.sort_values(["cv_macro_f1_mean", "C"], ascending=[False, True]).iloc[0]
    return float(best["C"]), df


def choose_n_components(X, y, folds, C):
    """Grouped CV over PCA dimension with C frozen."""
    rows = []
    for k in N_COMPONENTS_GRID:
        mean, std = grouped_cv_score(make_pipeline(C=C, n_components=k), X, y, folds)
        rows.append({"n_components": k, "cv_macro_f1_mean": mean, "cv_macro_f1_std": std})
        print(f"  PCA+SVM  k={k:<4} C={C:<7} macro-F1={mean:.4f} +/- {std:.4f}")
    df = pd.DataFrame(rows)
    # Ties go to fewer components (cheaper model).
    best = df.sort_values(["cv_macro_f1_mean", "n_components"], ascending=[False, True]).iloc[0]
    return int(best["n_components"]), df


def plot_cv_curves(c_df, k_df, C, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.errorbar(c_df["C"], c_df["cv_macro_f1_mean"], yerr=c_df["cv_macro_f1_std"],
                marker="o", capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("C (log scale)")
    ax.set_ylabel("CV macro-F1 (mean +/- std over 7 folds)")
    ax.set_title("Full-feature RBF-SVM: choosing C")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.errorbar(k_df["n_components"], k_df["cv_macro_f1_mean"], yerr=k_df["cv_macro_f1_std"],
                marker="o", capsize=3)
    ax.set_xlabel("PCA components")
    ax.set_ylabel("CV macro-F1")
    ax.set_title(f"PCA + SVM (C={C:g}): choosing k")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, path, title):
    names = [ACTIVITY_NAMES[label] for label in LABELS]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def hardware_info():
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
    }


def main():
    set_random_seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    X_train, y_train, subj_train, X_test, y_test, subj_test = load_train_test()
    print(f"Train: {X_train.shape}, test: {X_test.shape}, seed={SEED}")

    folds = list(participant_folds(X_train, y_train, subj_train))
    fold_participants = [sorted(int(s) for s in np.unique(subj_train[val])) for _, val in folds]

    print("Step 1: choose C on the full-feature SVM (grouped 7-fold CV):")
    C, c_df = choose_C(X_train, y_train, folds)
    c_df.to_csv(RESULTS_DIR / "svm_cv_results.csv", index=False)
    print(f"  -> C = {C:g}")

    print("Step 2: choose PCA components with C frozen (grouped 7-fold CV):")
    k, k_df = choose_n_components(X_train, y_train, folds, C)
    k_df.to_csv(RESULTS_DIR / "svm_pca_cv_results.csv", index=False)
    print(f"  -> n_components = {k}")
    plot_cv_curves(c_df, k_df, C, RESULTS_DIR / "svm_cv_curve.png")

    # Final evaluation: refit on all training participants, use the test set once.
    final = make_pipeline(C=C, n_components=k)
    final.fit(X_train, y_train)
    y_pred = final.predict(X_test)
    scores = score_predictions(y_test, y_pred, subj_test)
    ci_low, ci_high = bootstrap_ci(y_test, y_pred, subj_test, n_boot=1000, seed=SEED)

    train_time = median_time(lambda: clone(final).fit(X_train, y_train), repeats=5)
    predict_time = median_time(lambda: final.predict(X_test), repeats=5)

    plot_confusion_matrix(scores["confusion_matrix"], RESULTS_DIR / "svm_confusion_matrix.png",
                          f"PCA ({k}) + RBF-SVM confusion matrix (test set)")

    metrics = {
        "model": "PCA + RBF-SVM",
        "seed": SEED,
        "best_params": {"C": C, "gamma": "scale", "n_components": k},
        "C_selected_on": "full-feature SVM (no PCA), grouped 7-fold CV",
        "cv_macro_f1_mean": float(k_df.loc[k_df["n_components"] == k, "cv_macro_f1_mean"].iloc[0]),
        "cv_macro_f1_std": float(k_df.loc[k_df["n_components"] == k, "cv_macro_f1_std"].iloc[0]),
        "cv_fold_validation_participants": fold_participants,
        "test_macro_f1": float(scores["macro_f1"]),
        "test_macro_f1_ci95": [ci_low, ci_high],
        "test_accuracy": float(scores["accuracy"]),
        "confusion_matrix": scores["confusion_matrix"].tolist(),
        "per_participant": {str(p): v for p, v in scores["per_participant"].items()},
        "cumulative_explained_variance": float(
            np.sum(final.named_steps["pca"].explained_variance_ratio_)
        ),
        "n_support_vectors": int(final.named_steps["svm"].n_support_.sum()),
        "train_time_median_s": train_time,
        "predict_time_median_s": predict_time,
        "predict_time_includes": "scaling + PCA transform + SVM predict on the full test set",
        "hardware": hardware_info(),
    }
    with open(RESULTS_DIR / "svm_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Test macro-F1 {scores['macro_f1']:.4f} (95% CI {ci_low:.4f}-{ci_high:.4f}), "
          f"accuracy {scores['accuracy']:.4f}")
    print(f"Median train time {train_time:.3f}s, predict time {predict_time:.3f}s")
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()