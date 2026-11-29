"""Random Forest pipeline and evaluation (owner: Sahila Sariyeva).

Run from repository root: python -m src.random_forest_pipeline
UCI HAR official participant-separated test split is held out until final evaluation.
Hyperparameters are selected via grouped 7-fold CV on training participants only.
"""

import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.data import (
    ACTIVITY_NAMES,
    REPO_ROOT,
    SEED,
    load_train_test,
    participant_folds,
    set_random_seed,
)
from src.evaluate import (
    LABELS,
    analyze_errors,
    bootstrap_ci,
    median_time,
    score_predictions,
)

RESULTS_DIR = REPO_ROOT / "results"
PARAM_GRID = {
    "rf__n_estimators": [50, 100],
    "rf__max_depth": [None, 20],
    "rf__min_samples_leaf": [1],
}


def make_pipeline(n_estimators=50, max_depth=20, min_samples_leaf=1):
    """No feature scaling is necessary for Random Forest."""
    return Pipeline([
        ("rf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            criterion="gini",
            max_features="sqrt",
            bootstrap=True,
            random_state=SEED,
            n_jobs=1,
        ))
    ])


def cross_validate_grid(X, y, subjects, param_grid=None):
    """Group-safe grid search (4 candidates x 7 folds on the full training set)."""
    folds = list(participant_folds(X, y, subjects))
    fold_participants = [
        sorted(int(s) for s in np.unique(subjects[val_idx]))
        for _, val_idx in folds
    ]
    for train_idx, val_idx in folds:
        assert not set(subjects[train_idx]) & set(subjects[val_idx]), (
            "A participant appeared in both CV train and validation"
        )
    search = GridSearchCV(
        estimator=make_pipeline(),
        param_grid=PARAM_GRID if param_grid is None else param_grid,
        scoring="f1_macro",
        cv=folds,
        refit=True,
        n_jobs=1,
        return_train_score=False,
    )
    start = time.perf_counter()
    search.fit(X, y)  # CV folds already encode grouping; no test data involved.
    tuning_seconds = time.perf_counter() - start
    cv_results = pd.DataFrame(search.cv_results_)[
        ["param_rf__n_estimators", "param_rf__max_depth",
         "param_rf__min_samples_leaf", "mean_test_score", "std_test_score", "rank_test_score"]
    ].copy()
    cv_results.columns = ["n_estimators", "max_depth", "min_samples_leaf",
                          "cv_macro_f1_mean", "cv_macro_f1_std", "rank"]
    return search, cv_results, fold_participants, tuning_seconds


def plot_cv_results(cv_df, path):
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for depth, part in cv_df.groupby("max_depth", dropna=False):
        part = part.sort_values("n_estimators")
        name = "unlimited" if pd.isna(depth) else str(int(depth))
        ax.errorbar(part["n_estimators"].astype(int), part["cv_macro_f1_mean"],
                    yerr=part["cv_macro_f1_std"], marker="o", capsize=3,
                    label=f"max_depth={name}")
    ax.set(xlabel="Number of trees", ylabel="Grouped CV macro-F1",
           title="Random Forest: training-only participant CV")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion_matrix(cm, path):
    names = [ACTIVITY_NAMES[label] for label in LABELS]
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted activity", ylabel="True activity",
           title="Random Forest: held-out test confusion matrix")
    threshold = cm.max() / 2
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_participant(per_participant, path):
    ids = sorted(per_participant)
    scores = [per_participant[s]["macro_f1"] * 100 for s in ids]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar([str(s) for s in ids], scores)
    ax.set(xlabel="Held-out participant ID", ylabel="Macro-F1 (%)",
           title="Random Forest: unseen participant results", ylim=(0, 105))
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 1,
                f"{score:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def hardware_info():
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def main():
    set_random_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train, subj_train, X_test, y_test, subj_test = load_train_test()
    assert X_train.shape[1] == X_test.shape[1] == 561
    assert not set(np.unique(subj_train)) & set(np.unique(subj_test)), (
        "Official training and test participants overlap"
    )
    print(f"Training: {X_train.shape}; held-out test: {X_test.shape}")

    search, cv_df, fold_participants, tuning_time = cross_validate_grid(
        X_train, y_train, subj_train
    )
    cv_df.to_csv(RESULTS_DIR / "rf_cv_results.csv", index=False)
    plot_cv_results(cv_df, RESULTS_DIR / "rf_cv_curve.png")
    print(f"Best parameters: {search.best_params_}; CV macro-F1: {search.best_score_:.4f}")

    # One held-out evaluation only, after CV selection and refit on all training rows.
    final = search.best_estimator_
    y_pred = final.predict(X_test)
    scores = score_predictions(y_test, y_pred, subj_test)
    error_summary = analyze_errors(y_test, y_pred, subj_test)
    ci_low, ci_high = bootstrap_ci(y_test, y_pred, subj_test, n_boot=1000, seed=SEED)

    train_seconds = median_time(lambda: clone(final).fit(X_train, y_train), repeats=5)
    predict_seconds = median_time(lambda: final.predict(X_test), repeats=5)

    plot_confusion_matrix(scores["confusion_matrix"], RESULTS_DIR / "rf_confusion_matrix.png")
    plot_per_participant(scores["per_participant"], RESULTS_DIR / "rf_per_participant.png")
    pd.DataFrame([
        {"subject": subject, **values}
        for subject, values in scores["per_participant"].items()
    ]).sort_values("subject").to_csv(RESULTS_DIR / "rf_per_participant.csv", index=False)
    report = classification_report(
        y_test, y_pred, labels=LABELS,
        target_names=[ACTIVITY_NAMES[label] for label in LABELS],
        zero_division=0, output_dict=True,
    )
    pd.DataFrame(report).transpose().to_csv(RESULTS_DIR / "rf_classification_report.csv")

    # Keep the full error indices in a separate file, not in the concise summary.
    with open(RESULTS_DIR / "rf_error_indices.json", "w", encoding="utf-8") as file:
        json.dump(error_summary.pop("misclassified_indices"), file)
    error_summary["confusion_matrix"] = error_summary["confusion_matrix"].tolist()
    with open(RESULTS_DIR / "rf_error_analysis.json", "w", encoding="utf-8") as file:
        json.dump(error_summary, file, indent=2)

    params = {name.removeprefix("rf__"): value for name, value in search.best_params_.items()}
    metrics = {
        "model": "Random Forest", "seed": SEED,
        "best_params": params, "cv_macro_f1_mean": float(search.best_score_),
        "cv_fold_validation_participants": fold_participants,
        "cv_tuning_time_s": tuning_time,
        "test_macro_f1": float(scores["macro_f1"]),
        "test_accuracy": float(scores["accuracy"]),
        "test_macro_f1_ci95": [ci_low, ci_high],
        "confusion_matrix": scores["confusion_matrix"].tolist(),
        "per_participant": {str(k): v for k, v in scores["per_participant"].items()},
        "train_time_median_s": train_seconds,
        "predict_time_median_s": predict_seconds,
        "hardware": hardware_info(),
    }
    with open(RESULTS_DIR / "rf_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    joblib.dump(final, RESULTS_DIR / "rf_model.joblib")
    np.savez(RESULTS_DIR / "rf_predictions.npz", y_true=y_test,
             y_pred=y_pred, subject_ids=subj_test)
    print(f"Test macro-F1: {scores['macro_f1']:.4f} (95% CI: {ci_low:.4f}-{ci_high:.4f})")
    print(f"Test accuracy: {scores['accuracy']:.4f}; errors: {error_summary['n_errors']}")
    print(f"Median train: {train_seconds:.4f}s; predict: {predict_seconds:.4f}s")
    print(f"Saved reproducibility artifacts to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
