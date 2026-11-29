"""Focused study: PCA components vs macro-F1 and prediction time for the SVM (owner: Serene Plummer).

Question: How does the number of PCA components affect macro-F1 and prediction
time for an RBF-SVM classifying unseen participants?

Controlled factor: PCA dimension k in {20, 50, 100, 200}, plus the 561-feature
SVM with no PCA as the baseline.
Held fixed: official participant split, seed, StandardScaler, C (chosen by grouped
CV on the full-feature SVM in src/svm_pca_pipeline.py), gamma='scale'
(gamma = 1 / (d * Var(X)), so it adapts to each dimension d), metrics, timing method.

The k values were fixed in the proposal before any test results, so reporting a
test score for every k is the experiment itself, not model selection.

Sensitivity check: re-tune (C, gamma) with grouped 7-fold CV at k=20 and k=200
and re-evaluate, to see whether the conclusion depends on the frozen C.

Run from the repo root, after src.svm_pca_pipeline:  python -m src.focused_study
Outputs (results/): focused_study_results.csv, focused_study_per_class_f1.csv,
focused_study_sensitivity.csv, focused_study_f1_vs_k.png, focused_study_time_vs_k.png,
focused_study_confusion_k20.png, focused_study.json
"""

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from src.data import (
    ACTIVITY_NAMES,
    REPO_ROOT,
    SEED,
    load_train_test,
    participant_folds,
    set_random_seed,
)
from src.evaluate import LABELS, bootstrap_ci, median_time, score_predictions
from src.svm_pca_pipeline import (
    grouped_cv_score,
    hardware_info,
    make_pipeline,
    plot_confusion_matrix,
)

RESULTS_DIR = REPO_ROOT / "results"

K_VALUES = [20, 50, 100, 200, None]  # None = 561-feature baseline, no PCA
SENSITIVITY_K = [20, 200]
SENS_C_GRID = [1, 10, 100, 1000]
SENS_GAMMA_GRID = ["scale", 3e-4, 1e-3, 3e-3, 1e-2]


def load_frozen_C():
    path = RESULTS_DIR / "svm_metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.svm_pca_pipeline` first; "
            "it chooses C on the full-feature SVM."
        )
    with open(path) as f:
        return float(json.load(f)["best_params"]["C"])


def k_label(k):
    return "561 (no PCA)" if k is None else str(k)


def evaluate_setting(X_train, y_train, X_test, y_test, subj_test, C, gamma, k):
    """Fit one setting on all training data, test once, and collect every reported quantity."""
    model = make_pipeline(C=C, gamma=gamma, n_components=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    scores = score_predictions(y_test, y_pred, subj_test)
    ci_low, ci_high = bootstrap_ci(y_test, y_pred, subj_test, n_boot=1000, seed=SEED)
    per_class = f1_score(y_test, y_pred, labels=LABELS, average=None, zero_division=0)

    if k is None:
        explained = 1.0
    else:
        explained = float(np.sum(model.named_steps["pca"].explained_variance_ratio_))

    row = {
        "n_components": k_label(k),
        "dimension": 561 if k is None else k,
        "C": C,
        "gamma": gamma,
        "test_macro_f1": float(scores["macro_f1"]),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "test_accuracy": float(scores["accuracy"]),
        "cumulative_explained_variance": explained,
        "n_support_vectors": int(model.named_steps["svm"].n_support_.sum()),
        "train_time_median_s": median_time(lambda: clone(model).fit(X_train, y_train), repeats=5),
        "predict_time_median_s": median_time(lambda: model.predict(X_test), repeats=5),
    }
    per_class_row = {"n_components": k_label(k)}
    per_class_row.update({ACTIVITY_NAMES[l]: float(f) for l, f in zip(LABELS, per_class)})
    return row, per_class_row, scores


def sensitivity_check(X_train, y_train, subj_train, X_test, y_test, subj_test, frozen_rows):
    """Re-tune (C, gamma) by grouped CV at k=20 and k=200, then test once each."""
    folds = list(participant_folds(X_train, y_train, subj_train))
    rows = []
    for k in SENSITIVITY_K:
        best = None
        for C, gamma in itertools.product(SENS_C_GRID, SENS_GAMMA_GRID):
            mean, std = grouped_cv_score(make_pipeline(C=C, gamma=gamma, n_components=k),
                                         X_train, y_train, folds)
            print(f"    k={k:<4} C={C:<5} gamma={str(gamma):<7} CV macro-F1={mean:.4f}")
            if best is None or mean > best[0] + 1e-12:
                best = (mean, std, C, gamma)
        cv_mean, cv_std, C, gamma = best
        retuned, _, _ = evaluate_setting(X_train, y_train, X_test, y_test, subj_test, C, gamma, k)
        frozen = frozen_rows[k_label(k)]
        rows.append({
            "n_components": k,
            "frozen_C": frozen["C"],
            "frozen_gamma": frozen["gamma"],
            "frozen_test_macro_f1": frozen["test_macro_f1"],
            "retuned_C": C,
            "retuned_gamma": gamma,
            "retuned_cv_macro_f1": cv_mean,
            "retuned_test_macro_f1": retuned["test_macro_f1"],
            "retuned_ci95_low": retuned["ci95_low"],
            "retuned_ci95_high": retuned["ci95_high"],
            "macro_f1_change": retuned["test_macro_f1"] - frozen["test_macro_f1"],
        })
        print(f"  k={k}: frozen macro-F1 {frozen['test_macro_f1']:.4f} -> "
              f"re-tuned (C={C}, gamma={gamma}) {retuned['test_macro_f1']:.4f}")
    return pd.DataFrame(rows)


def plot_f1_vs_k(df, path):
    pca = df[df["n_components"] != "561 (no PCA)"]
    base = df[df["n_components"] == "561 (no PCA)"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    yerr = np.vstack([pca["test_macro_f1"] - pca["ci95_low"], pca["ci95_high"] - pca["test_macro_f1"]])
    ax.errorbar(pca["dimension"], pca["test_macro_f1"], yerr=yerr, marker="o", capsize=4,
                label="PCA + SVM (95% bootstrap CI)")
    ax.axhline(base["test_macro_f1"], color="gray", linestyle="--",
               label=f"561 features, no PCA ({base['test_macro_f1']:.3f})")
    ax.axhspan(base["ci95_low"], base["ci95_high"], color="gray", alpha=0.12)
    ax.set_xscale("log")
    ax.set_xticks(pca["dimension"], [str(d) for d in pca["dimension"]])
    ax.minorticks_off()
    ax.set_xlabel("PCA components (log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Macro-F1 vs number of PCA components (unseen participants)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_time_vs_k(df, path):
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    x = df["dimension"]
    ax1.plot(x, df["predict_time_median_s"] * 1000, marker="o", color="tab:blue",
             label="Prediction time (median of 5)")
    ax1.set_xscale("log")
    ax1.set_xticks(x, [str(d) for d in x])
    ax1.minorticks_off()
    ax1.set_xlabel("Input dimension (561 = no PCA)")
    ax1.set_ylabel("Prediction time on test set (ms)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(x, df["n_support_vectors"], marker="s", color="tab:orange", label="Support vectors")
    ax2.set_ylabel("Number of support vectors", color="tab:orange")
    ax1.set_title("Prediction cost vs dimension")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    set_random_seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    C = load_frozen_C()
    X_train, y_train, subj_train, X_test, y_test, subj_test = load_train_test()
    print(f"Train: {X_train.shape}, test: {X_test.shape}, frozen C={C:g}, gamma='scale'")

    print("Main sweep (only the PCA dimension changes):")
    rows, per_class_rows, frozen_rows = [], [], {}
    for k in K_VALUES:
        row, per_class_row, scores = evaluate_setting(
            X_train, y_train, X_test, y_test, subj_test, C, "scale", k)
        rows.append(row)
        per_class_rows.append(per_class_row)
        frozen_rows[row["n_components"]] = row
        if k == min(v for v in K_VALUES if v is not None):
            plot_confusion_matrix(scores["confusion_matrix"],
                                  RESULTS_DIR / f"focused_study_confusion_k{k}.png",
                                  f"PCA ({k}) + RBF-SVM confusion matrix (test set)")
        print(f"  k={row['n_components']:<13} macro-F1={row['test_macro_f1']:.4f} "
              f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]  "
              f"var={row['cumulative_explained_variance']:.3f}  "
              f"SVs={row['n_support_vectors']}  predict={row['predict_time_median_s']*1000:.0f} ms")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "focused_study_results.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(RESULTS_DIR / "focused_study_per_class_f1.csv", index=False)
    plot_f1_vs_k(df, RESULTS_DIR / "focused_study_f1_vs_k.png")
    plot_time_vs_k(df, RESULTS_DIR / "focused_study_time_vs_k.png")

    print("Sensitivity check: re-tune (C, gamma) at k=20 and k=200:")
    sens = sensitivity_check(X_train, y_train, subj_train, X_test, y_test, subj_test, frozen_rows)
    sens.to_csv(RESULTS_DIR / "focused_study_sensitivity.csv", index=False)

    summary = {
        "question": "How does the number of PCA components affect macro-F1 and prediction "
                    "time for an RBF-SVM classifying unseen participants?",
        "controlled_factor": "PCA n_components",
        "held_fixed": {"C": C, "gamma": "scale", "scaler": "StandardScaler",
                       "split": "official UCI HAR participant split", "seed": SEED},
        "predict_time_includes": "scaling + PCA transform + SVM predict on the full test set",
        "results": rows,
        "per_class_f1": per_class_rows,
        "sensitivity": sens.to_dict(orient="records"),
        "hardware": hardware_info(),
    }
    with open(RESULTS_DIR / "focused_study.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()