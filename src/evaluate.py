"""The ONE evaluation on the held-out test set, plus files for the web app.

Run after src.train:  python -m src.evaluate

The model was already chosen in train.py from cross-validation alone. Other
models' test scores are reported for context only; they cannot change the choice.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src.cleaning import load_clean
from src.config import (FEATURES, FIGURES_DIR, META_PATH, MODEL_PATH, RANDOM_STATE, RESULTS_DIR, TARGET,
                        TUNED_DIR)
from src.train import split

SOIL, GREEN, GOLD = "#2A2118", "#7FB069", "#D9A441"


def scores(y, p):
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, p)), "precision_macro": float(pm),
            "recall_macro": float(rm), "f1_macro": float(fm)}


def main():
    df = load_clean()
    train, test = split(df)
    X_tr, y_tr, X_te, y_te = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]
    comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    best = json.loads((RESULTS_DIR / "selection.json").read_text())["best_model"]
    pipe = joblib.load(MODEL_PATH)
    classes = list(pipe.classes_)

    # ---------------- the single test evaluation of the chosen model
    pred = pipe.predict(X_te)
    best_test = scores(y_te, pred)

    test_rows = {best: best_test}
    for name, est in [("dummy_most_frequent", DummyClassifier(strategy="most_frequent")),
                      ("dummy_stratified", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE))]:
        test_rows[name] = scores(y_te, est.fit(X_tr, y_tr).predict(X_te))
    for name in comp.loc[(comp.kind == "tuned") & (comp.model != best), "model"]:
        other = joblib.load(TUNED_DIR / f"{name}.joblib").best_estimator_
        test_rows[name] = scores(y_te, other.predict(X_te))
    for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
        comp[f"test_{k}"] = comp.model.map(lambda m: test_rows[m][k])
    comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    cvb = comp.set_index("model").loc[best]
    print("=" * 70)
    print(f"CROSS-VALIDATION (training rows only, 5 stratified folds) - {best}")
    print(f"  macro F1 {cvb.cv_f1_mean:.4f} ± {cvb.cv_f1_std:.4f} | accuracy {cvb.cv_acc_mean:.4f}")
    print(f"HELD-OUT TEST ({len(test)} rows, used once)")
    print("  " + " | ".join(f"{k} {v:.4f}" for k, v in best_test.items()))
    print(f"  wrong: {int((pred != y_te).sum())} of {len(test)}")
    print("=" * 70)
    print(comp[["model", "cv_f1_mean", "cv_f1_std", "test_accuracy", "test_f1_macro", "selected"]]
          .round(4).to_string(index=False))

    # ---------------- per-crop report, confusion matrix, mistakes
    rep = pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0)).T
    per_class = rep.loc[classes, ["precision", "recall", "f1-score", "support"]].rename(columns={"f1-score": "f1"})
    per_class.index.name = "crop"
    per_class.reset_index().to_csv(RESULTS_DIR / "per_class_report.csv", index=False)
    cm = confusion_matrix(y_te, pred, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(RESULTS_DIR / "confusion_matrix.csv")

    proba = pipe.predict_proba(X_te)
    wrong = test.assign(predicted=pred, confidence=proba.max(axis=1))
    wrong = wrong[wrong[TARGET] != wrong.predicted].rename(columns={TARGET: "actual"})
    wrong.to_csv(RESULTS_DIR / "test_mistakes.csv", index=False)
    print("\nMistakes on the test set:")
    print(wrong[["actual", "predicted", "confidence", "rainfall", "humidity"]].round(3).to_string(index=False))

    # Confidence on correct vs wrong answers (is the probability useful?)
    conf = pd.DataFrame({"correct": pred == y_te, "confidence": proba.max(axis=1)})
    print("\nMedian confidence: correct", round(conf[conf.correct].confidence.median(), 3),
          "| wrong", round(conf[~conf.correct].confidence.median(), 3) if (~conf.correct).any() else "-")

    # ---------------- permutation importance on TEST
    pi = permutation_importance(pipe, X_te, y_te, n_repeats=10, random_state=RANDOM_STATE,
                                scoring="f1_macro", n_jobs=-1)
    imp = (pd.DataFrame({"feature": FEATURES, "importance_mean": pi.importances_mean,
                         "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False))
    imp.to_csv(RESULTS_DIR / "importance.csv", index=False)
    print("\nPermutation importance (drop in test macro F1 when shuffled):")
    print(imp.round(3).to_string(index=False))

    # ---------------- training-data crop profiles for the app (TRAIN rows only)
    prof = train.groupby(TARGET)[FEATURES].describe(percentiles=[.25, .5, .75])
    prof.columns = [f"{f}__{s}" for f, s in prof.columns]
    keep = [c for c in prof.columns if c.split("__")[1] in ("min", "25%", "50%", "75%", "max", "mean")]
    prof[keep].round(3).reset_index().to_csv(RESULTS_DIR / "crop_profiles.csv", index=False)

    meta = {
        "model_name": best,
        "best_params": json.loads(cvb.best_params),
        "sklearn_version": sklearn.__version__,
        "classes": classes,
        "n_rows": len(df), "n_train": len(train), "n_test": len(test),
        "cv": {"f1_macro": cvb.cv_f1_mean, "f1_macro_std": cvb.cv_f1_std, "accuracy": cvb.cv_acc_mean},
        "test": best_test,
        "test_wrong": int((pred != y_te).sum()),
        "baselines_test": {k: test_rows[k] for k in ["dummy_most_frequent", "dummy_stratified"]},
        "feature_stats_train": {f: {"min": float(X_tr[f].min()), "max": float(X_tr[f].max()),
                                    "median": float(X_tr[f].median())} for f in FEATURES},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(
        {k: meta[k] for k in ["model_name", "cv", "test", "test_wrong", "baselines_test", "n_rows",
                              "n_train", "n_test"]}, indent=2))

    # ---------------- static figures for the README
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(11, 9.5))
    sns.heatmap(pd.DataFrame(cm, index=classes, columns=classes), annot=True, fmt="d", cbar=False,
                cmap=sns.light_palette(GREEN, as_cmap=True), linewidths=.5, linecolor="#eee", ax=ax,
                annot_kws={"size": 8})
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    ax.set_title(f"Confusion matrix, held-out test ({len(test)} rows, {meta['test_wrong']} wrong)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    c = comp[comp.kind == "tuned"].sort_values("cv_f1_mean")
    ax.barh(c.model, c.cv_f1_mean, xerr=c.cv_f1_std, color=[GREEN if s else "#BFB6A8" for s in c.selected])
    ax.set_xlim(0.94, 1.0); ax.set_xlabel("cross-validated macro F1 (± 1 std)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    i2 = imp.iloc[::-1]
    ax.barh(i2.feature, i2.importance_mean, xerr=i2.importance_std, color=GOLD)
    ax.set_xlabel("drop in test macro F1 when the feature is shuffled")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=120); plt.close(fig)
    print("\nSaved results/*.csv, metrics.json, models/model_meta.json, figures/*.png")


if __name__ == "__main__":
    main()
