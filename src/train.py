"""Stratified split, baselines, and GridSearchCV over five classifiers.

Run:  python -m src.train          (re-uses cached searches)
      python -m src.train --force  (re-runs every search)

The TEST set is never used here; this script only saves which rows belong to it.

SELECTION RULE (written before any results were seen):
  1. Rank tuned models by mean cross-validated macro F1.
  2. If the runner-up is within one standard deviation of the leader, the
     difference is noise; among all models within that band, pick the
     simplest, in this order: GaussianNB < LogisticRegression < KNN < SVC
     < RandomForest. A simpler model is easier to explain and less likely to
     have fitted quirks of the training data.
  The test set plays no part in this choice.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.cleaning import load_clean
from src.config import (CV_FOLDS, FEATURES, MODEL_PATH, MODELS_DIR, RANDOM_STATE, RESULTS_DIR, TARGET,
                        TEST_SIZE, TUNED_DIR)
from src.pipeline import build_pipeline

# Macro F1 averages the F1 score of each crop equally, so a model can't look
# good by being right about easy crops and wrong about rice vs jute.
# Accuracy is tracked alongside because it is easier to explain.
SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
SIMPLICITY = ["naive_bayes", "logistic_regression", "knn", "svm", "random_forest"]


def split(df: pd.DataFrame):
    """Random but STRATIFIED split: every crop keeps exactly 80 train / 20 test
    rows. Shuffling is fine here: rows are independent samples, not a time series."""
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE)


def model_specs():
    p = "model__"
    return {
        "naive_bayes": (GaussianNB(), {p + "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]}),
        "logistic_regression": (LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
                                {p + "C": [0.01, 0.1, 1, 10, 100]}),
        "knn": (KNeighborsClassifier(),
                {p + "n_neighbors": [3, 5, 7, 9, 11, 15], p + "weights": ["uniform", "distance"]}),
        "svm": (SVC(probability=True, random_state=RANDOM_STATE),   # probability=True: app shows top-3
                {p + "C": [0.1, 1, 10, 100], p + "gamma": ["scale", 0.01, 0.1, 1]}),
        "random_forest": (RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
                          {p + "n_estimators": [200, 400], p + "max_depth": [None, 10, 20],
                           p + "min_samples_leaf": [1, 2, 4], p + "max_features": ["sqrt", None]}),
    }


def summarise(name, kind, f1_te, f1_tr, acc_te, fit_time, n_cand, params=None):
    return {"model": name, "kind": kind,
            "cv_f1_mean": float(np.mean(f1_te)), "cv_f1_std": float(np.std(f1_te)),
            "cv_acc_mean": float(np.mean(acc_te)), "cv_acc_std": float(np.std(acc_te)),
            "train_f1_mean": float(np.mean(f1_tr)),
            "gap": float(np.mean(f1_tr) - np.mean(f1_te)),   # train minus CV: large = overfitting
            "mean_fit_time_s": float(fit_time), "candidates": n_cand,
            "best_params": json.dumps(params) if params else ""}


def select(table: pd.DataFrame) -> str:
    tuned = table[table.kind == "tuned"].sort_values("cv_f1_mean", ascending=False)
    lead = tuned.iloc[0]
    band = tuned[tuned.cv_f1_mean >= lead.cv_f1_mean - lead.cv_f1_std]
    return min(band.model, key=SIMPLICITY.index)


def main(force: bool = False):
    df = load_clean(verbose=True)
    train, test = split(df)
    X, y = train[FEATURES], train[TARGET]
    print(f"\nTRAIN {len(train)} rows | TEST {len(test)} rows "
          f"| per crop: train {train[TARGET].value_counts().unique()}, test {test[TARGET].value_counts().unique()}")
    RESULTS_DIR.mkdir(exist_ok=True); TUNED_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "split_info.json").write_text(json.dumps(
        {"n_train": len(train), "n_test": len(test), "test_size": TEST_SIZE, "stratified": True,
         "random_state": RANDOM_STATE, "test_index": sorted(int(i) for i in test.index)}, indent=1))

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, est in [("dummy_most_frequent", DummyClassifier(strategy="most_frequent")),
                      ("dummy_stratified", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE))]:
        r = cross_validate(est, X, y, cv=cv, scoring=SCORING, return_train_score=True)
        rows.append(summarise(name, "baseline", r["test_f1_macro"], r["train_f1_macro"],
                              r["test_accuracy"], r["fit_time"].mean(), 1))
        print(f"[baseline] {name:22s} CV macro F1 {rows[-1]['cv_f1_mean']:.4f}")

    for name, (model, grid) in model_specs().items():
        cache = TUNED_DIR / f"{name}.joblib"
        if cache.exists() and not force:
            search = joblib.load(cache); print(f"[cached]   {name}")
        else:
            t0 = time.time()
            search = GridSearchCV(build_pipeline(model), grid, cv=cv, scoring=SCORING, refit="f1_macro",
                                  n_jobs=-1, return_train_score=True)
            search.fit(X, y)
            search.total_search_time_ = time.time() - t0
            joblib.dump(search, cache, compress=3)
        pd.DataFrame(search.cv_results_).to_csv(RESULTS_DIR / f"cv_results_{name}.csv", index=False)
        i, r = search.best_index_, search.cv_results_
        k = range(CV_FOLDS)
        params = {kk.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                  for kk, v in search.best_params_.items()}
        rows.append(summarise(name, "tuned", [r[f"split{j}_test_f1_macro"][i] for j in k],
                              [r[f"split{j}_train_f1_macro"][i] for j in k],
                              [r[f"split{j}_test_accuracy"][i] for j in k],
                              r["mean_fit_time"][i], len(r["params"]), params))
        print(f"[tuned]    {name:22s} CV macro F1 {rows[-1]['cv_f1_mean']:.4f} ± {rows[-1]['cv_f1_std']:.4f} "
              f"| {len(r['params'])} candidates | {getattr(search, 'total_search_time_', float('nan')):.0f}s")

    table = pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)
    best = select(table)
    table["selected"] = table.model == best
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\n", table.drop(columns=["best_params"]).round(4).to_string(index=False))

    pipe = joblib.load(TUNED_DIR / f"{best}.joblib").best_estimator_   # refit on all TRAIN rows
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    lead = table[table.kind == "tuned"].iloc[0]
    print(f"\nHighest CV macro F1: {lead.model} ({lead.cv_f1_mean:.4f} ± {lead.cv_f1_std:.4f})")
    print(f"Selected by the rule: {best} | saved {MODEL_PATH.name}: {MODEL_PATH.stat().st_size / 1e6:.2f} MB")
    (RESULTS_DIR / "selection.json").write_text(json.dumps({"best_model": best, "cv_leader": lead.model}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
