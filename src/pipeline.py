"""The single scikit-learn object that turns raw soil/weather values into a crop.

LEAKAGE NOTE (the answer to "where is the scaler fitted?"):
The imputer's medians, the scaler's means and standard deviations, and the
classifier itself all live inside this Pipeline. GridSearchCV clones the whole
pipeline and fits it on the training part of each cross-validation fold only,
so the validation part never influences the scaling. After the search the best
pipeline is refit once on the full training set; the test set is only ever
passed to predict().
"""
from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(model) -> Pipeline:
    return Pipeline([
        # The data has no missing values, so during training this changes
        # nothing. It is defensive: if the app ever sends an empty field, the
        # pipeline fills it with the training median instead of crashing.
        ("impute", SimpleImputer(strategy="median")),
        # The seven inputs live on very different scales (pH 3.5-10, rainfall
        # 20-300 mm, potassium 5-205). Distance- and penalty-based models
        # (KNN, SVM, logistic regression) need them on one scale; tree models
        # and naive Bayes are unaffected, so one pipeline serves every candidate.
        ("scale", StandardScaler()),
        ("model", model),
    ])
