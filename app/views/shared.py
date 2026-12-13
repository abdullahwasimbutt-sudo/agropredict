"""Constants and session-state helpers shared by several pages."""
from __future__ import annotations

import streamlit as st

from app import utils
from src.config import FEATURES

GITHUB_URL = "https://github.com/abdullahwasimbutt-sudo/agropredict"
DATASET_URL = "https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset"
AUTHOR = "Abdullah Wasim"

MODEL_LABELS = {"naive_bayes": "Gaussian Naive Bayes", "logistic_regression": "Logistic regression",
                "knn": "k-nearest neighbours", "svm": "Support vector machine", "random_forest": "Random forest",
                "dummy_most_frequent": "Always guess one crop", "dummy_stratified": "Random guess"}

# Example fields. Four are the training medians for one crop; the last sits in
# the zone where rice and jute overlap, to show what a close call looks like.
EXAMPLE_CROPS = ["rice", "chickpea", "coffee", "apple"]
BORDERLINE = {"nitrogen": 80, "phosphorus": 47, "potassium": 40, "temperature": 24.5, "humidity": 82.5,
              "ph": 6.8, "rainfall": 192}
STEP = {"nitrogen": 1.0, "phosphorus": 1.0, "potassium": 1.0, "temperature": 0.1, "humidity": 0.5,
        "ph": 0.1, "rainfall": 1.0}
FMT = {"nitrogen": "%.0f", "phosphorus": "%.0f", "potassium": "%.0f", "temperature": "%.1f",
       "humidity": "%.1f", "ph": "%.1f", "rainfall": "%.0f"}


def examples() -> dict[str, dict]:
    prof = utils.get_profiles()
    from app.components import icon
    ex = {f"{icon(c)} Typical {utils.nice(c).lower()}": utils.typical_field(prof, c) for c in EXAMPLE_CROPS}
    ex["⚖️ Rice or jute?"] = BORDERLINE
    return ex


def init_state():
    if st.session_state.get("_init"):
        return
    start = utils.typical_field(utils.get_profiles(), "maize")
    for f in FEATURES:
        st.session_state[f"in_{f}"] = float(start[f])
    st.session_state["cmp_a"], st.session_state["cmp_b"] = "rice", "jute"
    st.session_state["_init"] = True


def apply_example(name: str):
    vals = examples()[name]
    for f in FEATURES:
        st.session_state[f"in_{f}"] = float(vals[f])
    st.toast(f"Loaded the example: {name}")


def current_inputs() -> dict:
    return {f: float(st.session_state[f"in_{f}"]) for f in FEATURES}
