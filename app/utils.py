"""Loading, input building, validation and prediction helpers.

The app never re-implements preprocessing: it builds a DataFrame with exactly
the training columns (src.config.FEATURES) and hands it to the saved pipeline,
which does the imputing, scaling and classifying itself.

Pure functions come first (importable by pytest without a Streamlit runtime);
cached wrappers for the pages are at the bottom.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import FEATURES, LABELS, META_PATH, MODEL_PATH, PHYSICAL, RESULTS_DIR

REQUIRED_FILES = [MODEL_PATH, META_PATH, RESULTS_DIR / "metrics.json", RESULTS_DIR / "model_comparison.csv",
                  RESULTS_DIR / "crop_profiles.csv"]

NAMES = {"kidneybeans": "Kidney beans", "mungbean": "Mung bean", "mothbeans": "Moth beans",
         "pigeonpeas": "Pigeon peas", "blackgram": "Black gram"}

# Broad crop groups, used only for colour and wording in the app.
GROUPS = {
    "Cereals": ["rice", "maize"],
    "Pulses": ["chickpea", "kidneybeans", "pigeonpeas", "mothbeans", "mungbean", "blackgram", "lentil"],
    "Fruit": ["pomegranate", "banana", "mango", "grapes", "watermelon", "muskmelon", "apple", "orange", "papaya"],
    "Plantation and fibre": ["coconut", "cotton", "jute", "coffee"],
}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}

# A probability below this, or a runner-up this close, is reported as a close call.
# On the test set the two wrong answers had confidence 0.74 and 0.84; correct ones had a median of 1.00.
CLOSE_CALL = 0.90


def low(label: str) -> str:
    """Lower-case the first letter only, so 'Nitrogen (N)' reads 'nitrogen (N)' mid-sentence."""
    return label[:1].lower() + label[1:]


def nice(crop: str) -> str:
    return NAMES.get(crop, crop.capitalize())


# ------------------------------------------------------------------ pure helpers
def missing_files():
    return [p for p in REQUIRED_FILES if not p.exists()]


def load_model():
    return joblib.load(MODEL_PATH)


def load_meta() -> dict:
    return json.loads(META_PATH.read_text())


def load_profiles() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "crop_profiles.csv").set_index("crop")


def build_frame(inputs: dict | list[dict]) -> pd.DataFrame:
    rows = inputs if isinstance(inputs, list) else [inputs]
    return pd.DataFrame([{f: float(r[f]) for f in FEATURES} for r in rows])[FEATURES]


def recommend(model, inputs: dict, k: int = 3) -> list[tuple[str, float]]:
    """Top-k crops with their predicted probabilities, highest first."""
    p = model.predict_proba(build_frame(inputs))[0]
    order = np.argsort(p)[::-1][:k]
    return [(str(model.classes_[i]), float(p[i])) for i in order]


def is_close_call(top: list[tuple[str, float]]) -> bool:
    return top[0][1] < CLOSE_CALL


def profile_for(profiles: pd.DataFrame, crop: str) -> dict:
    """{feature: {min, q25, median, q75, max}} for one crop (training rows)."""
    r = profiles.loc[crop]
    return {f: {"min": r[f"{f}__min"], "q25": r[f"{f}__25%"], "median": r[f"{f}__50%"],
                "q75": r[f"{f}__75%"], "max": r[f"{f}__max"]} for f in FEATURES}


def fit_report(inputs: dict, prof: dict) -> dict:
    """Which inputs fall inside the crop's training range."""
    return {f: prof[f]["min"] <= inputs[f] <= prof[f]["max"] for f in FEATURES}


def typical_field(profiles: pd.DataFrame, crop: str) -> dict:
    """Training medians for a crop, rounded like a soil test would be."""
    prof = profile_for(profiles, crop)
    out = {}
    for f in FEATURES:
        v = prof[f]["median"]
        out[f] = round(v) if f in ("nitrogen", "phosphorus", "potassium", "rainfall") else round(v, 1)
    return out


def out_of_range(inputs: dict, stats: dict) -> list[str]:
    msgs = []
    for f in FEATURES:
        lo, hi = stats[f]["min"], stats[f]["max"]
        v = inputs[f]
        if v < lo or v > hi:
            name, unit = LABELS[f]
            msgs.append(f"{name} of {v:g}{(' ' + unit) if unit else ''} is outside every value in the training "
                        f"data ({lo:.4g} to {hi:.4g})")
    return msgs


def slider_bounds(f: str, stats: dict) -> tuple[float, float]:
    """A little wider than the training range, so the out-of-range warning can be seen."""
    lo, hi = stats[f]["min"], stats[f]["max"]
    pad = 0.15 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    plo, phi = PHYSICAL[f]
    lo = max(lo, plo) if plo is not None else lo
    hi = min(hi, phi) if phi is not None else hi
    if f in ("nitrogen", "phosphorus", "potassium", "rainfall"):
        return float(np.floor(lo)), float(np.ceil(hi))
    return float(np.floor(lo * 10) / 10), float(np.ceil(hi * 10) / 10)


# ------------------------------------------------------------------ cached wrappers
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_meta() -> dict:
    return load_meta()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return json.loads((RESULTS_DIR / "metrics.json").read_text())


@st.cache_data(show_spinner=False)
def get_profiles() -> pd.DataFrame:
    return load_profiles()


@st.cache_data(show_spinner=False)
def get_csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name, **kw)


@st.cache_data(show_spinner=False)
def get_train_rows() -> pd.DataFrame:
    """Training rows only (for descriptive charts). Exploration, not model input."""
    from src.cleaning import load_clean
    from src.train import split
    train, _ = split(load_clean())
    return train
