"""Run from the project root:  pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.naive_bayes import GaussianNB  # noqa: E402

from src.cleaning import load_clean  # noqa: E402
from src.config import FEATURES, MODEL_PATH, TARGET  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402
from src.train import split  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_clean()


def test_data_is_clean_and_balanced(df):
    assert len(df) == 2200 and df[TARGET].nunique() == 22
    assert not df.isna().any().any() and not df.duplicated().any()


def test_split_is_stratified_and_disjoint(df):
    train, test = split(df)
    assert set(train.index).isdisjoint(test.index)
    assert (test[TARGET].value_counts() == 20).all() and (train[TARGET].value_counts() == 80).all()


def test_pipeline_fits_and_predicts_known_crops(df):
    pipe = build_pipeline(GaussianNB()).fit(df[FEATURES].iloc[::4], df[TARGET].iloc[::4])
    pred = pipe.predict(df[FEATURES].iloc[1:50])
    assert set(pred) <= set(df[TARGET])
    proba = pipe.predict_proba(df[FEATURES].iloc[:5])
    assert np.allclose(proba.sum(axis=1), 1)


def test_saved_model_predicts_from_raw_row(df):
    import joblib
    assert MODEL_PATH.exists(), "run `python -m src.train` first"
    model = joblib.load(MODEL_PATH)
    assert model.predict(df[FEATURES].iloc[[0]]).shape == (1,)


def test_app_recommends_for_every_example():
    from app import utils
    from app.views.shared import BORDERLINE, EXAMPLE_CROPS
    model, prof = utils.load_model(), utils.load_profiles()
    for crop in EXAMPLE_CROPS:
        top = utils.recommend(model, utils.typical_field(prof, crop))
        assert top[0][0] == crop and len(top) == 3
    top = utils.recommend(model, BORDERLINE)
    assert {top[0][0], top[1][0]} == {"rice", "jute"} and utils.is_close_call(top)
