"""Central configuration: paths, constants and column lists.

Every path is built from this file's location (pathlib), so the code behaves
the same from the repo root, from app/, in pytest and on Streamlit Cloud.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "Crop_recommendation.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "best_pipeline.joblib"
META_PATH = MODELS_DIR / "model_meta.json"
TUNED_DIR = MODELS_DIR / "_tuned"  # per-model GridSearchCV objects (git-ignored)

# ---------------------------------------------------------------- constants
RANDOM_STATE = 42
TEST_SIZE = 0.20      # 440 of 2,200 rows, 20 per crop (stratified)
CV_FOLDS = 5

# ---------------------------------------------------------------- columns
RENAME_MAP = {"N": "nitrogen", "P": "phosphorus", "K": "potassium", "temperature": "temperature",
              "humidity": "humidity", "ph": "ph", "rainfall": "rainfall", "label": "crop"}
FEATURES = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall"]
TARGET = "crop"

# Display names and units. The dataset describes N, P, K as the "ratio" of each
# nutrient in the soil without a unit; kg/ha is the usual reading in the
# Indian soil-test context it comes from, so it is shown as an approximation.
LABELS = {
    "nitrogen": ("Nitrogen (N)", "kg/ha"), "phosphorus": ("Phosphorus (P)", "kg/ha"),
    "potassium": ("Potassium (K)", "kg/ha"), "temperature": ("Temperature", "°C"),
    "humidity": ("Humidity", "%"), "ph": ("Soil pH", ""), "rainfall": ("Rainfall", "mm"),
}

# Physical limits used to sanity-check the raw data and the app's inputs.
PHYSICAL = {"nitrogen": (0, None), "phosphorus": (0, None), "potassium": (0, None),
            "temperature": (-10, 55), "humidity": (0, 100), "ph": (0, 14), "rainfall": (0, None)}
