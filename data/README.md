# Data

**File:** `Crop_recommendation.csv`: 2,200 rows × 8 columns (`N, P, K, temperature, humidity, ph, rainfall, label`), 22 crops with 100 rows each, no missing values, no duplicates.

**Source:** Crop Recommendation Dataset, published on Kaggle by Atharva Ingle:
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

The copy in this repository was taken from the author's own project, Harvestify (https://github.com/Gladiator07/Harvestify, file `Data-processed/crop_recommendation.csv`, MD5 `fa83739710074b21a20b156034538279`).

**How it was made:** the dataset's description says it was built by augmenting rainfall, climate and fertiliser datasets for India. It is not a record of individual farm plots. Within each crop, every feature is spread almost uniformly between a fixed minimum and maximum (see the notebook), consistent with rows generated from per-crop ranges.

**Licence:** check the licence shown on the Kaggle page before redistributing. The Harvestify repository that hosts this copy is GPL-3.0. Cite the Kaggle dataset when using it.

**Fields:** N, P, K are given as the "ratio" of nitrogen, phosphorus and potassium in the soil, with no unit stated (kg/ha is the usual reading for Indian soil tests). Temperature in °C, relative humidity in %, pH, rainfall in mm. `label` is the crop.
