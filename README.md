# AgroPredict: which crop suits this field?

AgroPredict recommends a crop from seven numbers: the nitrogen, phosphorus and potassium in the soil, soil pH, temperature, humidity and rainfall. It's a complete scikit-learn workflow (cleaning, a preprocessing-plus-model pipeline, GridSearchCV with cross-validation, and one final test) served through a Streamlit web app that shows not just *which* crop but *how sure* it is and *why*.

- **GitHub:** https://github.com/abdullahwasimbutt-sudo/agropredict
- **Author:** Abdullah Wasim · **Type:** multiclass classification (22 crops) · **Domain:** agriculture


![Overview page](results/figures/app_overview.png)

---

## 1. Problem

Choosing a crop means weighing soil nutrients, pH, temperature, humidity and rainfall together. AgroPredict turns that into a classification problem: given those seven values, which of 22 crops do they match best?

## 2. Data

The **Crop Recommendation Dataset** published on Kaggle by Atharva Ingle (https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset). 2,200 rows, 22 crops with exactly 100 rows each, seven numeric inputs, one label. See [`data/README.md`](data/README.md) for provenance and licensing notes.

## 3. What the data looks like, and why it matters

| Finding | Evidence | What it changed |
|---|---|---|
| Complete and clean | 0 missing values, 0 duplicate rows, 0 duplicate input rows | No imputation needed (the pipeline keeps a defensive imputer for app input); duplicates are still checked in `src/cleaning.py` |
| Perfectly balanced | 100 rows per crop | Stratified split keeps 80 train / 20 test per crop; no resampling |
| Very different scales | pH ~3.5–10, potassium 5–205, rainfall 20–300 mm | `StandardScaler` in the pipeline for KNN, SVM and logistic regression |
| **Values spread evenly inside each crop** | Mean within-crop excess kurtosis −1.13 to −1.21 (a uniform distribution is −1.2) | The data looks generated from per-crop growing ranges, not measured on farms. Near-perfect accuracy is expected and is reported as a property of the data |
| Correlation only *between* crops | P and K correlate at 0.74 overall (apple and grapes are high in both) but within-crop correlations average 0.075 | Inputs are close to independent inside each crop, which is exactly what Naive Bayes assumes |
| One ambiguous pair | Rice and jute share nearly the same soil ranges; rainfall overlaps at ~183–200 mm, humidity overlaps too | Expected confusion; the app flags close calls |

The notebook [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) has the plots (seaborn) and the numbers.

## 4. Method

```
raw inputs (7 numbers)
   └── Pipeline
        ├── SimpleImputer(median)   defensive: training data has no gaps
        ├── StandardScaler          one scale for all seven inputs
        └── classifier              chosen by GridSearchCV
   → predicted crop + probability for each of the 22 crops
```

1. **Split.** `train_test_split(test_size=0.2, stratify=crop, random_state=42)`: 1,760 training rows and 440 test rows, 80 and 20 per crop. Shuffling is safe because rows are independent examples, not a time series.
2. **Pipeline.** Every learned statistic (imputer medians, scaler means and standard deviations, the classifier) lives inside one scikit-learn `Pipeline`, so cross-validation refits it on each training fold only. That's the guard against data leakage.
3. **Tuning.** `GridSearchCV` with `StratifiedKFold(5, shuffle=True, random_state=42)`, scored by **macro F1** (each crop counts equally), with accuracy tracked as well. 74 settings × 5 folds = 370 fits, all on training data.
4. **Selection rule, written before any scores were seen** (in `src/train.py`): take the highest CV macro F1; if others are within one standard deviation, prefer the simplest (Naive Bayes < logistic regression < KNN < SVM < random forest).
5. **Test.** The chosen pipeline is evaluated once on the 440 held-out rows.

## 5. Results

| Model | Settings tried | CV macro F1 ± std | F1 on own training folds | Test accuracy | Test macro F1 |
|---|---|---|---|---|---|
| **Gaussian Naive Bayes** (selected) | 5 | 0.9949 ± 0.0042 | 0.9946 | 0.9955 | 0.9954 |
| Random forest | 36 | 0.9937 ± 0.0046 | 1.0000 | 0.9955 | 0.9955 |
| Support vector machine | 16 | 0.9846 ± 0.0047 | 0.9933 | 0.9909 | 0.9909 |
| Logistic regression | 5 | 0.9776 ± 0.0058 | 0.9902 | 0.9841 | 0.9840 |
| k-nearest neighbours | 12 | 0.9680 ± 0.0121 | 1.0000 | 0.9818 | 0.9816 |
| Random guess (baseline) | 1 | 0.0469 ± 0.0063 | 0.0429 | 0.0523 | 0.0537 |
| Always one crop (baseline) | 1 | 0.0040 ± 0.0000 | 0.0040 | 0.0455 | 0.0040 |

**Final test (selected model, used once):** accuracy **0.9955**, macro precision 0.9959, macro recall 0.9955, macro F1 **0.9954**. **2 wrong out of 440.**

- **Both mistakes are rice predicted as jute**, at rainfall 187 mm and 201 mm, inside the zone where the two crops overlap. The model was also less sure about them (74% and 84%) than on correct answers (median 100%), which is why the app labels anything under 90% a close call.
- **Why Naive Bayes wins:** it assumes the inputs are independent once the crop is known. That's usually false in real data, but here inside each crop the inputs are almost uncorrelated, so the assumption holds. It also doesn't overfit: 0.9946 on its own training folds against 0.9949 in CV. Random forest and KNN score 1.0 on their training folds; they memorise.
- **Random forest ties on the test set**, but it had already lost in cross-validation, and the test set doesn't get a vote.
- **Permutation importance** (drop in test macro F1 when shuffled, 10 repeats): humidity 0.464 · potassium 0.422 · rainfall 0.376 · phosphorus 0.175 · nitrogen 0.147 · temperature 0.084 · pH 0.054.

| ![Confusion matrix](results/figures/confusion_matrix.png) | ![Model comparison](results/figures/model_comparison.png) ![Importance](results/figures/permutation_importance.png) |
|---|---|

## 6. Limitations (read this)

- **The 99.5% describes this dataset, not real farms.** Each crop's values are spread evenly between fixed limits, which suggests generated data. Real soil tests are noisier and overlap more, so real-world accuracy would be lower.
- **Matching, not advice.** The model says which crop's recorded conditions your field resembles. It knows nothing about prices, yields, irrigation, seed cost, season or region.
- **Only 22 crops.** No wheat, sugarcane or potatoes.
- **No units for N, P, K** in the source; kg/ha is the usual reading for Indian soil tests and is shown as an approximation.
- **Outside the training ranges** the app warns that it's guessing.

## 7. Web app

Streamlit and Plotly, in a light, card-based "fresh field" theme: white cards on warm paper, forest-green brand colour and wheat-gold warnings, with an icon for every crop. Headings use Fraunces and body text Instrument Sans; both fonts are self-hosted in `app/static/fonts` (SIL Open Font License). The Recommend page keeps the result card in view while you move the sliders.

- **Overview:** results in plain numbers, an upfront note on why 99% needs context, the four crop families, an interactive explorer of every crop's range for each input, and a humidity × rainfall map of the training data.
- **Recommend:** seven sliders (or five examples, including a deliberate rice-or-jute close call). It shows the best crop, the top three with probabilities, a close-call warning under 90%, out-of-range warnings, and a **fit chart** showing where each of your values sits inside the recommended crop's range.
- **Compare crops:** any two crops' ranges side by side, which inputs separate them, and how often the model confused them on the test set.
- **How well it works:** cross-validation and the final test kept visibly separate, every model, the confusion matrix, both mistakes, per-crop scores and importance.
- **How it works:** the data findings, the split, GridSearchCV, why Naive Bayes wins, and the pipeline code.
- **About:** source, model and limitations.

The app loads `models/best_pipeline.joblib` and passes it a DataFrame with the seven training column names. There is no preprocessing code in the app.

| ![Recommendation](results/figures/app_recommend.png) | ![Close call](results/figures/app_close_call.png) |
|---|---|

## 8. Run locally

Requires Python 3.13–3.15 (trained on 3.13, tested on 3.15).

```bash
git clone https://github.com/abdullahwasimbutt-sudo/agropredict.git
cd agropredict
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.train        # ~2 min: baselines + GridSearchCV for 5 models (training rows only)
python -m src.evaluate     # the one test evaluation; writes results/ and models/model_meta.json
streamlit run app/streamlit_app.py
pytest                     # 5 tests
```

The trained model and results are committed, so `streamlit run` works without retraining. For the notebook: `pip install jupyter`, then open `notebooks/01_eda.ipynb`.

## 9. Repository

```
.streamlit/config.toml   theme
data/                    Crop_recommendation.csv + source notes
notebooks/01_eda.ipynb   exploration (pandas, seaborn)
src/                     config, cleaning, pipeline, train, evaluate
models/                  best_pipeline.joblib, model_meta.json
results/                 cv_results_*.csv, model_comparison.csv, metrics.json, per_class_report.csv,
                         confusion_matrix.csv, test_mistakes.csv, importance.csv, crop_profiles.csv, figures/
app/                     streamlit_app.py, views/, components.py, charts.py, utils.py, assets/, static/fonts/
tests/test_pipeline.py
```

**Technologies:** Python, pandas, NumPy, scikit-learn, Streamlit, Plotly (interactive app charts), Matplotlib and seaborn (notebook and README figures), GitHub.
