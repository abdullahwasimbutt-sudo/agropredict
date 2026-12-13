import html

import streamlit as st

from app import components as ui, utils

ISSUES = [
    ("No missing values, no duplicates",
     "All 2,200 rows are complete and none repeats another, even ignoring the label. The cleaning code still "
     "checks, so a different copy of the file can't slip duplicates into both training and test."),
    ("Perfectly balanced",
     "Exactly 100 examples per crop. No resampling is needed, and accuracy and macro F1 come out almost equal."),
    ("Very different scales",
     "pH runs from about 3.5 to 10, potassium from 5 to 205, rainfall from 20 to 300 mm. Models that measure "
     "distance or penalise large weights need these on one scale, so the pipeline standardises them."),
    ("Values spread evenly inside each crop",
     "Real measurements bunch around a typical value. Here each crop's values are spread evenly between a minimum "
     "and a maximum, which points to rows generated from recommended ranges. This explains the near-perfect scores."),
    ("A correlation that isn't there inside a crop",
     "Phosphorus and potassium correlate at 0.74 overall, because apple and grapes are high in both. Within any one "
     "crop the inputs are almost uncorrelated (mean 0.08). That matters for choosing the model."),
    ("One genuinely ambiguous pair",
     "Rice and jute share nearly the same soil ranges and overlap on rainfall (about 183 to 200 mm) and humidity. "
     "Some fields are a real coin toss between them."),
]

ICONS = ['✅', '⚖️', '📏', '📊', '🔗', '🌾']


def render():
    meta = utils.get_meta()
    ui.page_head("Method", "How it works",
                 "The decisions behind the model, in plain language. Technical detail is in the expandable sections.")

    ui.section("What the data looks like", "Six findings from exploring the data, and what each one changed.", "01")
    cells = "".join(f'<div class="issue"><div class="ic">{ic}</div><div class="h">{html.escape(h)}</div>'
                    f'<div class="b">{html.escape(b)}</div></div>' for ic, (h, b) in zip(ICONS, ISSUES))
    st.markdown(f'<div class="issues">{cells}</div>', unsafe_allow_html=True)

    ui.section("Splitting the data", num="02")
    st.markdown(
        "Before anything else, 20% of the examples (20 per crop) were locked away as a final test. The split is "
        "random but **stratified**, so every crop keeps exactly the same share in training and test.\n\n"
        "Shuffling is safe here because each row is an independent example: one field's values don't depend on "
        "the row before it. (That isn't true of time series, where shuffling leaks the future into training.)")

    ui.section("Choosing and tuning the model", num="03")
    st.markdown(
        "Five kinds of classifier were tried: Gaussian Naive Bayes, logistic regression, k-nearest neighbours, a "
        "support vector machine and a random forest, plus two dumb baselines. Each has settings to tune, and "
        "**GridSearchCV** tries every combination in a small grid.\n\n"
        "Every combination is judged by **five-fold stratified cross-validation**: the training fields are cut into "
        "five equal parts, the model learns from four and is scored on the fifth, five times over. The score is "
        "**macro F1**, which averages each crop's F1 equally, so a model can't hide a weak crop behind 21 easy ones.")
    comp = utils.get_csv("model_comparison.csv")
    tuned = comp[comp.kind == "tuned"]
    fits = int(tuned.candidates.sum()) * 5
    st.markdown(f"In total that's {int(tuned.candidates.sum())} combinations × 5 folds = **{fits} model fits**, "
                "all on training data.")

    with st.expander("Why Naive Bayes wins here"):
        st.markdown(
            "Naive Bayes assumes that, once you know the crop, the inputs tell you nothing about each other. In "
            "most real data that's false, which is why it's called naive. In this dataset it's very nearly true: "
            "inside each crop the inputs are almost uncorrelated, as if each was drawn separately from its own range. "
            "So the simplest model's main assumption fits the data, and it wins without overfitting: it scores the "
            "same on the data it trained on as on data it didn't.\n\n"
            "It also gives honest probabilities for the top three crops, which the app uses for close calls.")

    ui.section("Keeping the test clean", num="04")
    st.markdown(
        "Anything learned from data, the median used to fill gaps, the mean and spread used for scaling, and the "
        "model itself, lives inside one scikit-learn pipeline. In cross-validation that whole pipeline is rebuilt on "
        "each training part, so the part being scored never influences the scaling. The app loads the same saved "
        "pipeline and gives it your raw numbers, so there's no second copy of the preprocessing to drift.")
    with st.expander("The pipeline in code"):
        st.code("""Pipeline([
    ("impute", SimpleImputer(strategy="median")),   # defensive: the data has no gaps
    ("scale",  StandardScaler()),                   # one scale for all seven inputs
    ("model",  GaussianNB(var_smoothing=...)),      # chosen by GridSearchCV
])

GridSearchCV(pipeline, param_grid, scoring={"f1_macro", "accuracy"}, refit="f1_macro",
             cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))""", language="python")
        st.markdown("Scaling has almost no effect on Naive Bayes itself; it's in the pipeline because the other "
                    "candidates need it, and every candidate goes through the same steps.")

    ui.section("What it can't tell you", num="05")
    ui.limits([
        ("💰", "Profit, demand or water", "It matches conditions to crops, nothing more."),
        ("🚜", "Real farms", "The data looks generated from growing ranges, so 99% here won't be 99% on real soil tests."),
        ("📋", "Crops outside the list", "Only these 22. Wheat, sugarcane and potatoes aren't in the data."),
        ("🧭", "Conditions it never saw", "Outside the training ranges, the app warns you."),
    ])
