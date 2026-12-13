import pandas as pd
import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import MODEL_LABELS


def render():
    meta, m = utils.get_meta(), utils.get_metrics()
    comp = utils.get_csv("model_comparison.csv")
    nice_model = lambda k: MODEL_LABELS.get(k, k)

    ui.page_head("Results", "How well it works",
                 f"The {m['n_rows']:,} examples were split once: <b>{m['n_train']:,} to learn from</b> and "
                 f"<b>{m['n_test']} kept back for the final test</b>, 80 and 20 of each crop. The test fields were "
                 "used exactly once, after the model had been chosen.")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True, key="card_results_1"):
            ui.box_title("Choosing the model", i="🧪", sub=
                           "Five-fold cross-validation on the training fields only. This picked the winner.")
            c = st.columns(2)
            c[0].metric("Macro F1", f"{m['cv']['f1_macro']:.3f}")
            c[1].metric("Accuracy", f"{m['cv']['accuracy'] * 100:.1f}%")
            st.plotly_chart(charts.model_bars(comp, nice_model), width="stretch", config=charts.NOBAR, theme=None)
            st.caption("The rule, written before any scores were seen: take the highest score; if others are within "
                       "one standard deviation, prefer the simplest. Naive Bayes was highest and simplest.")
    with right:
        with st.container(border=True, key="card_results_2"):
            ui.box_title("Final test", "Run once on fields the model never saw.", i="🏁")
            c = st.columns(2)
            c[0].metric("Accuracy", f"{m['test']['accuracy'] * 100:.1f}%")
            c[1].metric("Macro F1", f"{m['test']['f1_macro']:.3f}")
            c = st.columns(2)
            c[0].metric("Precision (macro)", f"{m['test']['precision_macro']:.3f}")
            c[1].metric("Recall (macro)", f"{m['test']['recall_macro']:.3f}")
            st.markdown(f"**{m['test_wrong']} wrong out of {m['n_test']}.** Guessing at random scores "
                        f"{m['baselines_test']['dummy_stratified']['accuracy'] * 100:.0f}%; always guessing "
                        f"the same crop scores {m['baselines_test']['dummy_most_frequent']['accuracy'] * 100:.1f}%.")

    ui.section("Every model side by side", "Five tuned models and two baselines.")
    t = comp[["model", "kind", "cv_f1_mean", "cv_f1_std", "train_f1_mean", "test_accuracy", "test_f1_macro",
              "candidates", "mean_fit_time_s"]].copy()
    t["model"] = t.model.map(nice_model)
    t["kind"] = t.kind.map({"tuned": "tuned with GridSearchCV", "baseline": "baseline"})
    t = t.rename(columns={"model": "Model", "kind": "Type", "cv_f1_mean": "CV macro F1", "cv_f1_std": "CV spread",
                          "train_f1_mean": "F1 on its own training folds", "test_accuracy": "Test accuracy",
                          "test_f1_macro": "Test macro F1", "candidates": "Settings tried",
                          "mean_fit_time_s": "Seconds to train"})
    for c in ["CV macro F1", "CV spread", "F1 on its own training folds", "Test accuracy", "Test macro F1"]:
        t[c] = t[c].round(4)
    t["Seconds to train"] = t["Seconds to train"].round(3)
    st.dataframe(t, width="stretch", hide_index=True)
    st.markdown("Random forest and k-nearest neighbours score a perfect 1.0 on their own training folds but lower in "
                "cross-validation: they memorise. Naive Bayes scores the same on both, so it isn't overfitting. "
                "Random forest ties Naive Bayes on the test set, but it had already lost on cross-validation, and "
                "the test set doesn't get a vote.")
    st.markdown("**Settings the search chose**")
    ui.chips(meta["best_params"])

    ui.section("Where it goes wrong", "The confusion matrix and every mistake on the test set.")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        cm = utils.get_csv("confusion_matrix.csv", index_col=0)
        st.plotly_chart(charts.confusion(cm, utils.nice), width="stretch", config=charts.NOBAR, theme=None)
    with right:
        st.markdown("Each row is the real crop, each column what the model said. Green squares on the diagonal are "
                    "right; anything off the diagonal, in gold, is a mistake.")
        wrong = utils.get_csv("test_mistakes.csv")
        if len(wrong):
            st.markdown(f"All {len(wrong)} mistakes:")
            show = pd.DataFrame({
                "Really": wrong.actual.map(utils.nice), "Model said": wrong.predicted.map(utils.nice),
                "Sure": (wrong.confidence * 100).round(0).astype(int).astype(str) + "%",
                "Rain (mm)": wrong.rainfall.round(0).astype(int), "Humidity": wrong.humidity.round(1)})
            st.dataframe(show, width="stretch", hide_index=True)
            st.markdown("Both are rice fields with rainfall in the band rice shares with jute (about 183 to 200 mm) "
                        "and humidity inside both crops' ranges. The model was also less sure than usual: on correct "
                        "answers its median confidence is 100%. That's why the app warns about close calls.")

    ui.section("Per crop", "Precision, recall and F1 for each crop on the test set.")
    pc = utils.get_csv("per_class_report.csv")
    pc["crop"] = pc.crop.map(utils.nice)
    imperfect = pc[(pc.f1 < 1)].round(3)
    st.markdown(f"{(pc.f1 == 1).sum()} of 22 crops were perfect on every measure. The others:")
    st.dataframe(imperfect.rename(columns={"crop": "Crop", "precision": "Precision", "recall": "Recall",
                                           "f1": "F1", "support": "Test fields"}), width="stretch", hide_index=True)

    ui.section("What the model relies on", "Permutation importance: how much worse the model gets when one input is scrambled.")
    st.plotly_chart(charts.importance(utils.get_csv("importance.csv")), width="stretch", config=charts.NOBAR,
                    theme=None)
    st.markdown("Each input was scrambled ten times on the test fields to see how much worse the model got. Humidity, "
                "potassium and rainfall matter most; pH matters least, because nearly every crop sits between 5.5 "
                "and 7.5.")
