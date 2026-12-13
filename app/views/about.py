import streamlit as st

from app import components as ui, utils
from app.views.shared import AUTHOR, DATASET_URL, GITHUB_URL, MODEL_LABELS


def render():
    meta = utils.get_meta()
    ui.page_head("About", "About this project",
                 f"I'm {AUTHOR}. AgroPredict is a university project: a complete scikit-learn pipeline, tuned with "
                 f"GridSearchCV and cross-validation, tested once on held-back data, and served as this web app.")

    a, b = st.columns(2, gap="medium")
    with a:
        with st.container(border=True, key="card_about_data", height="stretch"):
            ui.box_title("The data", i="📋")
            st.markdown(f"The [Crop Recommendation Dataset]({DATASET_URL}) on Kaggle, published by Atharva Ingle: "
                        "2,200 rows, 22 crops, seven inputs. Its description says it was built by combining rainfall, "
                        "climate and fertiliser data for India. Check the Kaggle page for the current licence before "
                        "reusing it.")
    with b:
        with st.container(border=True, key="card_about_model", height="stretch"):
            ui.box_title("The model", i="🤖")
            st.markdown(f"**{MODEL_LABELS.get(meta['model_name'], meta['model_name'])}**, scikit-learn "
                        f"{meta['sklearn_version']}, with these settings:")
            ui.chips(meta["best_params"])
            st.markdown(f"The code is on [GitHub]({GITHUB_URL}).")

    ui.section("Limitations", "Worth knowing before you rely on a recommendation.")
    ui.limits([
        ("🧪", "Generated, not measured", "The dataset looks generated from per-crop growing ranges, not measured on "
                                         "farms, so accuracy here overstates real-world accuracy."),
        ("💰", "Conditions only", "It recommends by matching conditions: no prices, yields, irrigation, season or region."),
        ("🌾", "22 crops", "Only these crops, and only conditions similar to the training data."),
        ("🔤", "Typefaces", "Fraunces and Instrument Sans, both under the SIL Open Font License."),
    ])
