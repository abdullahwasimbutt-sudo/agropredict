import html

import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import MODEL_LABELS
from src.config import FEATURES, LABELS

GROUP_TEXT = {
    "Cereals": "Rice and maize. Rice wants the most rain of any crop here.",
    "Pulses": "Beans and lentils. Most like it dry; chickpea wants the driest air of all.",
    "Fruit": "From apples and grapes on very rich soil to melons on sandy, nitrogen-heavy ground.",
    "Plantation and fibre": "Long-season crops with their own, quite narrow, needs.",
}

INSIGHT = {
    "nitrogen": "Most pulses and fruit need little nitrogen; cotton, coffee, rice, jute, banana and the "
                "melons want a lot.",
    "phosphorus": "Apple and grapes stand far above everything else, which is also why phosphorus and "
                  "potassium look correlated across the whole dataset.",
    "potassium": "Again apple and grapes, at around 200, far above the rest. Potassium alone picks out "
                 "those two almost perfectly.",
    "temperature": "Most ranges overlap heavily, so temperature on its own separates few crops. That's "
                   "why it ranks low in importance.",
    "humidity": "Splits the crops into a dry group (chickpea, kidney beans, pigeon peas, mango) and humid "
                "ones. It's the most important input for the model.",
    "ph": "Almost every crop sits between about 5.5 and 7.5. Only moth beans and pigeon peas tolerate a "
          "wide spread, so pH helps least.",
    "rainfall": "Rice needs the most; rice and jute overlap between about 183 and 200 mm, which is exactly "
                "where the model's only mistakes happen.",
}


def render():
    m = utils.get_metrics()
    prof = utils.get_profiles()
    train = utils.get_train_rows()

    ui.hero("🌱 Machine-learning crop advisor",
            "Which crop suits <em>this field?</em>",
            "Enter seven numbers from a soil test and a weather record. AgroPredict compares them with the growing "
            "conditions of 22 crops and tells you which one fits best, how sure it is, and why.",
            [("Get a recommendation →", "/recommend", True), ("Compare two crops", "/compare", False),
             ("How well it works", "/results", False)],
            ["🌾", "🌽", "🫘", "☕", "🍇", "🥭", "🍉", "🥥", "🍌", "🍊", "🫛", "🍏"])

    acc = m["test"]["accuracy"] * 100
    ui.kpis([
        ("🎯", f"{acc:.1f}%", f"of {m['n_test']} unseen test fields matched correctly"),
        ("🔍", f"{m['test_wrong']}", "mistakes, both rice taken for jute where they overlap"),
        ("🌾", "22", "crops, from rice and lentils to coffee and apples"),
        ("📋", f"{m['n_rows']:,}", "examples in the dataset, 100 for each crop"),
    ])

    ui.callout("Read this before trusting the 99%",
               "<p>The dataset wasn't measured on real farms. It was assembled from Indian rainfall, climate and "
               "fertiliser data, and inside each crop every value is spread evenly between a fixed minimum and "
               "maximum, which suggests rows generated from recommended growing ranges. So the crops sit in tidy, "
               "mostly separate boxes, and almost any sensible model scores above 96%.</p>"
               "<p>What the app really tells you is <b>which crop's recorded range your field falls inside</b>. "
               "Useful, but not agronomic advice: it knows nothing about markets, water access, seed cost or season.</p>",
               i="⚠️")

    # ---------------------------------------------------------------- the crops
    ui.section("Twenty-two crops in four families", "Every crop the model can recommend, grouped by type.")
    cells = []
    for g, crops in utils.GROUPS.items():
        tags = "".join(f'<span class="tag">{ui.icon(c)} {html.escape(utils.nice(c))}</span>' for c in crops)
        cells.append(f'<div class="grp" style="--c:{charts.GROUP_COLORS[g]}"><div class="h">{g}'
                     f'<small>{len(crops)} crops</small></div><div class="b">{html.escape(GROUP_TEXT[g])}</div>'
                     f'<div class="tags">{tags}</div></div>')
    ui.html_block(f'<div class="groups">{"".join(cells)}</div>')

    # ---------------------------------------------------------------- explorer
    ui.section("What each crop needs",
               "Pick an input. The pale bar runs from the lowest to the highest value recorded for each crop; "
               "the solid part is the middle half.")
    feat = st.segmented_control("Input", FEATURES, format_func=lambda f: f"{ui.FEATURE_ICON[f]} {LABELS[f][0]}",
                                label_visibility="collapsed", default="rainfall", key="home_feat")
    feat = feat or "rainfall"
    left, right = st.columns([1.75, 1], gap="medium")
    with left:
        st.plotly_chart(charts.range_explorer(prof, feat, utils.nice), width="stretch", config=charts.NOBAR,
                        theme=None)
    with right:
        med = prof[f"{feat}__50%"].sort_values()
        lo_c, hi_c = med.index[0], med.index[-1]
        name, unit = LABELS[feat]
        u = f" {unit}" if unit else ""
        with st.container(border=True, key="card_home_1"):
            ui.html_block(
                f'<div class="insight"><div class="alts-h">{ui.FEATURE_ICON[feat]} Selected input</div>'
                f'<div class="big">{html.escape(name)}</div>'
                f'<div class="minmax"><div><div class="l">Lowest</div><div class="c">{ui.icon(lo_c)} '
                f'{html.escape(utils.nice(lo_c))}</div><div class="v">≈ {med.iloc[0]:.1f}{u}</div></div>'
                f'<div><div class="l">Highest</div><div class="c">{ui.icon(hi_c)} {html.escape(utils.nice(hi_c))}'
                f'</div><div class="v">≈ {med.iloc[-1]:.1f}{u}</div></div></div>'
                f'<p>{html.escape(INSIGHT[feat])}</p></div>')

    # ---------------------------------------------------------------- clusters
    ui.section("Two inputs already separate a lot",
               "Each dot is one training example, placed by humidity and rainfall only. Hover to see the crop.")
    left, right = st.columns([1.75, 1], gap="medium")
    with left:
        st.plotly_chart(charts.clusters(train, utils.GROUP_OF, utils.nice), width="stretch", config=charts.NOBAR,
                        theme=None)
    with right:
        with st.container(border=True, key="card_home_2"):
            ui.box_title("What this shows", i="🔎")
            st.markdown("Even with two of the seven inputs, most crops form their own **rectangle**.\n\n"
                        "Those rectangles are the clue that the data was generated from ranges, and the reason the "
                        "model can be so accurate. Where rectangles overlap, the soil nutrients settle it.")

    # ---------------------------------------------------------------- how
    ui.section("How a recommendation is made", "All five steps are one saved scikit-learn pipeline.")
    ui.steps([
        ("Your seven values", "from a soil test and local weather"),
        ("Fill any gaps", "a blank becomes the training median"),
        ("Put on one scale", "so rainfall in mm and pH can be compared"),
        (MODEL_LABELS.get(m["model_name"], m["model_name"]), "scores how well you fit each crop"),
        ("Top three crops", "with how sure the model is"),
    ])
