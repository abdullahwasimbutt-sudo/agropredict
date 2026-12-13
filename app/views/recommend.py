import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import FMT, STEP, apply_example, current_inputs, examples
from src.config import LABELS


def _slider(f: str, stats: dict):
    name, unit = LABELS[f]
    lo, hi = utils.slider_bounds(f, stats)
    st.slider(f"{ui.FEATURE_ICON[f]} {name}{(' (' + unit + ')') if unit else ''}", lo, hi, step=STEP[f],
              key=f"in_{f}", format=FMT[f])


def render():
    meta, model, prof = utils.get_meta(), utils.get_model(), utils.get_profiles()
    stats = meta["feature_stats_train"]

    ui.page_head("Recommend", "Get a crop recommendation",
                 "Move the sliders to match your field, or load an example. The result updates instantly.")

    early = utils.recommend(model, current_inputs(), k=1)[0]
    ui.html_block(f'<div class="mobile-pred">{ui.icon(early[0])} <b>{utils.nice(early[0])}</b>'
                  f'<span>{early[1] * 100:.0f}% sure</span></div>')

    st.markdown("**Quick start: load an example field**")
    ex = list(examples())
    cols = st.columns(len(ex))
    for c, name in zip(cols, ex):
        c.button(name, on_click=apply_example, args=(name,), width="stretch")

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with st.container(border=True, key="card_recommend_1"):
            ui.box_title("Soil test", "Nutrients and acidity from a lab or kit report.", i="🧪")
            a, b = st.columns(2, gap="medium")
            with a:
                _slider("nitrogen", stats)
                _slider("potassium", stats)
            with b:
                _slider("phosphorus", stats)
                _slider("ph", stats)
            st.caption("N, P and K have no unit in the dataset; kg/ha is the usual reading for Indian soil tests.")
        with st.container(border=True, key="card_recommend_2"):
            ui.box_title("Weather", "Typical conditions over the growing season.", i="🌦️")
            a, b = st.columns(2, gap="medium")
            with a:
                _slider("temperature", stats)
                _slider("rainfall", stats)
            with b:
                _slider("humidity", stats)

    inp = current_inputs()
    top = utils.recommend(model, inp, k=3)
    best, p = top[0]
    close = utils.is_close_call(top)
    best_prof = utils.profile_for(prof, best)
    fit = utils.fit_report(inp, best_prof)
    n_in = sum(fit.values())
    group = utils.GROUP_OF.get(best, "")

    with right:
        ui.html_block('<span class="sticky-col"></span>')
        ui.result_card(best, utils.nice(best), p, close, n_in, group, top, utils.nice)
        if close:
            ui.note(f"<b>{utils.nice(top[0][0])}</b> and <b>{utils.nice(top[1][0])}</b> are both plausible here. "
                    "Your values sit where their growing ranges overlap, so treat this as a choice between the two. "
                    "On the test set, every mistake the model made looked like this.", i="⚖️")
        for msg in utils.out_of_range(inp, stats):
            ui.note(f"{msg}. No crop in the data was grown in these conditions, so the recommendation is a "
                    "guess from the nearest data.")

    ui.section(f"How your field compares with {utils.nice(best).lower()}",
               "Each row is one input. The pale band is the full range recorded for this crop, the solid part its "
               "middle half, and the ◆ is your value. A gold ◆ means you're outside the range.")
    st.plotly_chart(charts.fit_chart(inp, best_prof, utils.nice(best)), width="stretch", config=charts.NOBAR,
                    theme=None)
    outside = [utils.low(LABELS[f][0]) for f, ok in fit.items() if not ok]
    if outside:
        ui.note(f"Outside {utils.nice(best).lower()}'s range: <b>{', '.join(outside)}</b>. The model can still pick "
                "it if no other crop fits better overall.", i="ℹ️")
