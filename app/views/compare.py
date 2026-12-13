import streamlit as st

from app import charts, components as ui, utils
from src.config import FEATURES, LABELS


def _overlap(a: dict, b: dict) -> float:
    """Share of the narrower range that the two ranges have in common (0 = separate, 1 = nested)."""
    lo, hi = max(a["min"], b["min"]), min(a["max"], b["max"])
    narrow = min(a["max"] - a["min"], b["max"] - b["min"]) or 1e-9
    return max(0.0, hi - lo) / narrow


def render():
    meta, prof = utils.get_meta(), utils.get_profiles()
    crops = meta["classes"]

    ui.page_head("Compare", "Compare two crops",
                 "See where two crops' growing conditions overlap and what tells them apart.")
    with st.container(border=True, key="card_compare_pick"):
        a_col, vs, b_col = st.columns([1, .12, 1], vertical_alignment="bottom")
        a = a_col.selectbox("First crop", crops, key="cmp_a", format_func=lambda c: f"{ui.icon(c)}  {utils.nice(c)}")
        vs.markdown('<div style="text-align:center;font-weight:700;color:var(--muted);padding-bottom:.55rem">vs</div>',
                    unsafe_allow_html=True)
        b = b_col.selectbox("Second crop", crops, key="cmp_b", format_func=lambda c: f"{ui.icon(c)}  {utils.nice(c)}")
    if a == b:
        st.info("Pick two different crops to compare.")
        return

    pa, pb = utils.profile_for(prof, a), utils.profile_for(prof, b)
    ov = {f: _overlap(pa[f], pb[f]) for f in FEATURES}
    separate = [f for f, v in ov.items() if v == 0]
    shared = [f for f, v in ov.items() if v >= 0.99]
    cm = utils.get_csv("confusion_matrix.csv", index_col=0)
    mixups = int(cm.loc[a, b] + cm.loc[b, a])

    ui.kpis([
        ("✂️", f"{len(separate)}", "inputs where their ranges don't touch at all"),
        ("🔁", f"{len(shared)}", "inputs with identical or nested ranges"),
        ("🔍", f"{mixups}", f"mix-ups between them on the {meta['n_test']} test fields"),
        ("📏", f"{sum(ov.values()) / len(ov) * 100:.0f}%", "average overlap across the seven inputs"),
    ])

    left, right = st.columns([1.6, 1], gap="medium")
    with left:
        st.plotly_chart(charts.compare(pa, pb, utils.nice(a), utils.nice(b)), width="stretch", config=charts.NOBAR,
                        theme=None)
        st.caption("Each row is scaled to fit both crops, so compare positions within a row, not across rows.")
    with right:
        with st.container(border=True, key="card_compare_verdict"):
            ui.box_title("What tells them apart", i="🧭")
            if separate:
                names = ", ".join(f"**{utils.low(LABELS[f][0])}**" for f in separate)
                st.markdown(f"Their ranges don't touch at all on {names}. Any one of those is enough to tell "
                            f"{utils.nice(a).lower()} from {utils.nice(b).lower()}, and the model rarely confuses them.")
            else:
                part = sorted(ov, key=ov.get)[:2]
                st.markdown(f"Their ranges overlap on every input. They differ most on "
                            f"**{utils.low(LABELS[part[0]][0])}** and **{utils.low(LABELS[part[1]][0])}**, but there "
                            "are fields that fit both. Expect close calls between these two.")
            if shared:
                st.markdown("Identical or nested ranges, so no help at all: " +
                            ", ".join(utils.low(LABELS[f][0]) for f in shared) + ".")

    ui.section("The numbers", "Training ranges for each input and how much they overlap.")
    rows = []
    for f in FEATURES:
        name, unit = LABELS[f]
        rows.append({"Input": f"{name}{(' (' + unit + ')') if unit else ''}",
                     utils.nice(a): f"{pa[f]['min']:g} to {pa[f]['max']:g}",
                     utils.nice(b): f"{pb[f]['min']:g} to {pb[f]['max']:g}",
                     "Overlap": ov[f] * 100})
    st.dataframe(rows, width="stretch", hide_index=True,
                 column_config={"Overlap": st.column_config.ProgressColumn("Overlap", format="%.0f%%",
                                                                           min_value=0, max_value=100)})
