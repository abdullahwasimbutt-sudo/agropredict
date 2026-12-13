"""Small HTML building blocks and CSS injection."""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"

# One icon per crop, shown next to its name. Crops without a fitting emoji share a generic one.
CROP_ICON = {
    "rice": "🌾", "maize": "🌽", "chickpea": "🫘", "kidneybeans": "🫘", "pigeonpeas": "🫛", "mothbeans": "🫘",
    "mungbean": "🫛", "blackgram": "🫘", "lentil": "🫘", "pomegranate": "🍎", "banana": "🍌", "mango": "🥭",
    "grapes": "🍇", "watermelon": "🍉", "muskmelon": "🍈", "apple": "🍏", "orange": "🍊", "papaya": "🌴",
    "coconut": "🥥", "cotton": "☁️", "jute": "🌿", "coffee": "☕",
}
FEATURE_ICON = {"nitrogen": "🧪", "phosphorus": "🧪", "potassium": "🧪", "ph": "⚗️",
                "temperature": "🌡️", "humidity": "💧", "rainfall": "🌧️"}

_e = html.escape


def icon(crop: str) -> str:
    return CROP_ICON.get(crop, "🌱")


def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


def inject_css():
    if CSS_PATH.exists():
        html_block(f"<style>{CSS_PATH.read_text()}</style>")


def page_head(eyebrow: str, title: str, text: str = ""):
    p = f"<p>{text}</p>" if text else ""
    html_block(f'<div class="page-head"><div class="eyebrow">{_e(eyebrow)}</div><h1>{_e(title)}</h1>{p}</div>')


def section(title: str, sub: str = "", num: str = ""):
    s = f'<div class="sub">{sub}</div>' if sub else ""
    n = f'<div class="num">{_e(num)}</div>' if num else ""
    html_block(f'<div class="sec"><div><h2>{_e(title)}</h2>{s}</div>{n}</div>')


def hero(kicker: str, title_html: str, text: str, ctas: list[tuple[str, str, bool]], art: list[str]):
    btns = "".join(f'<a class="btn {"primary" if primary else "ghost"}" href="{u}" target="_self">{_e(t)}</a>'
                   for t, u, primary in ctas)
    tiles = "".join(f"<span>{a}</span>" for a in art)
    html_block(f'<div class="hero"><div><div class="kicker">{_e(kicker)}</div><h1>{title_html}</h1>'
               f'<p>{_e(text)}</p><div class="cta">{btns}</div></div><div class="hero-art">{tiles}</div></div>')


def kpis(items: list[tuple[str, str, str]]):
    """(icon, number, caption); the first card is highlighted."""
    cells = "".join(f'<div class="kpi{" hl" if i == 0 else ""}"><div class="ic">{ic}</div><div class="n">{n}</div>'
                    f'<div class="t">{_e(t)}</div></div>' for i, (ic, n, t) in enumerate(items))
    html_block(f'<div class="kpis">{cells}</div>')


# kept for compatibility with older pages
def figures(items: list[tuple[str, str]]):
    kpis([("📊", n, t) for n, t in items])


def note(msg: str, i: str = "⚠️"):
    html_block(f'<div class="note"><span class="i">{i}</span><div>{msg}</div></div>')


def callout(title: str, body_html: str, i: str = "💡"):
    html_block(f'<div class="callout"><div class="ic">{i}</div><div><div class="h">{_e(title)}</div>'
               f'{body_html}</div></div>')


honest = callout


def box_title(title: str, sub: str = "", i: str = ""):
    ic = f'<span class="ic">{i}</span>' if i else ""
    s = f'<div class="box-sub">{_e(sub)}</div>' if sub else ""
    html_block(f'<div class="box-title">{ic}<span class="t">{_e(title)}</span></div>{s}')


panel_title = box_title


def chips(params: dict):
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
    html_block("".join(f'<span class="chip">{_e(k)} <b>{_e(fmt(v))}</b></span>' for k, v in params.items()))


def result_card(crop: str, name: str, p: float, close: bool, n_in: int, group: str,
                top: list[tuple[str, float]], nice):
    lbl = "Close call · slightly more like" if close else "Best match for this field"
    fit_badge = (f'<span class="badge ok">✓ all 7 values in range</span>' if n_in == 7
                 else f'<span class="badge warn">{n_in} of 7 values in range</span>')
    conf = (f'<span class="badge warn">⚖️ close call</span>' if close
            else f'<span class="badge ok">✓ confident</span>')
    ring_c = "var(--sun)" if close else "var(--leaf)"
    why = (f"All seven of your values sit inside the range recorded for {_e(name.lower())}." if n_in == 7 else
           f"{n_in} of your seven values sit inside the range recorded for {_e(name.lower())}; "
           f"it still fits better overall than any other crop.")
    rows = "".join(f'<div class="alt"><span class="e">{icon(c)}</span><span class="nm">{_e(nice(c))}</span>'
                   f'<span class="bar"><span style="width:{max(q * 100, 1.5):.1f}%"></span></span>'
                   f'<span class="pc">{q * 100:.0f}%</span></div>' for c, q in top)
    html_block(
        f'<div class="result-card"><div class="result-top{" close" if close else ""}">'
        f'<div class="emoji">{icon(crop)}</div>'
        f'<div><div class="lbl">{lbl}</div><div class="crop">{_e(name)}</div>'
        f'<div class="badges">{conf}{fit_badge}<span class="badge">{_e(group)}</span></div></div>'
        f'<div class="ring" style="--p:{p * 100:.1f};--c:{ring_c}"><div><div><b>{p * 100:.0f}%</b>'
        f'<small>sure</small></div></div></div></div>'
        f'<div class="result-body"><p class="why">{why}</p><div class="alts-h">Top three matches</div><div class="alts">{rows}</div></div></div>')


def steps(items: list[tuple[str, str]]):
    li = "".join(f'<li><span class="t">{t}</span><span class="d">{_e(d)}</span></li>' for t, d in items)
    html_block(f'<ol class="flow">{li}</ol>')


def limits(items: list[tuple[str, str, str]]):
    cells = "".join(f'<div class="limit"><span class="i">{i}</span><div><b>{_e(h)}</b><span>{_e(b)}</span></div></div>'
                    for i, h, b in items)
    html_block(f'<div class="limits">{cells}</div>')


def footer(author: str, github: str, dataset: str):
    html_block(f'<div class="foot"><span>🌱 AgroPredict · built by {_e(author)} with scikit-learn & Streamlit</span>'
               f'<span><a href="{github}" target="_blank" rel="noopener">GitHub</a>'
               f'<a href="{dataset}" target="_blank" rel="noopener">Dataset</a></span></div>')
