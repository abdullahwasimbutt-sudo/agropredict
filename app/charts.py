"""All Plotly figures share one template, so every chart matches the app."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src.config import FEATURES, LABELS

TEXT, TEXT_SOFT, MUTED, RULE, GRID = "#18261D", "#46554A", "#758277", "#D3D9C8", "#EEF1E8"
SURFACE = "#FFFFFF"
SHOOT, WHEAT, SKY, CLAY = "#2E7D4F", "#E09B2D", "#3B82B0", "#D4664A"
FONT = "Instrument Sans, system-ui, sans-serif"
NOBAR = {"displayModeBar": False}

# One colour per input, used everywhere the input appears.
FEATURE_COLORS = {"nitrogen": "#4F9A5E", "phosphorus": WHEAT, "potassium": "#8B6BC2", "temperature": CLAY,
                  "humidity": SKY, "ph": "#B39A5B", "rainfall": "#2F6FA3"}
GROUP_COLORS = {"Cereals": WHEAT, "Pulses": CLAY, "Fruit": SHOOT, "Plantation and fibre": SKY}

pio.templates["field"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=TEXT, size=13),
    title=dict(font=dict(family="Fraunces, Georgia, serif", size=17, color=TEXT), x=0, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor=GRID, zerolinecolor=RULE, linecolor=RULE, tickcolor=RULE, automargin=True,
               title=dict(standoff=10)),
    yaxis=dict(gridcolor=GRID, zerolinecolor=RULE, linecolor=RULE, tickcolor=RULE, automargin=True,
               title=dict(standoff=10)),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor=RULE, font=dict(color=TEXT, family=FONT)),
    margin=dict(l=10, r=10, t=44, b=10),
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left", bgcolor="rgba(0,0,0,0)"),
))
pio.templates.default = "field"


def _unit(f):
    name, unit = LABELS[f]
    return name, (f" {unit}" if unit else "")


def range_explorer(profiles: pd.DataFrame, feature: str, nice) -> go.Figure:
    """Every crop's training range for one input: thin bar = min-max, thick = middle half."""
    p = profiles.sort_values(f"{feature}__50%")
    name, u = _unit(feature)
    col = FEATURE_COLORS[feature]
    y = [nice(c) for c in p.index]
    fig = go.Figure()
    fig.add_bar(y=y, x=p[f"{feature}__max"] - p[f"{feature}__min"], base=p[f"{feature}__min"], orientation="h",
                marker_color=col, opacity=.28, width=.62, hoverinfo="skip", showlegend=False)
    fig.add_bar(y=y, x=p[f"{feature}__75%"] - p[f"{feature}__25%"], base=p[f"{feature}__25%"], orientation="h",
                marker_color=col, width=.62, showlegend=False,
                customdata=np.stack([p[f"{feature}__min"], p[f"{feature}__50%"], p[f"{feature}__max"]], axis=1),
                hovertemplate="<b>%{y}</b><br>range %{customdata[0]:.1f} to %{customdata[2]:.1f}" + u +
                              "<br>median %{customdata[1]:.1f}" + u + "<extra></extra>")
    fig.update_layout(barmode="overlay", height=620, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(title=f"{name[:1].lower() + name[1:]}{(' (' + u.strip() + ')') if u else ''}")
    fig.update_yaxes(showgrid=False)
    return fig


def clusters(train: pd.DataFrame, group_of: dict, nice) -> go.Figure:
    fig = go.Figure()
    for g, col in GROUP_COLORS.items():
        d = train[train.crop.map(group_of) == g]
        fig.add_scattergl(x=d.humidity, y=d.rainfall, mode="markers", name=g,
                          marker=dict(size=6, color=col, opacity=.75, line=dict(width=0)),
                          text=[nice(c) for c in d.crop],
                          hovertemplate="<b>%{text}</b><br>humidity %{x:.0f}%<br>rainfall %{y:.0f} mm<extra></extra>")
    fig.update_xaxes(title="humidity (%)")
    fig.update_yaxes(title="rainfall (mm)")
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=30, b=10))
    return fig


def fit_chart(inputs: dict, prof: dict, crop_name: str) -> go.Figure:
    """Where each of your values sits inside the recommended crop's training range."""
    rows = []
    for f in FEATURES:
        p = prof[f]
        span = max(p["max"] - p["min"], 1e-9)
        lo, hi = p["min"] - 0.6 * span, p["max"] + 0.6 * span   # show some ground either side
        rows.append((f, p, lo, hi))
    fig = go.Figure()
    labels = [LABELS[f][0] for f, *_ in rows]
    # Normalise each row to 0..1 over its own window so all seven share one axis.
    def nx(v, lo, hi):
        return (v - lo) / (hi - lo)
    fig.add_bar(y=labels, x=[nx(p["max"], lo, hi) - nx(p["min"], lo, hi) for f, p, lo, hi in rows],
                base=[nx(p["min"], lo, hi) for f, p, lo, hi in rows], orientation="h", width=.5,
                marker_color=[FEATURE_COLORS[f] for f, *_ in rows], opacity=.22, hoverinfo="skip", showlegend=False)
    fig.add_bar(y=labels, x=[nx(p["q75"], lo, hi) - nx(p["q25"], lo, hi) for f, p, lo, hi in rows],
                base=[nx(p["q25"], lo, hi) for f, p, lo, hi in rows], orientation="h", width=.5,
                marker_color=[FEATURE_COLORS[f] for f, *_ in rows], opacity=.75, hoverinfo="skip", showlegend=False)
    inside = [p["min"] <= inputs[f] <= p["max"] for f, p, lo, hi in rows]
    xs = [min(max(nx(inputs[f], lo, hi), 0.0), 1.0) for f, p, lo, hi in rows]
    hover = [f"<b>{LABELS[f][0]}</b><br>yours: {inputs[f]:g}{_unit(f)[1]}<br>{crop_name}: "
             f"{p['min']:g} to {p['max']:g}{_unit(f)[1]}" for f, p, lo, hi in rows]
    fig.add_scatter(y=labels, x=xs, mode="markers", showlegend=False, hovertext=hover, hoverinfo="text",
                    marker=dict(size=15, symbol="diamond", color=[TEXT if i else WHEAT for i in inside],
                                line=dict(color="#FFFFFF", width=2)))
    fig.update_layout(barmode="overlay", height=340, margin=dict(l=120, r=20, t=10, b=10), bargap=0.45)
    fig.update_xaxes(range=[-0.02, 1.02], showticklabels=False, showgrid=False, zeroline=False, automargin=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=False, ticklabelstandoff=10)
    return fig


def compare(profA: dict, profB: dict, a: str, b: str) -> go.Figure:
    """Two crops' ranges for every input, each row scaled to its own window."""
    fig = go.Figure()
    labels = [LABELS[f][0] for f in FEATURES]
    for prof, name, col, off in [(profA, a, SHOOT, -0.17), (profB, b, WHEAT, 0.17)]:
        base, width, hov = [], [], []
        for f in FEATURES:
            lo = min(profA[f]["min"], profB[f]["min"]); hi = max(profA[f]["max"], profB[f]["max"])
            span = max(hi - lo, 1e-9); lo -= .1 * span; hi += .1 * span
            base.append((prof[f]["min"] - lo) / (hi - lo)); width.append((prof[f]["max"] - prof[f]["min"]) / (hi - lo))
            hov.append(f"<b>{name}</b> {LABELS[f][0][:1].lower() + LABELS[f][0][1:]}: {prof[f]['min']:g} to {prof[f]['max']:g}{_unit(f)[1]}")
        fig.add_bar(y=[i + off for i in range(len(FEATURES))], x=width, base=base, orientation="h", width=.3,
                    marker_color=col, name=name, hovertext=hov, hoverinfo="text")
    fig.update_layout(barmode="overlay", height=400, margin=dict(l=10, r=10, t=36, b=10))
    fig.update_yaxes(tickvals=list(range(len(FEATURES))), ticktext=labels, autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False)
    return fig


def model_bars(comp: pd.DataFrame, nice_model) -> go.Figure:
    c = comp[comp.kind == "tuned"].sort_values("cv_f1_mean")
    fig = go.Figure(go.Bar(
        x=c.cv_f1_mean, y=[nice_model(m) for m in c.model], orientation="h",
        marker_color=[SHOOT if s else "#C3CFBE" for s in c.selected],
        error_x=dict(type="data", array=c.cv_f1_std, color=TEXT_SOFT, thickness=1.2, width=4),
        hovertemplate="%{y}<br>macro F1 <b>%{x:.4f}</b><extra></extra>"))
    fig.update_xaxes(range=[0.94, 1.0], title="cross-validated macro F1 (lines: ±1 std)", tickformat=".2f")
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def confusion(cm: pd.DataFrame, nice) -> go.Figure:
    names = [nice(c) for c in cm.index]
    z = cm.values.astype(float)
    off = np.where(np.eye(len(z), dtype=bool), np.nan, np.where(z > 0, z, np.nan))
    diag = np.where(np.eye(len(z), dtype=bool), z, np.nan)
    fig = go.Figure()
    fig.add_heatmap(z=diag, x=names, y=names, colorscale=[[0, SHOOT], [1, SHOOT]], showscale=False,
                    xgap=2, ygap=2, hovertemplate="actual %{y}<br>predicted %{x}<br><b>%{z:.0f}</b><extra></extra>")
    fig.add_heatmap(z=off, x=names, y=names, colorscale=[[0, WHEAT], [1, CLAY]], showscale=False, xgap=2, ygap=2,
                    hovertemplate="actual %{y}<br>predicted %{x}<br><b>%{z:.0f} wrong</b><extra></extra>")
    fig.add_heatmap(z=np.where(z == 0, 0, np.nan), x=names, y=names, colorscale=[[0, "#F3F5EF"], [1, "#F3F5EF"]],
                    showscale=False, xgap=2, ygap=2, hoverinfo="skip")
    for i in range(len(z)):
        for j in range(len(z)):
            if z[i, j] > 0:
                fig.add_annotation(x=names[j], y=names[i], text=f"{int(z[i, j])}", showarrow=False,
                                   font=dict(size=10, color="#FFFFFF" if i == j else "#3A2A06"))
    n = len(names)
    fig.update_yaxes(range=[n - .5, -.5], title="actual crop", showgrid=False)
    fig.update_xaxes(range=[-.5, n - .5], title="predicted crop", tickangle=-45, showgrid=False)
    fig.update_layout(height=640, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def importance(imp: pd.DataFrame) -> go.Figure:
    i = imp.sort_values("importance_mean")
    fig = go.Figure(go.Bar(
        x=i.importance_mean, y=[LABELS[f][0] for f in i.feature], orientation="h",
        marker_color=[FEATURE_COLORS[f] for f in i.feature],
        error_x=dict(type="data", array=i.importance_std, color=TEXT_SOFT, width=3),
        hovertemplate="%{y}: macro F1 drops by %{x:.3f} when scrambled<extra></extra>"))
    fig.update_xaxes(title="drop in test macro F1 when this input is scrambled")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    return fig
