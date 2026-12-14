"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import plotly.graph_objects as go

import gwa_constants as C
from gwa_verteilung import pgf


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_treppe(pmf, kette, q):
    """f(s) gegen die Diagonale; die Treppe s₀ = 0, s_{k+1} = f(s_k) läuft von links auf den kleinsten Schnittpunkt q zu."""
    xs = [i / 200 for i in range(201)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[pgf(pmf, s) for s in xs], mode="lines", name="f(s)", line=dict(color=C.COLOR_MAIN, width=3), hovertemplate="s = %{x:.3f}: f(s) = %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Diagonale y = s", line=dict(color=C.COLOR_OTHER, width=2, dash="dot"), hoverinfo="skip"))
    tx, ty = [kette[0]], [kette[0]]
    for a, b in zip(kette, kette[1:]):
        tx += [a, b]
        ty += [b, b]
    fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", name="Iteration s₀ = 0, s₁ = f(s₀), …", line=dict(color=C.COLOR_ACCENT, width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[q], y=[q], mode="markers+text", text=[f"q = {q:.4f}".replace(".", ",")], textposition="top left", name="q", marker=dict(color=C.COLOR_BAD, size=11), hoverinfo="skip"))
    fig.update_xaxes(title_text="s", range=[0, 1])
    fig.update_yaxes(title_text="f(s)", range=[0, 1.02])
    return _base(fig)


def build_aussterben_kurve(ks, exakt, sim, q):
    """Anteil der bis Generation k ausgestorbenen Prozesse: exakt f^k(0) gegen Simulation; waagerecht q (bei q = 1: 1)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(ks), y=list(exakt), mode="lines", name="exakt f^k(0)", line=dict(color=C.COLOR_MAIN, width=3), hovertemplate="k = %{x}: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(ks), y=list(sim), mode="markers", name="Simulation", marker=dict(color=C.COLOR_ACCENT, size=5), hovertemplate="k = %{x}: %{y:.4f}<extra></extra>"))
    fig.add_hline(y=q, line=dict(color=C.COLOR_BAD, dash="dash"), annotation_text=f"q = {q:.4f}".replace(".", ","), annotation_position="bottom right")
    fig.update_xaxes(title_text="Generation k")
    fig.update_yaxes(title_text="P(ausgestorben bis Generation k)", range=[0, 1.02])
    return _base(fig)


def build_mittel(zeilen):
    """q je Verteilung (Experiment 2); Familien ohne Wert (Binomial(2) bei m > 2) fehlen."""
    z = [r for r in zeilen if r["q"] is not None]
    farben = [C.COLOR_MAIN if r["gleiches_mittel"] else C.COLOR_ACCENT for r in z]
    fig = go.Figure(go.Bar(y=[r["name"] for r in z][::-1], x=[r["q"] for r in z][::-1], orientation="h", marker_color=farben[::-1],
                           text=[f"{r['q']:.3f}".replace(".", ",") for r in z][::-1], textposition="outside",
                           hovertemplate="%{y}: q = %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Aussterbewahrscheinlichkeit q", range=[0, 1.12])
    return _base(fig, height=max(260, 60 * len(z)))


def build_kritisch(ks, exakt, sim, naeherung):
    """Anteil, der noch lebt, doppelt logarithmisch: exakt 1 − f^k(0), Simulation, 2/(σ² k)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(ks), y=list(exakt), mode="lines", name="exakt 1 − f^k(0)", line=dict(color=C.COLOR_MAIN, width=3)))
    fig.add_trace(go.Scatter(x=list(ks), y=[v if v > 0 else None for v in sim], mode="markers", name="Simulation", marker=dict(color=C.COLOR_ACCENT, size=4)))
    fig.add_trace(go.Scatter(x=list(ks), y=list(naeherung), mode="lines", name="2/(σ² k)", line=dict(color=C.COLOR_OTHER, width=2, dash="dot")))
    fig.update_xaxes(title_text="Generation k", type="log")
    fig.update_yaxes(title_text="Anteil, der noch lebt", type="log")
    return _base(fig)


def build_hoehe_histogramm(hoehen, mittel):
    fig = go.Figure(go.Histogram(x=list(hoehen), marker_color=C.COLOR_MAIN, hovertemplate="Höhe %{x}: %{y} Bäume<extra></extra>"))
    fig.add_vline(x=mittel, line=dict(color=C.COLOR_ACCENT, dash="dash"), annotation_text="Mittel", annotation_position="top")
    fig.update_xaxes(title_text="Höhe (Kanten des längsten Wegs von der Wurzel)")
    fig.update_yaxes(title_text="Zahl der Bäume")
    return _base(fig, height=300)


def build_hoehe_raster(zeilen, live=None):
    """Mittlere Höhe gegen n, doppelt logarithmisch, drei Regeln; `live` = (Modell, n, Höhe) hebt die Messung der App hervor."""
    fig = go.Figure()
    for modell in ("gleichverteilt", "rekursiv", "bevorzugt"):
        z = sorted((r for r in zeilen if r["modell"] == modell), key=lambda r: r["n"])
        fig.add_trace(go.Scatter(x=[r["n"] for r in z], y=[r["hoehe"] for r in z], mode="lines+markers", name=modell, line=dict(color=C.MODELL_FARBEN[modell], width=3),
                                 error_y=dict(type="data", array=[r["hoehe_se"] for r in z], visible=True),
                                 hovertemplate="n = %{x}: Höhe %{y:.1f}<extra>" + modell + "</extra>"))
    if live is not None:
        fig.add_trace(go.Scatter(x=[live[1]], y=[live[2]], mode="markers", name="Ihre Messung", marker=dict(symbol="star", size=14, color=C.COLOR_BAD), hoverinfo="skip"))
    fig.update_xaxes(title_text="Knoten n", type="log")
    fig.update_yaxes(title_text="mittlere Höhe", type="log")
    return _base(fig)


def layout_baum(eltern):
    """Positionen (x, y) eines Baums mit Eltern-Array (Wurzel: -1): y = −Tiefe, x = Blattreihenfolge (Mittel der Kinder bei inneren Knoten)."""
    n = len(eltern)
    kinder = [[] for _ in range(n)]
    wurzel = 0
    for i, p in enumerate(eltern):
        if p >= 0:
            kinder[p].append(i)
        else:
            wurzel = i
    x = [0.0] * n
    y = [0] * n
    zaehler = [0]
    stapel = [(wurzel, 0, False)]
    while stapel:
        v, d, fertig = stapel.pop()
        if fertig:
            x[v] = sum(x[c] for c in kinder[v]) / len(kinder[v])
            continue
        y[v] = -d
        if not kinder[v]:
            x[v] = float(zaehler[0])
            zaehler[0] += 1
            continue
        stapel.append((v, d, True))
        for c in reversed(kinder[v]):
            stapel.append((c, d + 1, False))
    return x, y, kinder


def build_baum(eltern, tiefen):
    """Ein gezogener Baum mit n <= 60 Knoten; Wurzel orange, Blätter grau, Tiefe nach unten."""
    x, y, kinder = layout_baum(list(eltern))
    kx, ky = [], []
    for i, p in enumerate(eltern):
        if p >= 0:
            kx += [x[p], x[i], None]
            ky += [y[p], y[i], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=kx, y=ky, mode="lines", line=dict(color=C.COLOR_OTHER, width=1.5), hoverinfo="skip", showlegend=False))
    farben = [C.COLOR_ACCENT if p < 0 else (C.COLOR_OTHER if not kinder[i] else C.COLOR_MAIN) for i, p in enumerate(eltern)]
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=10, color=farben, line=dict(width=1, color="white")), showlegend=False,
                             text=[f"Knoten {i}, Tiefe {t}" for i, t in enumerate(tiefen)], hovertemplate="%{text}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(title_text="Tiefe (negativ)", showticklabels=False, zeroline=False)
    return _base(fig, height=320)


def build_klein(verteilungen):
    """Höhenverteilungen kleiner Bäume (exakt): {Name: {Höhe: Fraction}} als gruppierte Balken."""
    hs = sorted({h for d in verteilungen.values() for h in d})
    fig = go.Figure()
    farben = [C.COLOR_MAIN, C.COLOR_ACCENT, C.COLOR_LINE]
    for (name, d), farbe in zip(verteilungen.items(), farben):
        fig.add_trace(go.Bar(x=[str(h) for h in hs], y=[float(d.get(h, 0)) for h in hs], name=name, marker_color=farbe, hovertemplate="Höhe %{x}: %{y:.4f}<extra>" + name + "</extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Höhe", type="category")
    fig.update_yaxes(title_text="Wahrscheinlichkeit")
    return _base(fig, height=300)


def build_gesamt(ns, tail, sim_ns=None, sim_anteil=None):
    """P(N >= n) doppelt logarithmisch: exakt (Borel) und, wo vorhanden, die eingefrorene Simulation."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(ns), y=[t if t > 0 else None for t in tail], mode="lines+markers", name="exakt (Borel-Verteilung)", line=dict(color=C.COLOR_MAIN, width=3)))
    if sim_ns:
        fig.add_trace(go.Scatter(x=list(sim_ns), y=[a if a > 0 else None for a in sim_anteil], mode="markers", name="Simulation (eingefroren)", marker=dict(color=C.COLOR_ACCENT, size=9, symbol="x")))
    fig.update_xaxes(title_text="Gesamtgröße n", type="log")
    fig.update_yaxes(title_text="P(N ≥ n)", type="log")
    return _base(fig)
