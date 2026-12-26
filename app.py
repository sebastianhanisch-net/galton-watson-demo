"""Galton–Watson: Stirbt die Familie aus, wie hoch wird der Zufallsbaum? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Verzweigungsprozess (Galton–Watson-Prozess) lässt jedes Individuum unabhängig Kinder bekommen. Die Demo rechnet die Aussterbewahrscheinlichkeit aus der erzeugenden Funktion,
prüft sie an einer Simulation, zeigt, dass das Mittel allein nicht reicht und dass die Simulation im kritischen Fall nur „bis Generation G“ misst, und vergleicht die Höhe von
Zufallsbäumen nach drei Erzeugungsregeln (gleichverteilt beschriftet, rekursiv, bevorzugte Anlagerung).

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)  # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import gwa_constants as C
import gwa_evaluation as EV
import gwa_messung as M
import gwa_tabellen as T
import gwa_verteilung as VT
import gwa_visualization as V
from gwa_baeume import MODELLE
from gwa_fixpunkt import fixpunkt
from gwa_layout import dunkles_design, kopf_css
from gwa_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from gwa_verteilung import FAMILIEN

modul_frisch.aktualisieren(__file__)  # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Galton–Watson – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _aussterben(settings):
    return EV.analyse_aussterben(settings)


@st.cache_data(show_spinner=False)
def _mittel(m2, k2):
    return EV.zeilen_mittel(m2, k2)


@st.cache_data(show_spinner=False)
def _kritisch(settings):
    return EV.analyse_kritisch(settings)


@st.cache_data(show_spinner=False)
def _hoehe(settings):
    return EV.analyse_hoehe(settings)


@st.cache_data(show_spinner=False)
def _klein(settings):
    return EV.analyse_klein(settings)


@st.cache_data(show_spinner=False)
def _gesamt(settings):
    return EV.analyse_gesamt(settings)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in gwa_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌳 Galton–Watson: Stirbt die Familie aus, wie hoch wird der Zufallsbaum?")
st.markdown(
    """
In einem **Verzweigungsprozess** (englisch Galton–Watson process) bekommt jedes Individuum unabhängig voneinander eine zufällige Zahl von Kindern; die Kinderzahlen haben alle dieselbe Verteilung.
Die **Aussterbewahrscheinlichkeit q** ist die kleinste Lösung von f(s) = s, wobei f die erzeugende Funktion der Kinderzahl ist. Ein **Zufallsbaum** hat dagegen erst einen Inhalt, wenn die Erzeugungsregel dabei steht:
gleichverteilt beschriftet, rekursiv oder bevorzugte Anlagerung. Gezählt wird mit **Wurzel**, und die Knoten sind **beschriftet** (haben Namen); unbeschriftete Bäume kommen hier nicht vor.

Anwendungsbeispiel: Eine Familie mit erfundenen Zahlen, in der jedes Mitglied Kinder bekommt oder nicht. Stirbt der Familienname aus, und wie weit kann ein Stammbaum aus Zufallsregeln in die Tiefe wachsen?
Alle Daten sind erfunden, die Demo gibt keine Beratung.

Eine Kurzfassung ohne Formeln öffnet „💬 In einfachen Worten“. Weiter unten: fünf weitere Abschnitte (**🔬 Experiment 2 bis 6**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/galton-watson-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die Demo zeigt einen **Verzweigungsprozess**: Jede Person bekommt unabhängig von den anderen null, ein oder mehrere Kinder, und für alle gilt dieselbe Verteilung. Gefragt ist, ob der Familienname irgendwann ausstirbt. Das Mittel der Kinderzahl allein entscheidet das nicht: Bei gleichem Mittel hängt die **Aussterbewahrscheinlichkeit** davon ab, wie sich die Kinderzahlen verteilen.

Hat jede Person im Mittel genau ein Kind, stirbt der Name nach der Lehrbuchaussage aus (außer wenn jede Person sicher genau ein Kind bekommt), aber sehr langsam. Eine Simulation bis zu einer festen Generation sieht davon nur den Teil, der bis dahin schon ausgestorben ist.

Im zweiten Teil geht es um die **Höhe** eines Zufallsbaums. Ein Zufallsbaum hat erst eine Höhe, wenn die Regel dabeisteht, nach der er wächst; die Demo vergleicht drei Regeln.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/galton-watson-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.info("**Kernbotschaft.** " + EV.kernbotschaft())

with st.expander("So funktioniert der Verzweigungsprozess", expanded=True):
    st.markdown(
        """
1. **Ablauf:** Generation 0 hat ein Individuum. Jedes Individuum einer Generation bekommt unabhängig k Kinder mit Wahrscheinlichkeit pₖ; die Kinder aller Individuen bilden die nächste Generation.
2. **Aussterben:** Die Generation g ist leer mit Wahrscheinlichkeit f^g(0) (f angewandt g-mal auf 0). Diese Folge steigt gegen q, die kleinste Lösung von f(s) = s (die Treppe im Bild unten).
   Ist das Mittel m ≤ 1, dann ist q = 1; ist m > 1, ist q < 1 – das Mittel legt aber nicht fest, wie groß q ist.
3. **Simulation:** Ein Prozess gilt als ausgestorben, wenn eine Generation leer ist, als überlebt, wenn eine Generation die Größe C erreicht (C so groß, dass ein späteres Aussterben höchstens eine Wahrscheinlichkeit von 0,000001 hat),
   und als unentschieden, wenn bis zur Generationsgrenze G keins von beidem eintrat. Unentschiedene werden gezählt und gezeigt.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**1 · Aussterben: Fixpunkt gegen Simulation**")
    fam = st.selectbox("Familie der Kinderzahl", FAMILIEN, key="fam_select", help="Poisson, Binomial(3), Binomial(2), Geometrisch haben das eingestellte Mittel; „Eigene“ nimmt die fünf Gewichte darunter.")
    eigene = fam == FAMILIEN[4]
    m = st.slider("Mittel m der Kinderzahl", *bounds("m_slider"), key="m_slider", step=C.M_STEP, disabled=eigene,
                  help="Bei „Eigene“ ergibt sich das Mittel aus den Gewichten. Binomial(2) hat höchstens das Mittel 2, Binomial(3) höchstens 3.")
    st.caption("Eigene Verteilung (Gewichte in %, werden auf 100 % normiert):" if eigene else "Eigene Verteilung (nur bei „Eigene“ einstellbar):")
    wcols = st.columns(5)
    gewichte = []
    for i, col in enumerate(wcols):
        gewichte.append(col.number_input(f"{i} Kind" + ("er" if i != 1 else ""), *bounds(f"w{i}_input"), key=f"w{i}_input", step=1, disabled=not eigene, help="Gewicht für diese Kinderzahl in Prozent."))
    runs = st.slider("Läufe R (auch Experiment 3)", *bounds("runs_slider"), key="runs_slider", step=C.R_STEP, help="So viele Prozesse werden gleichzeitig simuliert.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt alle Stichproben der Abschnitte 1, 3 und 4.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)
    st.markdown("**2 · Der Mittelwert reicht nicht**")
    m2 = st.slider("Mittel m", *bounds("m2_slider"), key="m2_slider", step=C.M2_STEP, help="Vier Familien mit diesem Mittel (exakt, ohne Simulation).")
    k2 = st.slider("K bei „0 oder K Kinder“", *bounds("k2_slider"), key="k2_slider", help="Zweipunkt-Verteilung: 0 oder K Kinder, je mit Wahrscheinlichkeit 1/2.")
    st.markdown("**3 · Der kritische Fall**")
    dist3 = st.selectbox("Verteilung mit Mittel 1", C.KRITISCH_VERTEILUNGEN, key="dist3_select", help="Alle drei haben Mittel 1 und q = 1; sie unterscheiden sich in der Varianz σ².")
    g3 = st.selectbox("Generationsgrenze G", C.G3_WERTE, key="g3_select", help="Bis zu dieser Generation läuft die Simulation.")
    st.markdown("**4 · Höhe von Zufallsbäumen**")
    modell = st.selectbox("Erzeugungsregel", MODELLE, key="modell_select",
                          help="gleichverteilt: alle beschrifteten Bäume gleich wahrscheinlich (Prüfer-Code); rekursiv: jeder neue Knoten hängt an einen gleichverteilt gewählten früheren; bevorzugt: Wahrscheinlichkeit proportional zum Grad.")
    n_hoehe = st.selectbox("Knoten n", C.N_HOEHE_WERTE, key="n_hoehe_select", format_func=EV.ganz, help="Gleichverteilt live bis 100.000 Knoten.")
    reps = st.slider("Bäume", *bounds("reps_slider"), key="reps_slider", step=C.REPS_STEP, help="Gewünschte Zahl der Wiederholungen; bei großem n begrenzt das Zeitbudget sie (Hinweis in Experiment 4).")
    st.markdown("**5 · Kleine Bäume (exakt)**")
    n5 = st.slider("Knoten n", *bounds("n5_slider"), key="n5_slider", help="Aufzählung aller Bäume (n ≤ 7).")
    st.markdown("**6 · Gesamtgröße**")
    mu6 = st.slider("Mittel μ (Poisson)", *bounds("mu6_slider"), key="mu6_slider", step=C.MU6_STEP, help="Gesamtgröße eines Poisson(μ)-Prozesses; exakt über die Borel-Verteilung.")

sync_query_params({"fam_select": fam, "m_slider": float(m), "w0_input": int(gewichte[0]), "w1_input": int(gewichte[1]), "w2_input": int(gewichte[2]), "w3_input": int(gewichte[3]),
                   "w4_input": int(gewichte[4]), "runs_slider": int(runs), "seed_input": int(seed), "m2_slider": float(m2), "k2_slider": int(k2), "dist3_select": dist3,
                   "g3_select": int(g3), "modell_select": modell, "n_hoehe_select": int(n_hoehe), "reps_slider": int(reps), "n5_slider": int(n5), "mu6_slider": float(mu6)})

settings = EV.Settings(fam, round(float(m), 4), tuple(int(g) for g in gewichte), int(runs), int(seed), round(float(m2), 4), int(k2), dist3, int(g3), modell, int(n_hoehe), int(reps), int(n5),
                       round(float(mu6), 4))

# ====================================================================================================================== 1 Fixpunkt gegen Simulation

st.markdown("## 🎯 Ergebnis: Aussterbewahrscheinlichkeit q, gerechnet und simuliert")
with st.spinner(f"Simuliere {EV.ganz(settings.R)} Prozesse (bei Mittel nahe 1 dauert es einige Sekunden) …"):
    a = _aussterben(settings)
if not a.ok:
    st.warning(a.fehler)
else:
    if a.hinweis:
        st.info(a.hinweis)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mittel m der Kinderzahl", EV.dz(a.m, 3), delta=f"σ² = {EV.dz(a.varianz, 3)}", delta_color="off")
    c2.metric("q aus der Iteration", EV.dz(a.q, 4), delta="Fixpunkt" if a.schritte is None else f"{EV.ganz(a.schritte)} Schritte", delta_color="off")
    c3.metric("Simulation: ausgestorben", f"{EV.dz(a.ausgestorben / a.R, 4)}", delta=f"{EV.ganz(a.ausgestorben)} von {EV.ganz(a.R)} bis Generation {a.G}", delta_color="off")
    c4.metric("Überlebt / unentschieden", f"{EV.ganz(a.ueberlebt)} / {EV.ganz(a.unentschieden)}", delta="C = " + ("–" if a.C is None else EV.ganz(a.C)), delta_color="off")
    g1, g2 = st.columns(2)
    g1.plotly_chart(V.build_treppe(a.pmf, a.kette, a.q), width="stretch", key="treppe")
    g2.plotly_chart(V.build_aussterben_kurve(a.ks, a.exakt_k, a.sim_k, a.q), width="stretch", key="kurve")
    st.caption("Links: erzeugende Funktion f(s) gegen die Diagonale; die Treppe s₀ = 0, s_{k+1} = f(s_k) steigt auf den kleinsten Schnittpunkt q. Rechts: der exakte Wert f^k(0) gegen den Anteil der Simulation, "
               f"der bis Generation k ausgestorben ist (gezeigt bis Generation {a.ks[-1]}). Verteilung: {a.name}.")

st.markdown("## ❓ Kernfrage: Stimmt die Simulation mit dem Fixpunkt überein?")
if a.ok:
    kind, text = EV.verdict_aussterben(a)
    getattr(st, kind)(text)
    st.caption("Standardfehler SE = √(q(1−q)/R) mit dem wahren q; z = (Simulation − q)/SE. „Ausgestorben“ heißt: eine Generation war leer, bevor C oder G erreicht wurde. Die Prüfung auf Aussterben kommt vor der Prüfung auf C.")

st.markdown("---")

# ====================================================================================================================== 2 Mittelwert reicht nicht

st.subheader("🔬 Experiment 2: Der Mittelwert reicht nicht")
st.caption("Exakt aus der Iteration, ohne Simulation. Blau: Verteilungen mit demselben Mittel m (Regler 2); orange: Gegenbeispiele mit anderem Mittel. Zählweise: ein Typ, Wurzel mit einem Individuum.")
zeilen2 = _mittel(settings.m2, settings.k2)
st.plotly_chart(V.build_mittel(zeilen2), width="stretch", key="mittel")
st.dataframe(
    [{"Verteilung": z["name"], "Mittel": "–" if z["mittel"] is None else EV.dz(z["mittel"], 2), "Varianz σ²": "–" if z["varianz"] is None else EV.dz(z["varianz"], 3),
      "q": "– (Binomial(2) hat höchstens Mittel 2)" if z["q"] is None else EV.dz(z["q"], 4)} for z in zeilen2],
    hide_index=True, width="stretch",
)
kind, text = EV.verdict_mittel(zeilen2, settings.m2)
getattr(st, kind)(text)

st.markdown("---")

# ====================================================================================================================== 3 Kritischer Fall

st.subheader("🔬 Experiment 3: Der kritische Fall (benannte Falle)")
st.caption("Mittel genau 1: q = 1 ist ein Satz, aber der Prozess stirbt sehr langsam aus. Die Simulation bis Generation G misst nur den Anteil, der bis G ausgestorben ist. "
           "Gerechnet wird mit Läufen R und Zufalls-Seed der Seitenleiste.")
with st.spinner(f"Simuliere {EV.ganz(settings.R)} kritische Prozesse bis Generation {settings.g3} …"):
    kr = _kritisch(settings)
st.plotly_chart(V.build_kritisch(kr.ks, kr.exakt_leben, kr.sim_leben, kr.naeherung), width="stretch", key="kritisch")
kind, text = EV.verdict_kritisch(kr)
getattr(st, kind)(text)
q11 = fixpunkt(VT.poisson(1.1)).q
st.caption(f"Gegenfall: bei Mittel 1,1 (Poisson) ist q = {EV.dz(q11, 4)} < 1, dort misst die Simulation tatsächlich q (Experiment 1). Die Näherung 2/(σ² k) für den Anteil, der noch lebt, ist Kolmogorovs Abschätzung "
           "(Lyons und Peres, Satz 12.7 (i)); die Demo beweist sie nicht.")
st.markdown("**Eingefrorene Tabelle** (5 Wiederholungen mit je 20.000 Läufen, G = 1.000; `tools/gwa_make_tables.py`):")
st.dataframe(
    [{"Verteilung": z["name"], "σ²": EV.dz(z["varianz"], 2),
      **{f"bis k = {k}: Simulation / exakt": f"{EV.prozent(z[k]['sim'], 2)} / {EV.prozent(z[k]['exakt'], 2)}" for k in EV.KRITISCH_TABELLE_KS}}
     for z in EV.kritisch_tabelle()], hide_index=True, width="stretch",
)

st.markdown("---")

# ====================================================================================================================== 4 Höhe

st.subheader("🔬 Experiment 4: Wie hoch ist ein Zufallsbaum?")
st.caption("Ein „Zufallsbaum“ ohne Regel hat keine Höhe; hier drei Regeln. **gleichverteilt:** alle n^(n−2) beschrifteten Bäume gleich wahrscheinlich (Prüfer-Code, Wurzel ist der Knoten n−1, die Verteilung hängt nicht von der Wurzel ab). "
           "**rekursiv:** Knoten i hängt an einen gleichverteilt gewählten Knoten unter 0 bis i−1. **bevorzugt:** Knoten i hängt an Knoten j mit Wahrscheinlichkeit proportional zum Grad von j (linear, Start mit einer Kante). "
           "Höhe = Zahl der Kanten des längsten Wegs von der Wurzel.")
est = EV.hoehe_schaetzung_sekunden(settings.modell, settings.n_hoehe, settings.reps)
with st.spinner(f"Ziehe {EV.ganz(EV.hoehe_reps(settings.modell, settings.n_hoehe, settings.reps))} Bäume mit {EV.ganz(settings.n_hoehe)} Knoten (geschätzt {EV.dz(est, 1)} s) …"):
    h = _hoehe(settings)
raster = EV.raster_zeilen()
if not h.ok:
    st.warning(h.fehler)
else:
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Mittlere Höhe", EV.dz(h.kennzahl["hoehe"], 2), delta=f"SE {EV.dz(h.kennzahl['hoehe_se'], 2)}, {EV.ganz(h.reps)} Bäume", delta_color="off")
    h2.metric("Standardabweichung der Höhe", EV.dz(h.kennzahl["hoehe_sd"], 2), delta=f"kleinste {h.s['h_min']}, größte {h.s['h_max']}", delta_color="off")
    h3.metric("Mittlere Tiefe eines Knotens", EV.dz(h.kennzahl["tiefe"], 2), delta=f"SE {EV.dz(h.kennzahl['tiefe_se'], 2)}", delta_color="off")
    h4.metric("Blattanteil", EV.prozent(h.kennzahl["blattanteil"]), delta=f"SE {EV.prozent(h.kennzahl['blattanteil_se'], 2)}", delta_color="off")
    k1, k2c = st.columns(2)
    k1.plotly_chart(V.build_hoehe_histogramm(h.hoehen, h.kennzahl["hoehe"]), width="stretch", key="hoehe_hist")
    k2c.plotly_chart(V.build_hoehe_raster(raster, live=(h.modell, h.n, h.kennzahl["hoehe"])), width="stretch", key="hoehe_raster")
    if h.eltern:
        st.markdown("**Ein gezogener Baum** (Wurzel orange, Blätter grau):")
        st.plotly_chart(V.build_baum(h.eltern, h.tiefen), width="stretch", key="baum")
    kind, text = EV.verdict_hoehe(h)
    getattr(st, kind)(text)
kind, text = EV.verdict_hoehe_raster(raster)
getattr(st, kind)(text)
st.markdown("**Eingefrorene Tabelle** (`tools/gwa_make_tables.py`, je Zelle eigener Zufalls-Seed; SE = Standardfehler des Mittels):")


def _quotient(z):
    kon = EV.konstante(z["modell"], z["n"])
    return "–" if kon is None else f"{EV.dz(z['hoehe'] / kon[1], 3)} (Höhe ÷ {kon[0]})"


st.dataframe(
    [{"Regel": z["modell"], "n": EV.ganz(z["n"]), "Bäume": EV.ganz(z["reps"]), "Höhe (SE)": EV.mit_se(z["hoehe"], z["hoehe_se"]), "Standardabweichung": EV.dz(z["hoehe_sd"], 2),
      "mittlere Tiefe": EV.dz(z["tiefe"], 2), "Blattanteil": EV.dz(z["blattanteil"], 4), "Quotient zur Literaturkonstante": _quotient(z)} for z in raster],
    hide_index=True, width="stretch",
)
st.caption("Der Quotient steht nur bei der Regel, zu der die Konstante gehört (√(2πn) für gleichverteilt, e·ln n für rekursiv; beide aus der Literatur: Rényi und Szekeres bzw. Pittel, Quellen im 📐-Abschnitt); er ist keine Messung der Konstante. "
           "Bei rekursiv steigt er mit n; bei gleichverteilt steigt nur der exakte Wert, die Stichproben-Quotienten schwanken im Rahmen ihrer Standardfehler; wo er endet, misst die Demo nicht. Für die bevorzugte Anlagerung zeigt die Demo nur Höhe, mittlere Tiefe und Blattanteil, keine Gradverteilung.")

st.markdown("---")

# ====================================================================================================================== 5 Kleine Bäume

st.subheader("🔬 Experiment 5: Kleine Bäume, ganz genau")
st.caption("Alle Bäume werden aufgezählt: gleichverteilt = alle n^(n−2) beschrifteten Bäume über alle Prüfer-Codes (Wurzel = Knoten n−1); rekursiv = alle (n−1)! Elternvektoren; "
           "Verzweigungsbaum = alle ebenen Bäume mit n Knoten, gewichtet mit 1/∏kᵢ! (Poisson(1), bedingt auf genau n Knoten). Brüche, keine Gleitkommazahlen. Der zweite Weg zur gleichverteilten Höhe (alle Elternfunktionen ohne Kreis) läuft in den Tests.")
kl = _klein(settings)
hs = sorted(set(kl.gleich) | set(kl.rekursiv) | set(kl.poisson1))
st.dataframe(
    [{"Höhe": h_, "gleichverteilt (beschriftet)": EV.bruch(kl.gleich.get(h_, 0)) if kl.gleich.get(h_, 0) else "0",
      "rekursiv": EV.bruch(kl.rekursiv.get(h_, 0)) if kl.rekursiv.get(h_, 0) else "0",
      "Poisson(1) auf n Knoten bedingt": EV.bruch(kl.poisson1.get(h_, 0)) if kl.poisson1.get(h_, 0) else "0"} for h_ in hs],
    hide_index=True, width="stretch",
)
st.plotly_chart(V.build_klein({"gleichverteilt": kl.gleich, "rekursiv": kl.rekursiv, "Poisson(1) bedingt": kl.poisson1}), width="stretch", key="klein")
kind, text = EV.verdict_klein(kl)
getattr(st, kind)(text)

st.markdown("---")

# ====================================================================================================================== 6 Gesamtgröße

st.subheader("🔬 Experiment 6: Gesamtgröße des Prozesses")
st.caption("Gesamtgröße N = Zahl aller Individuen über alle Generationen (Z₀ = 1). Bei Poisson(μ) mit μ ≤ 1 ist N endlich und Borel-verteilt: P(N = n) = e^(−μn)(μn)^(n−1)/n!. Exakt gerechnet; "
           "die eingefrorene Simulation (200.000 Prozesse, Abbruch bei Gesamtgröße ab 10.000) gibt es für μ = 0,9 und μ = 1. Die Demo `gleichverteilt-ziehen-demo` ist nur genannt, nicht verlinkt.")
g = _gesamt(settings)
sim_ns = sim_anteil = None
if g.sim is not None:
    sim_ns = [n for n in C.GESAMT_NS]
    sim_anteil = [g.sim["groesser"][str(n)] / g.sim["R"] for n in sim_ns]
st.plotly_chart(V.build_gesamt(g.ns, g.tail, sim_ns, sim_anteil), width="stretch", key="gesamt")
tabelle6 = []
for c, e in zip(g.cs, g.e_min):
    zeile = {"Abbruchgrenze C": EV.ganz(c), "E[min(N, C)] exakt": EV.dz(e, 2)}
    if g.sim is not None:
        mm, se = M.mittel_se(g.sim["summe_min"][str(c)], g.sim["summe_min2"][str(c)], g.sim["R"])
        zeile["Simulation (SE)"] = f"{EV.dz(mm, 2)} ({EV.dz(se, 2)})"
    tabelle6.append(zeile)
st.dataframe(tabelle6, hide_index=True, width="stretch")
if g.sim is None:
    st.caption("Für dieses μ gibt es keine eingefrorene Simulation (nur für μ = 0,9 und μ = 1).")
kind, text = EV.verdict_gesamt(g)
getattr(st, kind)(text)
st.markdown("**Brücke zum Zufallsgraphen:** Ist die Kinderzahl Poisson(c), dann ist S = 1 − q die Lösung von S = 1 − e^(−cS). Für den Zufallsgraphen G(n, c/n) ist S bei n → ∞ der Anteil der Knoten in der größten Komponente "
            "(van der Hofstad, Band 1, Satz 4.8; die Demo `zufallsgraph-demo` ist nur genannt).")
st.dataframe([{"c": EV.dz(c, 1), "S = 1 − q": EV.prozent(EV.riesenkomponente(c))} for c in (1.5, 2.0, 3.0)], hide_index=True, width="stretch")

st.markdown("---")

# ====================================================================================================================== Grenzen

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Gemessen oder geprüft |
|---|---|---|
| **Die Simulation misst q.** Sie misst nur „ausgestorben bis Generation G“. | Im kritischen Fall (m = 1) ist q = 1, die Simulation sieht bei G = 200 für Poisson(1) nur 99,0 % ausgestorben statt 100 %; sie kann das spätere Aussterben nicht sehen. | Experiment 3, Tabelle. |
| **Das Mittel legt q fest.** Es legt q nicht fest. | Bei Mittel 1,2 liegt q in den vier gezeigten Verteilungen zwischen 0,444 und 0,833; andere Verteilungen geben 0 (ohne Kinderlose) bis 0,996. | Experiment 2, vier gezeigte Verteilungen und zwei Gegenbeispiele. |
| **Ein Typ, unabhängige Kinderzahlen mit derselben Verteilung, Start mit einem Individuum.** | Mehrere Typen, Abhängigkeiten, Einwanderung oder zeitabhängige Verteilungen sind hier nicht gebaut. | Nicht geprüft. |
| **Die Abbruchgrenze C entscheidet „überlebt“.** Sie ist nur mit Wahrscheinlichkeit q^C ≤ 10⁻⁶ falsch. | Prozesse, die bis G weder aussterben noch C erreichen, bleiben unentschieden und werden gezählt. | Experiment 1 (Zahl der Unentschiedenen angezeigt). |
| **Nahe m = 1 läuft die Simulation schnell.** Sie braucht etwa 40/(m−1) Generationen. | Zwischen 1 und 1,005 wird die Live-Simulation abgelehnt; die Tabelle zeigt m = 1,01. | Experiment 1 und eingefrorene Tabelle. |
| **„Zufallsbaum“ meint einen Baum.** Es meint ohne Regel nichts. | Die mittlere Höhe bei 100.000 Knoten unterscheidet sich zwischen gleichverteilt und rekursiv um etwa das Dreißigfache. | Experiment 4, eingefrorene Tabelle. |
| **Die Konstanten √(2πn) und e·ln n sind gemessen.** Sie sind Literaturaussagen. | Der Quotient steht nur bei der passenden Regel und ist keine Messung der Konstante; in allen gemessenen Zellen liegt er unter 1. | Experiment 4; Literatur im 📐-Abschnitt. |
| **Bedingte Poisson(1)-Bäume sind für alle n gleichverteilt beschriftet.** Bewiesen ist das in der Literatur; die Demo rechnet n = 3 bis 7 nach. | Für andere Kinderzahl-Verteilungen entstehen andere Bäume (nicht gemessen). | Experiment 5, Aufzählung. |
| **Bevorzugte Anlagerung ist vollständig gezeigt.** Es gibt nur Höhe, mittlere Tiefe und Blattanteil. | Keine Gradverteilung, keine Koaleszenz (Stoff eines anderen Stücks der Linie). | Nicht gebaut. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/galton-watson-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist eine Verteilung $p = (p_0, p_1, \dots)$ der Kinderzahl mit Mittel $m$ und Varianz $\sigma^2$; ein Prozess $Z_0 = 1$, $Z_{g+1} = \sum_{i=1}^{Z_g} \xi_{g,i}$ mit unabhängigen $\xi_{g,i} \sim p$. Gesucht sind die Aussterbewahrscheinlichkeit $q$ und die Höhe von Zufallsbäumen nach drei Erzeugungsregeln.

| Symbol | Bedeutung |
|---|---|
| $p_k$ | Wahrscheinlichkeit, dass ein Individuum genau $k$ Kinder bekommt |
| $m$, $\sigma^2$ | Mittel und Varianz der Kinderzahl |
| $Z_g$ | Zahl der Individuen in Generation $g$ ($Z_0 = 1$) |
| $f(s)$ | erzeugende Funktion der Kinderzahl |
| $f^g$ | $g$-fache Anwendung von $f$ |
| $q$ | Aussterbewahrscheinlichkeit |
| $C$, $G$ | Abbruchgrenze „überlebt“ und Generationsgrenze der Simulation |
| $R$ | Zahl der simulierten Prozesse |
| $\hat q$, $\mathrm{SE}$, $z$ | Anteil der ausgestorbenen Prozesse in der Simulation, sein Standardfehler und die Abweichung vom wahren $q$ in Standardfehlern |
| $N$, $\mu$ | Gesamtgröße des Prozesses (alle Individuen über alle Generationen) und Mittel der Poisson-Verteilung dabei |
| $H_n$ | harmonische Zahl |
| $T_h$ | erzeugende Funktion der Wurzelbäume mit Höhe höchstens $h$ (ihre Variable heißt dort ebenfalls $z$, ist aber nicht die Abweichung oben) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/galton-watson-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben:** eine Verteilung $p = (p_0, p_1, \dots)$ der Kinderzahl mit Mittel $m = \sum_k k\,p_k$ und Varianz $\sigma^2$; ein Prozess $Z_0 = 1$, $Z_{g+1} = \sum_{i=1}^{Z_g} \xi_{g,i}$ mit unabhängigen $\xi_{g,i} \sim p$.
**Gesucht:** die Aussterbewahrscheinlichkeit $q = P(Z_g = 0 \text{ für ein } g)$ und die Höhe von Zufallsbäumen nach drei Regeln.

| Symbol | Bedeutung |
|---|---|
| $f(s)$ | erzeugende Funktion der Kinderzahl |
| $f^g$ | $g$-fache Anwendung von $f$ |
| $q$ | Aussterbewahrscheinlichkeit |
| $C$, $G$ | Abbruchgrenze „überlebt“ und Generationsgrenze der Simulation |
| $R$ | Zahl der simulierten Prozesse |
| $N$ | Gesamtgröße des Prozesses |
| $H_n$ | harmonische Zahl; $T_h$ erzeugende Funktion der Wurzelbäume mit Höhe höchstens $h$ |

**Erzeugende Funktion und Aussterben** (Lyons und Peres, Folgerung 5.3 und Satz 5.4; die Demo misst sie nur):

$$f(s) = \sum_{k \ge 0} p_k\, s^k, \qquad P(Z_g = 0) = f^g(0), \qquad q = \lim_{g \to \infty} f^g(0) = \min\{s \in [0,1] : f(s) = s\} .$$

**Ist $m \le 1$, dann $q = 1$ (außer $p_1 = 1$); ist $m > 1$, dann $q < 1$; ist $p_0 = 0$, dann $q = 0$:**

$$m \le 1 \Rightarrow q = 1, \qquad m > 1 \Rightarrow q < 1, \qquad p_0 = 0 \Rightarrow q = 0 .$$

**Simulationsregel** (eigene Festlegung): ausgestorben, wenn $Z_g = 0$ für ein $g \le G$; überlebt, wenn $Z_g \ge C$ mit

$$C = \left\lceil \frac{\ln 10^{-6}}{\ln q} \right\rceil, \qquad G = \max\left(400,\ \left\lceil \frac{40}{m-1} \right\rceil\right) .$$

**Abweichung** der Simulation (Anteil $\hat q$ der ausgestorbenen):

$$\mathrm{SE} = \sqrt{\frac{q(1-q)}{R}}, \qquad z = \frac{\hat q - q}{\mathrm{SE}} .$$

**Kritischer Fall** $m = 1$ mit Varianz $\sigma^2 > 0$ (Näherung nach Kolmogorov, Lyons und Peres, Satz 12.7 (i); nicht von der Demo bewiesen):

$$P(Z_k > 0) \approx \frac{2}{\sigma^2 k} .$$

**Gesamtgröße** bei Poisson($\mu$), $\mu \le 1$ (Borel-Verteilung), und das gekappte Mittel:

$$P(N = n) = \frac{e^{-\mu n} (\mu n)^{n-1}}{n!}, \qquad \mathbb{E}[\min(N, C)] = \sum_{n=1}^{C} P(N \ge n) .$$

**Höhe gleichverteilter beschrifteter Wurzelbäume** (eigene Rechnung über die erzeugende Funktion; $n \le 300$):

$$T_0(z) = z, \qquad T_h(z) = z\, e^{T_{h-1}(z)}, \qquad P(\text{Höhe} \le h) = \frac{n!\,[z^n]\,T_h(z)}{n^{\,n-1}} .$$

Der Nenner $n^{n-1}$ zählt Wurzelbäume (jeder der $n^{n-2}$ beschrifteten Bäume mit $n$ möglichen Wurzeln); bei fester Wurzel, wie in Experiment 4, sind es $n^{n-2}$ Bäume. Beides gibt dieselbe Höhenverteilung, weil sie nicht vom Namen der Wurzel abhängt (in den Tests geprüft).

**Rekursiver Baum:** Knoten $i$ hängt an einen gleichverteilt gewählten Knoten aus $\{0, \dots, i-1\}$; die mittlere Tiefe eines Knotens und der Blattanteil sind

$$\mathbb{E}[\text{mittlere Tiefe}] = H_n - 1, \qquad \mathbb{E}[\text{Blattanteil}] = \tfrac12 \ (n \ge 2).$$

**Poisson(1) bedingt auf $N = n$:** ein ebener Baum mit den Kinderzahlen $k_1, \dots, k_n$ hat das Gewicht $\prod_i 1/k_i!$; die Höhenverteilung entspricht der des gleichverteilten beschrifteten Baums (Aufzählung $n = 3$ bis $7$).

**Literatur:** Lyons und Peres, *Probability on Trees and Networks*, Folgerung 5.3 und Satz 5.4 (Aussterben), Satz 12.7 (i) (kritischer Fall); Grinstead und Snell, *Introduction to Probability*, Abschnitt 10.2 (Galton stellte 1873 die Frage nach dem Aussterben von Familiennamen);
Rényi und Szekeres (1967) zur Höhe gleichverteilter beschrifteter Bäume ($\sqrt{2\pi n}$); Pittel (1994) zur Höhe rekursiver Bäume ($e \ln n$), zitiert nach Devroye, Fawzi und Fraiman (arXiv 1210.7168); Janson (arXiv 1112.0510), Beispiel 9.2 (bedingte Bäume) und Gleichung (11.28) (Borel-Verteilung);
van der Hofstad, *Random Graphs and Complex Networks*, Band 1, Satz 4.8 (Riesenkomponente).
Die Messungen, die Simulationsregel und die Aufzählungen dieser Demo sind eigene Umsetzungen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
