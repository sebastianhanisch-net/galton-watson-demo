"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ---------------------------------------------------------------------------------------------------------------------- eigene Ergänzungen (unter der Vorlage)

def _texte(at) -> str:
    return " ".join(str(e.value) for art in (at.success, at.info, at.warning, at.error, at.markdown, at.caption, at.subheader, at.header) for e in art)


def test_standardlauf_zeigt_alle_sechs_experimente_und_die_verdikte():
    text = _texte(_fresh_app())
    for erwartet in ("Experiment 2", "Experiment 3", "Experiment 4", "Experiment 5", "Experiment 6", "Wo die Annahmen enden", "Kernbotschaft", "Kernfrage"):
        assert erwartet in text, erwartet
    assert "q = 0,8239" in text and "Poisson(1,1)" in text                       # Experiment 1 im Standardfall
    assert "Bei gleichem Mittel 1,20 liegt q zwischen **0,444**" in text         # Experiment 2
    assert "misst nur P(ausgestorben bis Generation 50)" in text                  # Experiment 3
    assert "Mit der Regel **gleichverteilt** (n = 1.000, 100 Bäume)" in text      # Experiment 4, live
    assert "Bei n = 5 Knoten ist E[Höhe]" in text                                 # Experiment 5
    assert "dieselbe Höhenverteilung wie der gleichverteilte beschriftete Baum" in text
    assert "Bei μ = 0,90" in text                                                  # Experiment 6


def test_every_selection_option_does_not_raise():
    import gwa_presets as P
    at = _fresh_app()
    for key in ("fam_select", "dist3_select", "g3_select", "modell_select", "n_hoehe_select"):
        spec = P.SETTING_SPECS[key]
        for o in spec.options:
            at.selectbox(key=key).set_value(o).run(timeout=TIMEOUT)
            assert not at.exception, (key, o, [str(e) for e in at.exception])
        at.selectbox(key=key).set_value(spec.default).run(timeout=TIMEOUT)


def test_gleichverteilt_bei_einer_million_knoten_zeigt_hinweis_statt_fehler():
    at = _fresh_app()
    at.selectbox(key="n_hoehe_select").set_value(1_000_000).run(timeout=TIMEOUT)
    assert not at.exception and any("rechnet die Demo live bis n = 100.000" in w.value for w in at.warning)


def test_eigene_verteilung_gewichte_am_rand_und_alle_null():
    import gwa_constants as C
    from gwa_verteilung import FAMILIEN
    at = _fresh_app()
    at.selectbox(key="fam_select").set_value(FAMILIEN[4]).run(timeout=TIMEOUT)
    for key in ("w0_input", "w1_input", "w2_input", "w3_input", "w4_input"):
        for wert in (C.GEWICHT_MIN, C.GEWICHT_MAX):
            at.number_input(key=key).set_value(wert).run(timeout=TIMEOUT)
            assert not at.exception, (key, wert)
    for key in ("w0_input", "w1_input", "w2_input", "w3_input", "w4_input"):
        at.number_input(key=key).set_value(0)
    at.run(timeout=TIMEOUT)
    assert not at.exception and any("mindestens ein Gewicht über 0" in w.value for w in at.warning)


def test_eigene_verteilung_mit_mittel_knapp_ueber_eins_wird_abgelehnt():
    from gwa_verteilung import FAMILIEN
    at = _fresh_app()
    at.selectbox(key="fam_select").set_value(FAMILIEN[4]).run(timeout=TIMEOUT)
    for key, wert in zip(("w0_input", "w1_input", "w2_input", "w3_input", "w4_input"), (100, 100, 99, 1, 0)):      # Mittel 301/300
        at.number_input(key=key).set_value(wert)
    at.run(timeout=TIMEOUT)
    assert not at.exception and any("zwischen 1 und 1,005" in w.value for w in at.warning)


def test_permalink_wird_gelesen_und_ungueltiges_faellt_auf_den_standard():
    import gwa_constants as C
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.query_params["m"] = "1.5"
    at.query_params["fam"] = "Binomial(3)"
    at.query_params["nh"] = "100"
    at.query_params["g3"] = "999"                # ungültig: Standard bleibt
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert at.session_state["m_slider"] == 1.5 and at.session_state["fam_select"] == "Binomial(3)" and at.session_state["n_hoehe_select"] == 100
    assert at.session_state["g3_select"] == C.DEFAULT_G3
