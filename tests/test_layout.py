"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, familienabhängige Regler ausgegraut statt versteckt.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Der Test unten stellt
sicher, dass wirklich JEDER Regler der Seitenleiste dort steht: sonst bliebe das Preset trotz Änderung markiert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import gwa_constants as C
import gwa_presets as P
from gwa_verteilung import FAMILIEN

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
GEWICHTE = [k for k in P.SETTING_SPECS if k.startswith("w") and k.endswith("_input")]


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    from gwa_layout import kopf_css
    assert ".st-key-kopf" in kopf_css(False) and ".st-key-kopf" in kopf_css(True)       # das Stylesheet setzt an der Klasse des Containers mit key="kopf" an
    at = _app()
    assert at.title and at.title[0].value.startswith("🌳 Galton–Watson")


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"
    assert set(P.SETTING_SPECS) <= schluessel | {"seed_input"}, "jeder Eintrag in SETTING_SPECS gehört zu einem Regler"


def _anderer_wert(spec, aktuell):
    """Ein Wert, den kein Preset hat (die untere Grenze bzw. die erste andere Option; mu6 = 1 und n5 = 4 sind Preset-Werte)."""
    if spec.options is not None:
        return next(o for o in spec.options if o != aktuell)
    return spec.lo if aktuell != spec.lo else spec.hi


@pytest.mark.parametrize("state_key", [k for k in P.SETTING_SPECS if k not in GEWICHTE])
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    regler.set_value(_anderer_wert(spec, regler.value)).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "primary" not in _typen(at).values()
    # erneutes Anklicken markiert wieder
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


@pytest.mark.parametrize("state_key", GEWICHTE)
def test_jede_aenderung_eines_gewichts_hebt_die_hervorhebung_auf(state_key):
    """Die Gewichte sind nur bei „Eigene“ einstellbar: Ausgangspunkt ist das Preset „Kein Individuum kinderlos“."""
    at = _app()
    name = "Kein Individuum kinderlos"
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    assert not regler.disabled
    regler.set_value(_anderer_wert(spec, regler.value)).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "primary" not in _typen(at).values()


def test_gewichte_sind_ausgegraut_ausser_bei_eigener_verteilung_und_das_mittel_umgekehrt():
    at = _app()
    assert all(_regler(at, k).disabled for k in GEWICHTE) and not _regler(at, "m_slider").disabled
    _regler(at, "fam_select").set_value(FAMILIEN[4]).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not any(_regler(at, k).disabled for k in GEWICHTE) and _regler(at, "m_slider").disabled
    _regler(at, "fam_select").set_value("Poisson").run()
    assert all(_regler(at, k).disabled for k in GEWICHTE) and not _regler(at, "m_slider").disabled
