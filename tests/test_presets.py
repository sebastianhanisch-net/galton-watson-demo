"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, und jedes Preset zeigt, was sein Name sagt (mindestens eins ohne Effekt)."""

import math
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import gwa_constants as C
import gwa_evaluation as ev
import gwa_presets as P
from gwa_verteilung import FAMILIEN

APP = str(Path(__file__).resolve().parent.parent / "app.py")
FELDER = {"fam": "fam", "m": "m", "w0": None, "w1": None, "w2": None, "w3": None, "w4": None, "R": "R", "seed": "seed", "m2": "m2", "k2": "k2", "dist3": "dist3", "g3": "g3",
          "modell": "modell", "n_hoehe": "n_hoehe", "reps": "reps", "n5": "n5", "mu6": "mu6"}


def _settings(preset: dict) -> ev.Settings:
    """Settings, die ein Preset meint: fehlende Schlüssel gelten als Standard."""
    kw = {f: preset[k] for k, f in FELDER.items() if f and k in preset}
    if any(f"w{i}" in preset for i in range(5)):
        kw["gewichte"] = tuple(preset.get(f"w{i}", C.DEFAULT_GEWICHTE[i]) for i in range(5))
    return ev.Settings(**kw)


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP) and len(C.PRESETS) == 11
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds_or_options():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options is not None:
                assert value in spec.options, (name, key)
            else:
                assert spec.lo <= value <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    name = next(iter(C.PRESETS))
    assert C.PRESETS[name] == {} and _settings(C.PRESETS[name]) == ev.Settings()


def test_setting_specs_cover_every_preset_key_and_every_default_is_valid():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    for key, spec in P.SETTING_SPECS.items():
        assert P.begrenzen(spec, spec.default) == spec.default, key


def test_every_preset_changes_something_and_the_names_are_unique():
    default = ev.Settings()
    for name in list(C.PRESETS)[1:]:
        assert _settings(C.PRESETS[name]) != default, name


# ---------------------------------------------------------------------------------------------------------------------- jedes Preset zeigt, was sein Name sagt

def _q_poisson(m):
    """q von Poisson(m) durch Halbierung von e^(m(s−1)) − s auf [0, 1): ein anderer Weg als die Iteration der Demo."""
    lo, hi = 0.0, 1.0 - 1e-9                       # g(lo) > 0, g(hi) < 0 für m > 1
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.exp(m * (mid - 1.0)) - mid > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_standardfall_poisson_1_1():
    a = ev.analyse_aussterben(_settings(C.PRESETS["Standardfall: Poisson(1,1) gegen Simulation"]))
    assert a.name == "Poisson(1,1)" and a.q == pytest.approx(_q_poisson(1.1), abs=1e-9) and a.R == 20000 and a.G == 400


def test_unterkritisch_ist_ein_preset_ohne_effekt_auf_q():
    """Mittel 0,9: q = 1 wie bei jedem Mittel unter 1; die Simulation zeigt 20.000 von 20.000 ausgestorben, das Verdikt nennt „keinen Effekt“."""
    a = ev.analyse_aussterben(_settings(C.PRESETS["Unterkritisch: Poisson(0,9), q = 1"]))
    assert a.q == 1.0 and a.regel == "m <= 1" and a.ausgestorben == 20000
    assert "keinen Effekt auf q" in ev.verdict_aussterben(a)[1]


def test_mittel_1_2_mit_binomial_2():
    a = ev.analyse_aussterben(_settings(C.PRESETS["Mittel 1,2 mit Binomial(2)"]))
    assert a.name.startswith("Binomial(2") and a.m == pytest.approx(1.2) and a.q == pytest.approx(4 / 9, abs=1e-12)


def test_kein_individuum_kinderlos():
    s = _settings(C.PRESETS["Kein Individuum kinderlos"])
    assert s.fam == FAMILIEN[4] and s.gewichte == (0, 80, 20, 0, 0)
    a = ev.analyse_aussterben(s)
    assert a.m == pytest.approx(1.2) and a.q == 0.0 and a.ueberlebt == 20000


def test_nahe_am_kritischen():
    a = ev.analyse_aussterben(_settings(C.PRESETS["Nahe am Kritischen: Poisson(1,02)"]))
    assert a.m == pytest.approx(1.02) and a.G == 2000 and a.C == 348 and a.q == pytest.approx(_q_poisson(1.02), abs=1e-9)


def test_kritisch_g_200():
    s = _settings(C.PRESETS["Kritisch: Poisson(1), G = 200"])
    assert s.m == 1.0 and s.g3 == 200 and s.dist3 == "Poisson(1)"
    assert ev.analyse_aussterben(s).regel == "m <= 1"
    assert ev.analyse_kritisch(s).G == 200


def test_null_oder_100_kinder():
    s = _settings(C.PRESETS["0 oder 100 Kinder"])
    z = ev.zeilen_mittel(s.m2, s.k2)
    zp = next(x for x in z if x["name"].startswith("0 oder 100 Kinder, je 1/2"))
    assert zp["mittel"] == 50.0 and zp["q"] == pytest.approx(0.5, abs=1e-12)


def test_hoehe_bei_100000_und_bei_100():
    gross = _settings(C.PRESETS["Höhe bei n = 100.000"])
    assert gross.n_hoehe == 100000 and ev.hoehe_reps(gross.modell, gross.n_hoehe, gross.reps) == 25
    klein = _settings(C.PRESETS["Höhe bei n = 100"])
    assert klein.n_hoehe == 100


def test_kleine_baeume_n_4():
    k = ev.analyse_klein(_settings(C.PRESETS["Kleine Bäume: n = 4"]))
    assert str(k.e_gleich) == "37/16" and str(k.e_rekursiv) == "2" and k.anzahl_gleich == 16 and k.anzahl_rekursiv == 6


def test_gesamtgroesse_kritisch():
    g = ev.analyse_gesamt(_settings(C.PRESETS["Gesamtgröße: kritisch (μ = 1)"]))
    assert g.mu == 1.0 and g.mittel_n is None


# ---------------------------------------------------------------------------------------------------------------------- Zustand in der App

@pytest.mark.parametrize("name", list(C.PRESETS))
def test_apply_preset_setzt_jeden_regler_auch_die_ohne_eintrag(name):
    at = AppTest.from_file(APP, default_timeout=180)
    # erst alles verstellen, damit ein vergessener Regler auffällt (die App übernimmt vorbelegte Werte)
    at.session_state["m_slider"] = 2.5
    at.session_state["n5_slider"] = 7
    at.session_state["k2_slider"] = 50
    at.session_state["g3_select"] = 1000
    at.session_state["mu6_slider"] = 0.5
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    preset = C.PRESETS[name]
    for key, state_key in P.PRESET_KEYS.items():
        assert at.session_state[state_key] == preset.get(key, P.SETTING_SPECS[state_key].default), (name, state_key)
