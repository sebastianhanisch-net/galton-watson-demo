"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Jeder Regler der Seitenleiste steht in SETTING_SPECS (tests/test_layout.py prüft das): Zahlen mit Grenzen und Auswahl (Familie, Verteilung, Baumregel, Zahl der Knoten).
Regler, die nur zu einer Auswahl gehören (die fünf Gewichte der eigenen Verteilung), bleiben sichtbar und sind dann ausgegraut (`disabled`), statt zu verschwinden."""

import random
from dataclasses import dataclass

import streamlit as st

import gwa_constants as C
from gwa_baeume import MODELLE
from gwa_verteilung import FAMILIEN

TEXT_MAX = 400


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "fam_select": SettingSpec("fam", str, C.FAMILIE_STANDARD, options=FAMILIEN),
    "m_slider": SettingSpec("m", float, C.DEFAULT_M, C.M_MIN, C.M_MAX),
    "w0_input": SettingSpec("w0", int, C.DEFAULT_GEWICHTE[0], C.GEWICHT_MIN, C.GEWICHT_MAX),
    "w1_input": SettingSpec("w1", int, C.DEFAULT_GEWICHTE[1], C.GEWICHT_MIN, C.GEWICHT_MAX),
    "w2_input": SettingSpec("w2", int, C.DEFAULT_GEWICHTE[2], C.GEWICHT_MIN, C.GEWICHT_MAX),
    "w3_input": SettingSpec("w3", int, C.DEFAULT_GEWICHTE[3], C.GEWICHT_MIN, C.GEWICHT_MAX),
    "w4_input": SettingSpec("w4", int, C.DEFAULT_GEWICHTE[4], C.GEWICHT_MIN, C.GEWICHT_MAX),
    "runs_slider": SettingSpec("R", int, C.DEFAULT_R, C.R_MIN, C.R_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "m2_slider": SettingSpec("m2", float, C.DEFAULT_M2, C.M2_MIN, C.M2_MAX),
    "k2_slider": SettingSpec("k2", int, C.DEFAULT_K2, C.K2_MIN, C.K2_MAX),
    "dist3_select": SettingSpec("d3", str, C.DEFAULT_KRITISCH, options=C.KRITISCH_VERTEILUNGEN),
    "g3_select": SettingSpec("g3", int, C.DEFAULT_G3, options=C.G3_WERTE),
    "modell_select": SettingSpec("mod", str, C.DEFAULT_MODELL, options=MODELLE),
    "n_hoehe_select": SettingSpec("nh", int, C.DEFAULT_N_HOEHE, options=C.N_HOEHE_WERTE),
    "reps_slider": SettingSpec("rep", int, C.DEFAULT_REPS, C.REPS_MIN, C.REPS_MAX),
    "n5_slider": SettingSpec("n5", int, C.DEFAULT_N5, C.N5_MIN, C.N5_MAX),
    "mu6_slider": SettingSpec("mu", float, C.DEFAULT_MU6, C.MU6_MIN, C.MU6_MAX),
}
PRESET_KEYS = {
    "fam": "fam_select", "m": "m_slider", "w0": "w0_input", "w1": "w1_input", "w2": "w2_input", "w3": "w3_input", "w4": "w4_input",
    "R": "runs_slider", "seed": "seed_input", "m2": "m2_slider", "k2": "k2_slider", "dist3": "dist3_select", "g3": "g3_select",
    "modell": "modell_select", "n_hoehe": "n_hoehe_select", "reps": "reps_slider", "n5": "n5_slider", "mu6": "mu6_slider",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(spec, value):
    """Wert auf die Grenzen bzw. Auswahl des Reglers bringen; None, wenn er nicht zu retten ist (dann gilt der Standard)."""
    if spec.options is not None:
        return value if value in spec.options else None
    if spec.caster is str:
        return str(value)[:TEXT_MAX]
    if spec.caster is float and value != value:       # nan
        return None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            value = begrenzen(spec, value)
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler, auch den, zu dem das Preset nichts sagt (Standardwert): die Hervorhebung muss zum angezeigten Fall passen."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
