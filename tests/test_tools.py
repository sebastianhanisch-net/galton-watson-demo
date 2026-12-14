"""Tabellenerzeuger tools/gwa_make_tables.py: Vergleichsfunktion, `--check` (kleine Zellen neu rechnen und mit der Datei vergleichen), Aufbau der Datei."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _lade_werkzeug():
    spec = importlib.util.spec_from_file_location("gwa_make_tables", ROOT / "tools" / "gwa_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def werkzeug():
    return _lade_werkzeug()


def test_gleich_vergleicht_ganzzahlen_exakt_und_gleitkomma_mit_toleranz(werkzeug):
    assert werkzeug.gleich({"a": [1, 2, {"b": 3}]}, {"a": [1, 2, {"b": 3}]}) == []
    assert werkzeug.gleich({"a": 1}, {"a": 2}) != []
    assert werkzeug.gleich({"a": 1.0}, {"a": 1.0 + 1e-12}) == []
    assert werkzeug.gleich({"a": 1.0}, {"a": 1.0 + 1e-6}) != []
    assert werkzeug.gleich({"a": [1, 2]}, {"a": [1, 2, 3]}) != []
    assert werkzeug.gleich({"a": 1}, {"b": 1}) != []
    assert werkzeug.gleich({"a": True}, {"a": False}) != []


def test_check_rechnet_kleine_zellen_neu_und_findet_keine_abweichung(werkzeug):
    tab, z = werkzeug.rechne(True)
    alt = json.loads(werkzeug.DATEI.read_text(encoding="utf-8"))
    neu = {k: v for k, v in tab.items() if k != "meta"}
    assert werkzeug.gleich(werkzeug.teilmenge(alt, neu), neu) == []
    assert z.fehler == 0 and not z.abweichungen
    assert len(neu["hoehe"]) < len(alt["hoehe"]) and "gesamt" not in neu


def test_die_datei_hat_die_geplanten_zellen_und_keine_fehler():
    d = json.loads((ROOT / "gwa_eingefroren.json").read_text(encoding="utf-8"))
    assert d["meta"]["fehler"] == 0 and d["meta"]["abweichungen_z3"] == [] and d["meta"]["reihe"] == 200393
    assert [z["schluessel"] for z in d["fixpunkt"]][:7] == ["poisson11", "poisson12", "poisson2", "binomial2", "binomial3", "geometrisch12", "nullzwei"]
    assert [z["schluessel"] for z in d["nahkritisch"]] == ["poisson1.2", "poisson1.1", "poisson1.05", "poisson1.02", "poisson1.01"]
    assert [z["schluessel"] for z in d["kritisch"]] == ["poisson1", "binomial2", "geometrisch"]
    zellen = {(z["modell"], z["n"]): z["reps"] for z in d["hoehe"]}
    assert zellen[("gleichverteilt", 100000)] == 100 and zellen[("rekursiv", 1000000)] == 50 and zellen[("bevorzugt", 100)] == 2000 and len(zellen) == 14
    for z in d["fixpunkt"] + d["nahkritisch"]:
        assert z["ausgestorben"] + z["ueberlebt"] + z["unentschieden"] == z["R"] == 20000


def test_alle_z_werte_der_tabelle_liegen_unter_der_schwelle():
    d = json.loads((ROOT / "gwa_eingefroren.json").read_text(encoding="utf-8"))
    zs = [abs(z["z"]) for z in d["fixpunkt"] + d["nahkritisch"] if "z" in z]
    assert len(zs) == 7 + 2 + 5 and max(zs) < 3.0 and all(math.isfinite(x) for x in zs)
