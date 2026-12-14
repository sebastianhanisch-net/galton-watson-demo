"""Eingefrorene Messtabellen: lädt `gwa_eingefroren.json` (erzeugt von `tools/gwa_make_tables.py`, Messreihe `REIHE_TABELLEN`).

Die Datei enthält nur ganze Zahlen (Zählungen, Summen) und die daraus abgeleiteten exakten Größen; Mittel, Standardfehler und z-Werte entstehen aus den Summen
(`gwa_messung`), damit jede Zahl in README und App nachgerechnet werden kann (tests/test_claims.py)."""

import json
from functools import lru_cache
from pathlib import Path

DATEI = Path(__file__).resolve().parent / "gwa_eingefroren.json"


@lru_cache(maxsize=1)
def lade():
    return json.loads(DATEI.read_text(encoding="utf-8"))


def fixpunkt_zeile(schluessel):
    for z in lade()["fixpunkt"]:
        if z["schluessel"] == schluessel:
            return z
    raise KeyError(schluessel)


def nah_zeile(m):
    for z in lade()["nahkritisch"]:
        if z["schluessel"] == f"poisson{m}":
            return z
    raise KeyError(m)


def kritisch_zeile(schluessel):
    for z in lade()["kritisch"]:
        if z["schluessel"] == schluessel:
            return z
    raise KeyError(schluessel)


def hoehe_zeile(modell, n):
    for z in lade()["hoehe"]:
        if z["modell"] == modell and z["n"] == n:
            return z
    raise KeyError((modell, n))


def gesamt_zeile(schluessel):
    for z in lade()["gesamt"]:
        if z["schluessel"] == schluessel:
            return z
    raise KeyError(schluessel)
