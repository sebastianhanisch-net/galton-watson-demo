"""Messungen, die die App live und `tools/gwa_make_tables.py` für die eingefrorenen Tabellen gemeinsam benutzen.

Alle Messzellen liefern **ganze Zahlen** (Zählungen, Summen, Summen der Quadrate); Mittel, Standardfehler und z-Werte entstehen daraus in den Hilfsfunktionen unten
(`mittel_se`, `z_wert`), damit jede Zahl in README und App nachgerechnet werden kann (tests/test_claims.py). Zufall: SplitMix64 in Blöcken (`gwa_block`); jede Zelle hat einen eigenen,
aus Reihe und Zellkennung gemischten Zufalls-Seed (`mix_seed`), nichts wird auf Zufalls-Seeds abgestimmt."""

import math

import numpy as np

import gwa_baeume as BA
from gwa_block import BlockSplitMix64
from gwa_fixpunkt import abbruchgrenze, fixpunkt, generationsgrenze
from gwa_prozess import CAP_KEIN, gesamtgroesse, simuliere
from gwa_rng import MASK, SplitMix64
from gwa_verteilung import Verteilung


def mix_seed(*teile: int) -> int:
    """Zufalls-Seed aus einer Folge ganzer Zahlen (Reihe, Tabelle, Zelle, ...): jedes Teil läuft durch einen SplitMix64-Schritt."""
    s = 0x243F6A8885A308D3
    for t in teile:
        s = SplitMix64((s ^ (int(t) & MASK)) & MASK).next_u64()
    return s


def mittel_se(summe: int, summe2: int, k: int):
    """Mittel und Standardfehler des Mittels aus Σx, Σx² und der Zahl k der Wiederholungen (Stichprobenvarianz mit k-1; k = 1: SE nicht definiert, nan)."""
    mittel = summe / k
    if k < 2:
        return mittel, float("nan")
    var = max((summe2 - k * mittel * mittel) / (k - 1), 0.0)
    return mittel, math.sqrt(var / k)


def z_wert(wert: float, erwartet: float, se: float) -> float:
    if se == 0.0:
        return 0.0 if abs(wert - erwartet) < 1e-12 else float("inf")
    return (wert - erwartet) / se


def quotient_se(a: float, se_a: float, b: float, se_b: float):
    """Verhältnis a/b mit Standardfehler durch Fehlerfortpflanzung (unabhängige Zähler und Nenner)."""
    r = a / b
    return r, r * math.sqrt((se_a / a) ** 2 + (se_b / b) ** 2)


# ---------------------------------------------------------------------------------------------------------------------- Höhe der Zufallsbäume

def hoehen_stichprobe(modell: str, n: int, reps: int, seed: int, mit_liste: bool = False) -> dict:
    """`reps` Bäume mit n Knoten nach der Regel `modell` (jeder Baum mit der fortlaufenden Folge desselben Zufalls-Seeds). Ganze Zahlen:
    Summen und Quadratsummen der Höhe, der Tiefensumme (Σ Tiefen aller n Knoten) und der Blattzahl; kleinste und größte Höhe. `mit_liste`: zusätzlich die Höhe jedes Baums (App-Histogramm)."""
    brng = BlockSplitMix64(seed)
    h = np.empty(reps, dtype=np.int64)
    ts = np.empty(reps, dtype=np.int64)
    bl = np.empty(reps, dtype=np.int64)
    for i in range(reps):
        s = BA.stat(modell, n, brng)
        h[i], ts[i], bl[i] = s.hoehe, s.tiefe_summe, s.blaetter
    out = {
        "modell": modell, "n": n, "reps": reps,
        "h": int(h.sum()), "h2": int((h * h).sum()), "h_min": int(h.min()), "h_max": int(h.max()),
        "t": int(ts.sum()), "t2": int((ts * ts).sum()), "b": int(bl.sum()), "b2": int((bl * bl).sum()),
    }
    if mit_liste:
        out["hoehen"] = h.tolist()
    return out


def hoehen_kennzahlen(s: dict) -> dict:
    """Mittel, SE und Standardabweichung der Höhe; mittlere Tiefe und Blattanteil (je Baum durch n geteilt) mit SE."""
    k, n = s["reps"], s["n"]
    mh, seh = mittel_se(s["h"], s["h2"], k)
    mt, set_ = mittel_se(s["t"], s["t2"], k)
    mb, seb = mittel_se(s["b"], s["b2"], k)
    sd = seh * math.sqrt(k) if k > 1 else float("nan")
    return {"hoehe": mh, "hoehe_se": seh, "hoehe_sd": sd, "tiefe": mt / n, "tiefe_se": set_ / n, "blattanteil": mb / n, "blattanteil_se": seb / n}


def blattanteil_gleichverteilt_exakt(n: int) -> float:
    """E[Blätter]/n eines gleichverteilten beschrifteten Wurzelbaums: (n-1)(1-1/n)^(n-2)/n (Knoten ohne Kinder, Wurzel zählt nicht; n >= 2)."""
    return (n - 1) * (1.0 - 1.0 / n) ** (n - 2) / n


def tiefe_rekursiv_exakt(n: int) -> float:
    """Mittlere Tiefe eines zufälligen rekursiven Baums: H_n - 1 (harmonische Zahl; Aufzählung bis n = 7 im Test)."""
    return math.fsum(1.0 / j for j in range(1, n + 1)) - 1.0


# ---------------------------------------------------------------------------------------------------------------------- Aussterben

def aussterben_zeile(v: Verteilung, R: int, seed: int, G: int | None = None) -> dict:
    """Eine Simulation (ganze Zahlen) samt Fixpunkt: q, C, G, ausgestorben, überlebt, unentschieden."""
    fp = fixpunkt(v)
    m = v.mittel
    G = generationsgrenze(m) if G is None else G
    cap = abbruchgrenze(fp.q) if fp.q < 1.0 else CAP_KEIN
    sim = simuliere(v, R, G, cap, BlockSplitMix64(seed))
    return {"name": v.name, "mittel": m, "varianz": v.varianz, "q": fp.q, "R": R, "G": G, "C": None if cap == CAP_KEIN else cap,
            "ausgestorben": sim.ausgestorben, "ueberlebt": sim.ueberlebt, "unentschieden": sim.unentschieden}


def abweichung_z(zeile: dict) -> float:
    """z = (Simulation − q) / SE mit SE = √(q(1−q)/R) und Simulation = ausgestorben/R (Zufalls-Seed der Zelle)."""
    q, R = zeile["q"], zeile["R"]
    se = math.sqrt(q * (1.0 - q) / R)
    return z_wert(zeile["ausgestorben"] / R, q, se)


def kritisch_zeile(v: Verteilung, R: int, G: int, wiederholungen: int, seed: int, ks) -> dict:
    """`wiederholungen` Simulationen mit je R Prozessen (kein Abbruch, bis G); je k in ks: Zahl der bis Generation k ausgestorbenen Prozesse (alle Wiederholungen zusammen)."""
    bis = {k: 0 for k in ks}
    for w in range(wiederholungen):
        sim = simuliere(v, R, G, CAP_KEIN, BlockSplitMix64(mix_seed(seed, w)))
        for k in ks:
            bis[k] += sim.ausgestorben_bis(k)
    return {"name": v.name, "mittel": v.mittel, "varianz": v.varianz, "R": R, "G": G, "wiederholungen": wiederholungen, "ausgestorben_bis": {str(k): c for k, c in bis.items()}}


# ---------------------------------------------------------------------------------------------------------------------- Gesamtgröße

def gesamtgroesse_zeile(v: Verteilung, R: int, cmax: int, cs, ns, seed: int) -> dict:
    """R Prozesse, Gesamtgröße N bis cmax abgebrochen: Σ min(N, C) für C in cs, Zahl der Prozesse mit N >= n für n in ns, Zahl der zensierten (N >= cmax)."""
    n_gesamt, zens = gesamtgroesse(v, R, cmax, BlockSplitMix64(seed))
    return {
        "name": v.name, "mittel": v.mittel, "R": R, "cmax": cmax,
        "summe_min": {str(c): int(np.minimum(n_gesamt, c).sum()) for c in cs},
        "summe_min2": {str(c): int((np.minimum(n_gesamt, c).astype(np.int64) ** 2).sum()) for c in cs},
        "groesser": {str(n): int(np.count_nonzero(n_gesamt >= n)) for n in ns},
        "zensiert": int(zens.sum()),
    }
