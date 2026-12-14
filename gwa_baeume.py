"""Zufallsbäume mit n Knoten nach drei Erzeugungsregeln; Höhe, mittlere Tiefe, Blätter.

Begriffe: **Wurzelbaum**, Wurzel = Knoten 0 (bei „gleichverteilt“ intern der Knoten n-1, siehe unten; die Verteilung hängt nicht von der Wurzel ab). **Höhe** = Zahl der Kanten des längsten Wegs
von der Wurzel; **Tiefe** eines Knotens = Kanten bis zur Wurzel; **Blatt** = Knoten ohne Kinder (die Wurzel zählt nur bei n = 1). „Zufallsbaum“ ohne Regel hat keinen Inhalt: jede Zahl nennt das Modell.

* **gleichverteilt** (beschriftet, uniform über alle n^(n-2) beschrifteten Bäume): Prüfer-Code aus n-2 gleichverteilten Zahlen aus 0..n-1, Dekodieren (`gwa_pruefer`).
  Der Baum ist dabei im Knoten n-1 gewurzelt (er wird nie entfernt); da jeder Knoten als Wurzel gleichwertig ist, ist die Höhe so verteilt wie bei jedem festen Wurzelknoten
  (tests/test_baeume.py prüft das an der Aufzählung aller Bäume bis n = 7: Wurzel 0 gegen Wurzel n-1).
* **rekursiv** (zufälliger rekursiver Baum, englisch random recursive tree, RRT): Knoten i = 1..n-1 hängt an einen gleichverteilt gewählten früheren Knoten j in 0..i-1.
* **bevorzugt** (lineare bevorzugte Anlagerung, englisch preferential attachment, PA): Start Kante (0, 1); Knoten i hängt an einen früheren Knoten j mit Wahrscheinlichkeit proportional zum Grad von j.
  Gezogen wird eine Kantenseite gleichverteilt (Liste der Kantenenden)."""

from dataclasses import dataclass

import numpy as np

from gwa_block import BlockSplitMix64
from gwa_pruefer import decode_schnell, tiefen_aus_code

MODELLE = ("gleichverteilt", "rekursiv", "bevorzugt")
MODELL_NAMEN = {
    "gleichverteilt": "gleichverteilt (beschriftet, Prüfer-Code)",
    "rekursiv": "rekursiv (zufälliger rekursiver Baum)",
    "bevorzugt": "bevorzugte Anlagerung (linear)",
}
N_LIVE_MAX = {"gleichverteilt": 100_000, "rekursiv": 1_000_000, "bevorzugt": 1_000_000}


@dataclass(frozen=True)
class BaumStat:
    n: int
    hoehe: int
    tiefe_summe: int      # Summe der Tiefen aller n Knoten (Wurzel 0)
    blaetter: int         # Knoten ohne Kinder

    @property
    def mittlere_tiefe(self) -> float:
        return self.tiefe_summe / self.n

    @property
    def blattanteil(self) -> float:
        return self.blaetter / self.n


def _stat(tiefen, blaetter) -> BaumStat:
    return BaumStat(len(tiefen), max(tiefen), sum(tiefen), int(blaetter))


# ---------------------------------------------------------------------------------------------------------------------- Eltern-Arrays (Wurzel Knoten 0)

def eltern_gleichverteilt(n: int, brng: BlockSplitMix64):
    """Eltern-Array eines gleichverteilten beschrifteten Baums, umbenannt so, dass die Wurzel der Knoten 0 ist (v -> n-1-v)."""
    if n == 1:
        return [-1]
    code = brng.below(n - 2, n).astype(np.int64).tolist() if n > 2 else []
    eu, ev = decode_schnell(code, n)
    eltern = [-1] * n
    for a, b in zip(eu, ev):
        eltern[n - 1 - a] = n - 1 - b
    return eltern


def eltern_rekursiv(n: int, brng: BlockSplitMix64):
    if n == 1:
        return [-1]
    idx = np.arange(1, n, dtype=np.float64)
    par = np.minimum((brng.random(n - 1) * idx).astype(np.int64), np.arange(0, n - 1))   # j in 0..i-1 (der Deckel fängt eine Rundung auf i ab)
    return [-1] + par.tolist()


def eltern_bevorzugt(n: int, brng: BlockSplitMix64):
    if n == 1:
        return [-1]
    u = brng.random(n)
    enden = [0, 1]
    par = [-1, 0] + [0] * (n - 2)
    for i in range(2, n):
        j = enden[int(u[i] * len(enden))]
        par[i] = j
        enden.append(j)
        enden.append(i)
    return par


ELTERN = {"gleichverteilt": eltern_gleichverteilt, "rekursiv": eltern_rekursiv, "bevorzugt": eltern_bevorzugt}


def eltern(modell: str, n: int, brng: BlockSplitMix64):
    return ELTERN[modell](n, brng)


def tiefen_aus_eltern(par):
    """Tiefe jedes Knotens; verlangt, dass jeder Elternknoten eine kleinere Nummer hat (rekursiv, bevorzugt) oder die Reihenfolge der Wurzel zuerst."""
    d = [0] * len(par)
    for i in range(1, len(par)):
        d[i] = d[par[i]] + 1
    return d


def tiefen_allgemein(par):
    """Tiefen für beliebige Eltern-Arrays (Wurzel: Eintrag -1), ohne Annahme über die Nummerierung."""
    n = len(par)
    d = [-1] * n
    for start in range(n):
        weg, v = [], start
        while v != -1 and d[v] == -1:
            weg.append(v)
            v = par[v]
        basis = -1 if v == -1 else d[v]
        for w in reversed(weg):
            basis += 1
            d[w] = basis
    return d


def kinderzahlen(par):
    k = [0] * len(par)
    for v in par:
        if v >= 0:
            k[v] += 1
    return k


# ---------------------------------------------------------------------------------------------------------------------- Kennzahlen eines Zufallsbaums

def stat_gleichverteilt(n: int, brng: BlockSplitMix64) -> BaumStat:
    """Höhe, Tiefen und Blätter ohne Eltern-Array (schnell, für n bis 10⁵): Wurzel n-1; Blätter = Knoten außer der Wurzel, die nicht im Code stehen."""
    if n <= 2:
        return _stat(tiefen_aus_code([], n), 1)      # n = 1: die Wurzel ist das einzige Blatt; n = 2: Knoten 0 ist das Blatt
    code = brng.below(n - 2, n).astype(np.int64)
    tiefen = tiefen_aus_code(code.tolist(), n)
    vorkommen = np.bincount(code, minlength=n)
    blaetter = int(np.count_nonzero(vorkommen[: n - 1] == 0))
    return _stat(tiefen, blaetter)


def stat_rekursiv(n: int, brng: BlockSplitMix64) -> BaumStat:
    par = eltern_rekursiv(n, brng)
    tiefen = tiefen_aus_eltern(par)
    return _stat(tiefen, 1 if n == 1 else n - len(set(par[1:])))


def stat_bevorzugt(n: int, brng: BlockSplitMix64) -> BaumStat:
    par = eltern_bevorzugt(n, brng)
    tiefen = tiefen_aus_eltern(par)
    return _stat(tiefen, 1 if n == 1 else n - len(set(par[1:])))


STAT = {"gleichverteilt": stat_gleichverteilt, "rekursiv": stat_rekursiv, "bevorzugt": stat_bevorzugt}


def stat(modell: str, n: int, brng: BlockSplitMix64) -> BaumStat:
    return STAT[modell](n, brng)
