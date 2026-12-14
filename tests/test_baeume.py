"""Zufallsbäume: gültige Bäume, Kennzahlen gegen Eltern-Arrays, Verteilungen gegen die exakte Rechnung, Randfälle n = 1, 2, 3."""

import math
from collections import Counter

import pytest

import gwa_baeume as BA
import gwa_messung as M
from gwa_block import BlockSplitMix64
from gwa_rng import SplitMix64


def _ist_baum_mit_wurzel_0(par):
    n = len(par)
    if par[0] != -1 or any(p == -1 for p in par[1:]):
        return False
    d = BA.tiefen_allgemein(par)
    return all(x >= 0 for x in d) and sum(1 for p in par if p >= 0) == n - 1


@pytest.mark.parametrize("modell", BA.MODELLE)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 10, 200])
def test_jeder_erzeugte_baum_ist_ein_wurzelbaum(modell, n):
    for seed in range(5):
        par = BA.eltern(modell, n, BlockSplitMix64(seed))
        assert len(par) == n and par.count(-1) == 1 and _ist_baum_mit_wurzel_0(par), (modell, n, seed)


def test_rekursiv_elternknoten_ist_ein_frueherer_knoten_nie_der_knoten_selbst():
    """Fehlerfinder „Elternwahl inklusive sich selbst“: Knoten i wählt in 0..i−1."""
    for seed in range(20):
        par = BA.eltern_rekursiv(60, BlockSplitMix64(seed))
        assert all(0 <= par[i] < i for i in range(1, 60))
    # jeder Elternwert kommt vor: bei Knoten 1 ist die Wahl erzwungen
    assert all(BA.eltern_rekursiv(5, BlockSplitMix64(s))[1] == 0 for s in range(20))


def test_bevorzugt_startkante_und_elternwahl():
    for seed in range(20):
        par = BA.eltern_bevorzugt(50, BlockSplitMix64(seed))
        assert par[0] == -1 and par[1] == 0 and all(0 <= par[i] < i for i in range(2, 50))


def test_bevorzugt_n4_verteilung_gegen_handrechnung():
    """Exakt von Hand: p2 ∈ {0,1} je 1/2; danach Kantenenden [0,1,p2,2] mit Grad-Gewichten. P(p2,p3): (0,0)=1/4, (0,1)=(0,2)=1/8, (1,1)=1/4, (1,0)=(1,2)=1/8."""
    erwartet = {(0, 0): 0.25, (0, 1): 0.125, (0, 2): 0.125, (1, 0): 0.125, (1, 1): 0.25, (1, 2): 0.125}
    brng = BlockSplitMix64(404)
    N = 24000
    zaehler = Counter()
    for _ in range(N):
        par = BA.eltern_bevorzugt(4, brng)
        zaehler[(par[2], par[3])] += 1
    assert set(zaehler) == set(erwartet)
    for k, p in erwartet.items():
        assert abs(zaehler[k] / N - p) < 4 * math.sqrt(p * (1 - p) / N), k


def test_tiefen_aus_eltern_gleich_allgemein():
    for modell in ("rekursiv", "bevorzugt"):
        for seed in range(10):
            par = BA.eltern(modell, 80, BlockSplitMix64(seed))
            assert BA.tiefen_aus_eltern(par) == BA.tiefen_allgemein(par)


def test_tiefen_allgemein_ohne_annahme_ueber_die_nummern():
    par = [-1, 3, 3, 0]          # Wurzel 0, Kind 3, dessen Kinder 1 und 2
    assert BA.tiefen_allgemein(par) == [0, 2, 2, 1]
    assert BA.kinderzahlen(par) == [1, 0, 0, 2]


@pytest.mark.parametrize("modell", BA.MODELLE)
def test_stat_gleich_kennzahlen_aus_dem_eltern_array(modell):
    """Die schnellen Kennzahlen (stat_*) und die aus dem Eltern-Array derselben Zufallsfolge stimmen überein."""
    for n in (3, 4, 7, 50, 333):
        for seed in range(4):
            s = BA.stat(modell, n, BlockSplitMix64(seed))
            par = BA.eltern(modell, n, BlockSplitMix64(seed))
            d = BA.tiefen_allgemein(par)
            k = BA.kinderzahlen(par)
            assert (s.hoehe, s.tiefe_summe, s.blaetter) == (max(d), sum(d), sum(1 for x in k if x == 0)), (modell, n, seed)
            assert s.n == n and s.mittlere_tiefe == sum(d) / n and s.blattanteil == s.blaetter / n


@pytest.mark.parametrize("modell", BA.MODELLE)
def test_randfaelle_n1_und_n2(modell):
    s1 = BA.stat(modell, 1, BlockSplitMix64(1))
    assert (s1.n, s1.hoehe, s1.tiefe_summe, s1.blaetter) == (1, 0, 0, 1)
    s2 = BA.stat(modell, 2, BlockSplitMix64(1))
    assert (s2.n, s2.hoehe, s2.tiefe_summe, s2.blaetter) == (2, 1, 1, 1)


def test_n3_hoehen_bei_gleichverteilung_zwei_drittel_hoehe_eins():
    """Drei beschriftete Bäume auf 3 Knoten (Pfade); Wurzel ist der Knoten 2: Höhe 1 beim Pfad mit Mitte 2, sonst 2. Also P(Höhe 1) = 1/3."""
    brng = BlockSplitMix64(9)
    hs = Counter(BA.stat_gleichverteilt(3, brng).hoehe for _ in range(12000))
    assert set(hs) == {1, 2} and abs(hs[1] / 12000 - 1 / 3) < 4 * math.sqrt(2 / 9 / 12000)


def test_gleichverteilt_n4_alle_16_baeume_gleich_haeufig():
    brng = BlockSplitMix64(31)
    N = 16000
    c = Counter()
    for _ in range(N):
        par = BA.eltern_gleichverteilt(4, brng)
        c[frozenset((min(i, p), max(i, p)) for i, p in enumerate(par) if p >= 0)] += 1
    assert len(c) == 16
    chi2 = sum((x - N / 16) ** 2 / (N / 16) for x in c.values())
    assert chi2 < 37.7            # 15 Freiheitsgrade, p = 0,001


def test_gleichverteilt_n5_alle_125_baeume_gleich_haeufig():
    brng = BlockSplitMix64(32)
    N = 12500
    c = Counter()
    for _ in range(N):
        par = BA.eltern_gleichverteilt(5, brng)
        c[frozenset((min(i, p), max(i, p)) for i, p in enumerate(par) if p >= 0)] += 1
    assert len(c) == 125
    chi2 = sum((x - N / 125) ** 2 / (N / 125) for x in c.values())
    assert chi2 < 178.0           # 124 Freiheitsgrade, p ≈ 0,001 (Schwelle gegen scipy geprüft in test_oracle_galton_watson.py)


@pytest.mark.parametrize("modell,n,erwartung", [("gleichverteilt", 7, 64243 / 16807), ("rekursiv", 7, 2129 / 720), ("gleichverteilt", 4, 37 / 16), ("rekursiv", 4, 2.0)])
def test_mittlere_hoehe_kleiner_baeume_gegen_exakte_bruchrechnung(modell, n, erwartung):
    s = M.hoehen_stichprobe(modell, n, 20000, 5150 + n)
    k = M.hoehen_kennzahlen(s)
    assert abs(k["hoehe"] - erwartung) < 4 * k["hoehe_se"], (modell, n, k["hoehe"], erwartung)


def test_rekursiv_mittlere_tiefe_und_blattanteil_gegen_formel():
    n = 50
    s = M.hoehen_stichprobe("rekursiv", n, 4000, 77)
    k = M.hoehen_kennzahlen(s)
    assert abs(k["tiefe"] - (sum(1 / j for j in range(1, n + 1)) - 1)) < 4 * k["tiefe_se"]
    assert abs(k["blattanteil"] - 0.5) < 4 * k["blattanteil_se"]


def test_gleichverteilt_blattanteil_gegen_formel():
    n = 40
    s = M.hoehen_stichprobe("gleichverteilt", n, 4000, 78)
    k = M.hoehen_kennzahlen(s)
    assert abs(k["blattanteil"] - M.blattanteil_gleichverteilt_exakt(n)) < 4 * k["blattanteil_se"]


def test_blattanteil_formel_handwerte():
    assert M.blattanteil_gleichverteilt_exakt(2) == pytest.approx(0.5)               # 1 Blatt von 2 Knoten (Wurzel zählt nicht)
    assert M.blattanteil_gleichverteilt_exakt(3) == pytest.approx(2 * (2 / 3) / 3)   # 4/9
    assert M.tiefe_rekursiv_exakt(3) == pytest.approx(1 + 1 / 2 + 1 / 3 - 1)         # H_3 − 1 = 5/6: Knoten 1 Tiefe 1, Knoten 2 Tiefe 1 oder 2 je 1/2: (0+1+1,5)/3


def test_stat_ist_vom_skalaren_zufall_unabhaengig_reproduzierbar():
    a = BA.stat("rekursiv", 500, BlockSplitMix64(3))
    b = BA.stat("rekursiv", 500, BlockSplitMix64(3))
    c = BA.stat("rekursiv", 500, BlockSplitMix64(4))
    assert a == b and a != c
    r = SplitMix64(3)
    assert BlockSplitMix64.aus(r).u64(1).tolist() == [SplitMix64(3).next_u64()]
