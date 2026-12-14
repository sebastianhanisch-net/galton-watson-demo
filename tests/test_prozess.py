"""Simulation der Verzweigungsprozesse: Orakel ist eine skalare Neuumsetzung mit derselben Zufallsfolge, dazu Zweige, Zählregeln und Statistik."""

import bisect
import itertools
import math

import numpy as np
import pytest

import gwa_prozess as P
import gwa_verteilung as V
from gwa_block import BlockSplitMix64
from gwa_fixpunkt import abbruchgrenze, fixpunkt, generationsgrenze
from gwa_rng import SplitMix64


def _skalar(v, R, G, cap, seed):
    """Orakel: derselbe Ablauf mit der skalaren Vorlage (Generation für Generation, Läufe in Reihenfolge, je Individuum ein Wurf)."""
    cdf = list(itertools.accumulate(v.pmf))
    cdf[-1] = 2.0
    r = SplitMix64(seed)
    z = [1] * R
    alive = list(range(R))
    gen_aus = [0] * R
    ueb = 0
    for g in range(1, G + 1):
        neu = {}
        for i in alive:
            neu[i] = sum(bisect.bisect_right(cdf, r.random()) for _ in range(z[i]))
        rest = []
        for i in alive:
            if neu[i] == 0:
                gen_aus[i] = g
            elif neu[i] >= cap:
                ueb += 1
            else:
                z[i] = neu[i]
                rest.append(i)
        alive = rest
    aus = sum(1 for x in gen_aus if x)
    return gen_aus, aus, ueb, R - aus - ueb


@pytest.mark.parametrize("v,G,cap", [(V.poisson(1.2), 40, 30), (V.binomial(2, 0.6), 30, 18), (V.poisson(1.0), 25, P.CAP_KEIN), (V.geometrisch(6 / 11), 50, 76), (V.zweipunkt(3, 0.4), 30, 12)])
def test_vektorisierte_simulation_gleich_skalarer_neuumsetzung(v, G, cap):
    sim = P.simuliere(v, 150, G, cap, BlockSplitMix64(99))
    gen_aus, aus, ueb, unent = _skalar(v, 150, G, cap, 99)
    assert sim.gen_aus.tolist() == gen_aus
    assert (sim.ausgestorben, sim.ueberlebt, sim.unentschieden) == (aus, ueb, unent)


def test_ausgang_summe_ist_r_und_ausgestorben_bis_zaehlt_kumulativ():
    sim = P.simuliere(V.poisson(1.2), 1000, 60, 37, BlockSplitMix64(1))
    assert sim.ausgestorben + sim.ueberlebt + sim.unentschieden == 1000
    bis = [sim.ausgestorben_bis(k) for k in range(0, 61)]
    assert bis[0] == 0 and bis[-1] == sim.ausgestorben and all(b >= a for a, b in zip(bis, bis[1:]))
    assert sim.anteil_bis(60) == sim.ausgestorben / 1000


def test_zweig_alle_kinderlos_sterben_in_generation_eins():
    v = V.eigene((1, 0, 0, 0, 0))
    sim = P.simuliere(v, 50, 10, P.CAP_KEIN, BlockSplitMix64(1))
    assert sim.ausgestorben == 50 and sim.gen_aus.tolist() == [1] * 50 and sim.ausgestorben_bis(0) == 0 and sim.ausgestorben_bis(1) == 50


def test_zweig_aussterben_wird_vor_dem_abbruch_geprueft():
    """Mit cap = 0 wäre jede Generation „groß genug“; ein leerer Lauf muss trotzdem als ausgestorben zählen."""
    sim = P.simuliere(V.eigene((1, 0, 0, 0, 0)), 20, 5, 0, BlockSplitMix64(1))
    assert (sim.ausgestorben, sim.ueberlebt) == (20, 0)


def test_zweig_nie_aussterben_alle_erreichen_c_eins():
    sim = P.simuliere(V.eigene((0, 0, 100, 0, 0)), 30, 10, 1, BlockSplitMix64(1))     # q = 0, C = 1: nach einer Generation überlebt
    assert (sim.ausgestorben, sim.ueberlebt, sim.unentschieden) == (0, 30, 0)


def test_zweig_genau_ein_kind_bleibt_unentschieden():
    sim = P.simuliere(V.eigene((0, 100, 0, 0, 0)), 40, 12, 5, BlockSplitMix64(1))
    assert (sim.ausgestorben, sim.ueberlebt, sim.unentschieden) == (0, 0, 40)


def test_zweig_abbruch_wird_inklusive_erreicht():
    """Genau 2 Kinder je Individuum: Generation g hat 2^g Individuen; bei cap = 8 wird in g = 3 genau 8 erreicht (>=, nicht >)."""
    sim = P.simuliere(V.eigene((0, 0, 100, 0, 0)), 5, 10, 8, BlockSplitMix64(1))
    assert sim.ueberlebt == 5
    sim2 = P.simuliere(V.eigene((0, 0, 100, 0, 0)), 5, 2, 8, BlockSplitMix64(1))          # bis g = 2 sind es erst 4: unentschieden
    assert (sim2.ueberlebt, sim2.unentschieden) == (0, 5)


def test_g_null_und_r_eins_randfaelle():
    sim = P.simuliere(V.poisson(1.1), 1, 0, 5, BlockSplitMix64(1))
    assert (sim.ausgestorben, sim.ueberlebt, sim.unentschieden) == (0, 0, 1)
    sim = P.simuliere(V.poisson(0.5), 1, 400, P.CAP_KEIN, BlockSplitMix64(3))
    assert sim.R == 1 and sim.ausgestorben + sim.ueberlebt + sim.unentschieden == 1


@pytest.mark.parametrize("v", [V.poisson(1.1), V.poisson(2.0), V.binomial(2, 0.6), V.binomial(3, 0.4), V.geometrisch(6 / 11), V.zweipunkt(2, 0.6), V.zweipunkt(100, 0.5)])
def test_anteil_ausgestorben_nahe_q_mit_standardfehler(v):
    fp, sim = P.simuliere_standard(v, 20000, 4242)
    q = fp.q
    z = (sim.ausgestorben / 20000 - q) / math.sqrt(q * (1 - q) / 20000)
    assert abs(z) < 4 and sim.unentschieden == 0, (v.name, z)
    assert sim.cap == abbruchgrenze(q) and sim.G == generationsgrenze(v.mittel)


def test_unterkritisch_alle_ausgestorben_und_kritisch_nicht():
    fp, sim = P.simuliere_standard(V.poisson(0.9), 5000, 5)
    assert fp.q == 1.0 and sim.ausgestorben == 5000 and sim.cap == P.CAP_KEIN
    fp, sim = P.simuliere_standard(V.poisson(1.0), 5000, 5, G=200)
    assert 0.97 < sim.ausgestorben / 5000 < 0.995 and sim.unentschieden == 5000 - sim.ausgestorben


def test_ohne_kinderlose_stirbt_nie_einer_aus():
    fp, sim = P.simuliere_standard(V.eigene((0, 80, 20, 0, 0)), 5000, 6)
    assert fp.q == 0.0 and sim.cap == 1 and sim.ueberlebt == 5000 and sim.ausgestorben == 0


def test_kritisch_kurve_gegen_exakt_in_jeder_generation():
    from gwa_fixpunkt import iterierte
    v = V.poisson(1.0)
    sim = P.simuliere(v, 20000, 50, P.CAP_KEIN, BlockSplitMix64(8))
    ex = iterierte(v, 50)
    for k in (1, 2, 5, 10, 25, 50):
        se = math.sqrt(ex[k] * (1 - ex[k]) / 20000)
        assert abs(sim.anteil_bis(k) - ex[k]) < 4 * se, k


def test_gesamtgroesse_gegen_skalares_orakel():
    v = V.poisson(0.9)
    cdf = list(itertools.accumulate(v.pmf))
    cdf[-1] = 2.0
    r = SplitMix64(11)
    R, cmax = 80, 60
    z = [1] * R
    tot = [1] * R
    zens = [False] * R
    alive = list(range(R))
    while alive:
        neu = {i: sum(bisect.bisect_right(cdf, r.random()) for _ in range(z[i])) for i in alive}
        rest = []
        for i in alive:
            tot[i] += neu[i]
            if neu[i] == 0:
                continue
            if tot[i] >= cmax:
                zens[i] = True
                continue
            z[i] = neu[i]
            rest.append(i)
        alive = rest
    n, zensiert = P.gesamtgroesse(v, R, cmax, BlockSplitMix64(11))
    assert n.tolist() == tot and zensiert.tolist() == zens


def test_gesamtgroesse_binaer_gegen_katalan_formel():
    """0 oder 2 Kinder (P(2) = p): P(N = 2k+1) = Catalan(k) p^k (1−p)^(k+1), gerade Größen kommen nie vor."""
    p = 0.45
    n, zens = P.gesamtgroesse(V.zweipunkt(2, p), 40000, 10**6, BlockSplitMix64(12))
    assert not zens.any() and (n % 2 == 1).all()
    for k in range(0, 4):
        erwartet = math.comb(2 * k, k) // (k + 1) * p**k * (1 - p) ** (k + 1)
        h = np.count_nonzero(n == 2 * k + 1) / 40000
        assert abs(h - erwartet) < 4 * math.sqrt(erwartet * (1 - erwartet) / 40000), k


def test_gesamtgroesse_gegen_borel_verteilung():
    mu = 0.5
    n, _ = P.gesamtgroesse(V.poisson(mu), 40000, 10**6, BlockSplitMix64(13))
    for k in (1, 2, 3, 4):
        erwartet = math.exp(-mu * k) * (mu * k) ** (k - 1) / math.factorial(k)
        h = np.count_nonzero(n == k) / 40000
        assert abs(h - erwartet) < 4 * math.sqrt(erwartet * (1 - erwartet) / 40000), k
    assert fixpunkt(V.poisson(mu)).q == 1.0


def test_untergrenze_fuer_live_simulation_ist_festgelegt():
    assert P.M_MIN_LIVE == 1.005 and P.R_MAX == 20000
