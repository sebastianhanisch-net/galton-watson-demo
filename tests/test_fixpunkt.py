"""Aussterbewahrscheinlichkeit q: Handrechnung, Gegenproben (Formel, Polynomwurzeln, brentq), Fehlerfinder und Sätze."""

import math
from fractions import Fraction

import numpy as np
import pytest

import gwa_fixpunkt as F
import gwa_verteilung as V


def test_handbeispiel_q_ein_drittel_und_erste_iterierte(mini):
    fp = F.fixpunkt(mini)
    assert fp.q == pytest.approx(1 / 3, abs=1e-13) and fp.regel == "Iteration"
    p = [Fraction(1, 10), Fraction(6, 10), Fraction(3, 10)]
    assert V.pgf(p, Fraction(0)) == Fraction(1, 10)                      # P(Generation 1 leer)
    assert V.pgf(p, V.pgf(p, Fraction(0))) == Fraction(163, 1000)         # P(Generation 2 leer)
    it = F.iterierte(mini, 2)
    assert it[0] == 0.0 and it[1] == pytest.approx(0.1) and it[2] == pytest.approx(0.163)


def test_iterierte_steigen_monoton_und_bleiben_unter_q(mini):
    it = F.iterierte(mini, 400)
    assert all(b >= a for a, b in zip(it, it[1:]))
    assert all(x < 1 / 3 + 1e-12 for x in it)


@pytest.mark.parametrize("m", [1.1, 1.5, 2.0, 3.0])
def test_poisson_gegen_lambert_w(m):
    sp = pytest.importorskip("scipy.special")
    # Poisson(m): q = −W(−m e^{−m}) / m auf dem Hauptzweig (zweites Verfahren, nicht die Iteration der Demo)
    w = sp.lambertw(-m * math.exp(-m), 0).real
    assert F.fixpunkt(V.poisson(m)).q == pytest.approx(-w / m, abs=1e-12)


def test_binomial_zwei_gegen_formel_und_binomial_drei_gegen_polynomwurzeln():
    assert F.fixpunkt(V.binomial(2, 0.6)).q == pytest.approx((0.4 / 0.6) ** 2, abs=1e-12)
    wurzeln = np.roots([0.4**3, 3 * 0.4**2 * 0.6, 3 * 0.4 * 0.6**2 - 1, 0.6**3])           # (0,6 + 0,4 s)^3 = s
    reell = sorted(float(r.real) for r in wurzeln if abs(r.imag) < 1e-9 and -1e-9 <= r.real <= 1 + 1e-9)
    assert reell[0] == pytest.approx(F.fixpunkt(V.binomial(3, 0.4)).q, abs=1e-12) and reell[-1] == pytest.approx(1.0)


def test_geometrisch_q_ist_ein_durch_m_nur_hier():
    """Fehlerfinder „q = 1/m“: stimmt nur für die geometrische Verteilung."""
    assert F.fixpunkt(V.geometrisch(0.6)).q == pytest.approx(1 / 1.5, abs=1e-12)          # m = 1,5
    assert F.fixpunkt(V.poisson(2.0)).q == pytest.approx(0.2031878700, abs=1e-9)
    assert abs(F.fixpunkt(V.poisson(2.0)).q - 1 / 2.0) > 0.29
    assert abs(F.fixpunkt(V.binomial(2, 0.6)).q - 1 / 1.2) > 0.38


def test_zweipunkt_formel_und_brentq():
    opt = pytest.importorskip("scipy.optimize")
    v = V.zweipunkt(2, 0.6)                                                                # 0 oder 2 Kinder: q = (1−p)/p
    assert F.fixpunkt(v).q == pytest.approx(0.4 / 0.6, abs=1e-12)
    for v in (V.poisson(1.2), V.binomial(3, 0.4), V.geometrisch(6 / 11), V.zweipunkt(100, 0.5), V.eigene((10, 30, 30, 20, 10))):
        wurzel = opt.brentq(lambda s, v=v: V.pgf(v.pmf, s) - s, 0.0, 1.0 - 1e-6, xtol=1e-14)    # f(0) > 0 und f(1−ε) < 1−ε wegen m > 1
        assert F.fixpunkt(v).q == pytest.approx(wurzel, abs=1e-9), v.name


def test_start_bei_eins_bleibt_bei_eins_fehlerfinder(mini):
    """Eine Iteration ab 1 (statt ab 0) bleibt in exakter Rechnung bei 1 und findet 1/3 nie."""
    p = [Fraction(1, 10), Fraction(6, 10), Fraction(3, 10)]
    s = Fraction(1)
    for _ in range(50):
        s = V.pgf(p, s)
    assert s == 1 and abs(F.fixpunkt(mini).q - 1.0) > 0.6


def test_nullzwei_gegenfall_mittel_50_und_q_knapp_ueber_ein_halb():
    v = V.zweipunkt(100, 0.5)
    q = F.fixpunkt(v).q
    assert v.mittel == 50.0 and q == pytest.approx(0.5, abs=1e-15)      # der Überschuss 2^-101 liegt unter der Gleitkommagenauigkeit
    # exakt: f(1/2) − 1/2 = 2^-101
    p = [Fraction(1, 2)] + [Fraction(0)] * 99 + [Fraction(1, 2)]
    assert V.pgf(p, Fraction(1, 2)) - Fraction(1, 2) == Fraction(1, 2) ** 101


def test_seltener_grosser_wurf_q_ist_fast_eins():
    v = V.zweipunkt(100, 0.012)
    assert v.mittel == pytest.approx(1.2) and F.fixpunkt(v).q == pytest.approx(0.9962, abs=5e-5)


def test_saetze_kritisch_unterkritisch_und_ohne_kinderlose():
    f1 = F.fixpunkt(V.poisson(0.9))
    assert f1.q == 1.0 and f1.regel == "m <= 1" and f1.schritte is None
    assert F.fixpunkt(V.poisson(1.0)).q == 1.0
    assert F.fixpunkt(V.eigene((0, 0, 100, 0, 0))).q == 0.0                                   # P(0) = 0, nie aus
    f_eins = F.fixpunkt(V.eigene((0, 100, 0, 0, 0)))                                           # P(1) = 1: Mittel 1 und q = 0 (nicht 1)
    assert f_eins.q == 0.0 and f_eins.regel == "p0 = 0"
    assert F.fixpunkt(V.eigene((0, 80, 20, 0, 0))).q == 0.0


def test_ein_individuum_mit_wahrscheinlichkeit_eins_kinderlos():
    f = F.fixpunkt(V.eigene((1, 0, 0, 0, 0)))
    assert f.q == 1.0


def test_abbruchgrenze_c_folgt_aus_q():
    for q in (0.2031878, 0.4444444, 0.8238658, 0.9610423):
        c = F.abbruchgrenze(q)
        assert q**c <= 1e-6 < q ** (c - 1)
    assert F.abbruchgrenze(0.0) == 1
    assert F.abbruchgrenze(0.5) == 20 and F.abbruchgrenze(0.8238658) == 72
    with pytest.raises(ValueError):
        F.abbruchgrenze(1.0)


def test_generationsgrenze_g():
    assert F.generationsgrenze(0.5) == 400 and F.generationsgrenze(1.0) == 400 and F.generationsgrenze(1.1) == 400
    assert F.generationsgrenze(1.01) == 4000 and F.generationsgrenze(1.02) == 2000 and F.generationsgrenze(2.0) == 400
    assert F.generationsgrenze(1.0 + 1e-13) == 400


def test_kritisch_geometrisch_halb_exakt_k_durch_k_plus_eins():
    """Geometrisch(a = 1/2): f(s) = (1−a)/(1−as), f^k(0) = k/(k+1) (exakt in Brüchen, per Induktion von Hand)."""
    s = Fraction(0)
    for k in range(1, 61):
        s = (1 - Fraction(1, 2)) / (1 - Fraction(1, 2) * s)
        assert s == Fraction(k, k + 1)
    it = F.iterierte(V.geometrisch(0.5), 60)
    assert it[60] == pytest.approx(60 / 61, abs=1e-12)


def test_kritisch_poisson_eins_exakte_werte_der_simulationsgrenze():
    it = F.iterierte(V.poisson(1.0), 1000)
    assert it[5] == pytest.approx(0.73192, abs=5e-6)
    assert it[200] == pytest.approx(0.990175, abs=5e-7)
    assert 1 - it[1000] > 1e-3


def test_kritisch_naeherung_naehert_sich_von_unten():
    for v in (V.poisson(1.0), V.binomial(2, 0.5), V.geometrisch(0.5)):
        it = F.iterierte(v, 1000)
        r100 = (1 - it[100]) * 100 * v.varianz / 2
        r1000 = (1 - it[1000]) * 1000 * v.varianz / 2
        assert 0.9 < r100 < 1.0 and 0.98 < r1000 < 1.0 and r1000 > r100, v.name


def test_iteration_nicht_konvergiert_nahe_eins_wirft(monkeypatch):
    monkeypatch.setattr(F, "MAX_SCHRITTE", 10)
    with pytest.raises(RuntimeError):
        F.fixpunkt(V.poisson(1.05))
