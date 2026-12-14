"""Kinderzahl-Verteilungen: Summe 1, Mittel und Varianz gegen die Formel, Abschneiden, Eigene, Fehlerfälle."""

import math
from fractions import Fraction

import pytest

import gwa_verteilung as V


def test_handbeispiel_mittel_varianz_und_pgf_in_bruechen(mini):
    p = [Fraction(1, 10), Fraction(6, 10), Fraction(3, 10)]
    assert V.pgf(p, Fraction(1, 3)) == Fraction(1, 3)
    assert V.pgf(p, Fraction(1)) == 1
    assert V.pgf(p, Fraction(0)) == Fraction(1, 10)
    # Mittel 0,6 + 2·0,3 = 1,2; E[X²] = 0,6 + 4·0,3 = 1,8; Varianz 1,8 − 1,44 = 0,36 (von Hand)
    assert mini.mittel == pytest.approx(1.2) and mini.varianz == pytest.approx(0.36)


@pytest.mark.parametrize("m", [0.5, 0.9, 1.0, 1.2, 2.0, 3.0])
def test_poisson_mittel_varianz_und_summe(m):
    v = V.poisson(m)
    assert math.fsum(v.pmf) == pytest.approx(1.0, abs=1e-15)
    assert v.mittel == pytest.approx(m, abs=1e-12) and v.varianz == pytest.approx(m, abs=1e-12)
    assert v.pmf[0] == pytest.approx(math.exp(-m), rel=1e-12)
    assert len(v.pmf) < V.PMF_MAX


@pytest.mark.parametrize("a", [0.1, 0.5, 0.75, 0.9])
def test_geometrisch_mittel_varianz_formel(a):
    v = V.geometrisch(a)
    assert v.mittel == pytest.approx(a / (1 - a), rel=1e-9) and v.varianz == pytest.approx(a / (1 - a) ** 2, rel=1e-9)
    assert v.pmf[2] == pytest.approx((1 - a) * a**2, rel=1e-12)


def test_binomial_und_zweipunkt():
    v = V.binomial(3, 0.4)
    assert v.pmf == pytest.approx((0.216, 0.432, 0.288, 0.064)) and v.mittel == pytest.approx(1.2)
    z = V.zweipunkt(100, 0.5)
    assert len(z.pmf) == 101 and z.pmf[0] == z.pmf[100] == 0.5 and sum(z.pmf[1:100]) == 0.0 and z.mittel == 50.0
    assert V.zweipunkt(2, 0.6).pmf == pytest.approx((0.4, 0.0, 0.6))


def test_eigene_wird_auf_100_prozent_normiert_und_benannt():
    v = V.eigene((20, 30, 25, 15, 10))
    assert v.pmf == pytest.approx((0.2, 0.3, 0.25, 0.15, 0.1)) and v.mittel == pytest.approx(1.65)      # 0,3 + 2·0,25 + 3·0,15 + 4·0,1
    w = V.eigene((2, 0, 0, 0, 2))
    assert w.pmf == pytest.approx((0.5, 0, 0, 0, 0.5))
    assert "20 / 30 / 25 / 15 / 10 %".replace(" ", "") in v.name.replace(" ", "")


@pytest.mark.parametrize("gewichte", [(0, 0, 0, 0, 0), (1, 2, 3), (-1, 2, 3, 4, 5)])
def test_eigene_lehnt_ungueltiges_ab(gewichte):
    with pytest.raises(ValueError):
        V.eigene(gewichte)


@pytest.mark.parametrize("aufruf", [lambda: V.poisson(0.0), lambda: V.geometrisch(0.0), lambda: V.geometrisch(1.0), lambda: V.binomial(0, 0.5), lambda: V.binomial(2, 1.5),
                                    lambda: V.zweipunkt(0), lambda: V.zweipunkt(2, 1.0), lambda: V.aus_familie("Unbekannt", 1.0)])
def test_ungueltige_parameter_werfen_fehler(aufruf):
    with pytest.raises(ValueError):
        aufruf()


def test_aus_familie_schneidet_binomial_am_hoechstmittel_ab():
    assert V.aus_familie("Binomial(2)", 2.5).mittel == pytest.approx(2.0)
    assert V.aus_familie("Binomial(3)", 3.0).mittel == pytest.approx(3.0)
    assert V.aus_familie("Binomial(2)", 1.2).mittel == pytest.approx(1.2)
    assert V.aus_familie("Geometrisch", 1.2).mittel == pytest.approx(1.2, rel=1e-9)
    assert V.aus_familie("Poisson", 1.2).mittel == pytest.approx(1.2)
    assert V.aus_familie(V.FAMILIEN[4], 9.9, (0, 1, 0, 0, 0)).pmf[1] == 1.0


def test_geschlossene_pgf_gleich_horner_ueber_der_pmf():
    for v in (V.poisson(1.3), V.geometrisch(0.4), V.binomial(3, 0.4), V.zweipunkt(5, 0.3), V.eigene((10, 20, 30, 20, 20))):
        for s in (0.0, 0.3, 0.77, 1.0):
            assert V.pgf_geschlossen(v, s) == pytest.approx(V.pgf(v.pmf, s), abs=1e-12), (v.name, s)


def test_zahlformat_mit_komma():
    assert V._z(1.1) == "1,1" and V._z(2.0) == "2" and V._z(0.0) == "0" and V._z(0.05, 2) == "0,05"
