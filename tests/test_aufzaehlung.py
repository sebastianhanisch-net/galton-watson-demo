"""Exakte Rechnung: Aufzählungen (zwei Wege zur gleichverteilten Höhe), Łukasiewicz-Folgen, Borel-Verteilung, erzeugende Funktion der Höhe. Alles in Brüchen, wo es geht."""

import itertools
import math
from fractions import Fraction

import pytest

import gwa_aufzaehlung as AU


def test_handwerte_n3_und_n4_von_hand():
    """n = 3: drei Pfade; Wurzel 2 (Mitte → Höhe 1, sonst 2): E = 5/3. n = 4: 16 Bäume (4 Sterne, 12 Pfade); Wurzel 3: Stern um 3 Höhe 1, Stern sonst Höhe 2, Pfad Höhe 2 oder 3; E = 37/16."""
    d3 = AU.hoehenverteilung_gleichverteilt(3)
    assert d3 == {1: Fraction(1, 3), 2: Fraction(2, 3)} and AU.erwartung(d3) == Fraction(5, 3)
    d4 = AU.hoehenverteilung_gleichverteilt(4)
    # Stern um 3: 1 Baum, Höhe 1; Sterne um 0, 1, 2: 3 Bäume, Höhe 2; Pfade: 12, davon Wurzel 3 am Ende (6 Pfade, Höhe 3) oder innen (6 Pfade, Höhe 2)
    assert d4 == {1: Fraction(1, 16), 2: Fraction(9, 16), 3: Fraction(6, 16)} and AU.erwartung(d4) == Fraction(37, 16)
    r3 = AU.hoehenverteilung_rekursiv(3)
    assert r3 == {1: Fraction(1, 2), 2: Fraction(1, 2)} and AU.erwartung(r3) == Fraction(3, 2)
    r4 = AU.hoehenverteilung_rekursiv(4)
    assert AU.erwartung(r4) == 2 and sum(r4.values()) == 1


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_zwei_wege_zur_gleichverteilten_hoehe_pruefer_gegen_elternfunktionen(n):
    """Zweiter Weg ohne Prüfer-Code: alle Elternfunktionen ohne Kreis (Wurzel 0) sind alle n^(n−2) Wurzelbäume mit fester Wurzel."""
    assert AU.hoehenverteilung_zweiter_weg(n) == AU.hoehenverteilung_gleichverteilt(n)


def test_wurzel_ist_gleichgueltig_gegen_die_aufzaehlung_aller_bäume_n6():
    """Die Höhenverteilung hängt nicht vom Namen der Wurzel ab (Aufzählung aller Prüfer-Codes, Wurzel Knoten n−1 gegen Wurzel Knoten 0)."""
    from gwa_baeume import tiefen_allgemein
    from gwa_pruefer import eltern_aus_code

    n = 6
    zaehler_ende, zaehler_null = {}, {}
    for code in itertools.product(range(n), repeat=n - 2):
        par = eltern_aus_code(list(code), n)
        kanten = [(i, p) for i, p in enumerate(par) if p >= 0]
        adj = {i: [] for i in range(n)}
        for a, b in kanten:
            adj[a].append(b)
            adj[b].append(a)
        for wurzel, ziel in ((n - 1, zaehler_ende), (0, zaehler_null)):
            par2 = [-1] * n
            stapel, gesehen = [wurzel], {wurzel}
            while stapel:
                v = stapel.pop()
                for w in adj[v]:
                    if w not in gesehen:
                        gesehen.add(w)
                        par2[w] = v
                        stapel.append(w)
            h = max(tiefen_allgemein(par2))
            ziel[h] = ziel.get(h, 0) + 1
    assert zaehler_ende == zaehler_null and sum(zaehler_ende.values()) == n ** (n - 2)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_poisson_eins_bedingt_hat_dieselbe_hoehenverteilung_wie_gleichverteilt(n):
    assert AU.hoehenverteilung_poisson1_bedingt(n) == AU.hoehenverteilung_gleichverteilt(n)


@pytest.mark.parametrize("n,erwartet", [(3, "5/3"), (4, "37/16"), (7, "64243/16807")])
def test_erwartete_hoehe_gleichverteilt_exakter_bruch(n, erwartet):
    assert str(AU.erwartung(AU.hoehenverteilung_gleichverteilt(n))) == erwartet


def test_erwartete_hoehe_rekursiv_n7_und_dezimalwerte():
    assert str(AU.erwartung(AU.hoehenverteilung_rekursiv(7))) == "2129/720"
    assert float(AU.erwartung(AU.hoehenverteilung_gleichverteilt(7))) == pytest.approx(3.8224, abs=5e-5)
    assert float(AU.erwartung(AU.hoehenverteilung_rekursiv(7))) == pytest.approx(2.9569, abs=5e-5)


def test_summe_der_gewichte_ist_n_hoch_n_minus_1_durch_n_fakultaet():
    """Σ über alle ebenen Bäume mit n Knoten von 1/Π kᵢ! = n^(n−1)/n! (Zähl-Identität; zweite Rechnung mit der Cayley-Formel)."""
    for n in range(1, 8):
        assert AU.summe_gewichte_poisson1(n) == Fraction(n ** (n - 1), math.factorial(n))


def test_anzahl_ebener_baeume_ist_catalan_und_binaer_nur_nullzwei():
    catalan = [1, 1, 2, 5, 14, 42, 132]
    for n in range(1, 8):
        assert sum(1 for _ in AU.lukasiewicz_folgen(n)) == catalan[n - 1]
    # nur 0 oder 2 Kinder: ebene Binärbäume mit n Knoten gibt es nur für ungerades n, Zahl = Catalan((n−1)/2)
    assert [sum(1 for _ in AU.lukasiewicz_folgen(n, erlaubt={0, 2})) for n in range(1, 8)] == [1, 0, 1, 0, 2, 0, 5]


def test_lukasiewicz_folgen_sind_gueltig_und_ebene_hoehe_handwerte():
    for f in AU.lukasiewicz_folgen(6):
        assert len(f) == 6 and sum(f) == 5 and all(sum(f[: i + 1]) >= i + 1 for i in range(5))
    assert AU.ebene_hoehe((0,)) == 0 and AU.ebene_hoehe((1, 0)) == 1 and AU.ebene_hoehe((2, 0, 0)) == 1 and AU.ebene_hoehe((1, 1, 0)) == 2
    assert AU.ebene_hoehe((2, 1, 0, 0)) == 2 and AU.ebene_hoehe((2, 0, 1, 0)) == 2


@pytest.mark.parametrize("n,erwartet", [(100, 21.7956), (300, 39.9594)])
def test_exakte_hoehe_aus_erzeugenden_funktionen_gegen_wert_der_vormessung(n, erwartet):
    e, kum = AU.hoehe_gleichverteilt_exakt(n)
    assert e == pytest.approx(erwartet, abs=5e-5)
    assert all(b >= a for a, b in zip(kum, kum[1:])) and kum[-1] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_exakte_hoehe_gegen_aufzaehlung_in_bruechen(n):
    e, kum = AU.hoehe_gleichverteilt_exakt(n)
    d = AU.hoehenverteilung_gleichverteilt(n)
    assert e == pytest.approx(float(AU.erwartung(d)), abs=1e-12)
    for h in range(len(kum)):
        assert kum[h] == pytest.approx(float(sum(p for hh, p in d.items() if hh <= h)), abs=1e-12)


def test_exakte_hoehe_wertebereich_und_n1():
    e, kum = AU.hoehe_gleichverteilt_exakt(1)
    assert e == pytest.approx(0.0) and kum == [pytest.approx(1.0)]
    for n in (0, 301):
        with pytest.raises(ValueError):
            AU.hoehe_gleichverteilt_exakt(n)
    # Höhe wächst: E(100) < E(300), Quotient zu √(2πn) steigt von 0,87 auf 0,92
    q100 = AU.hoehe_gleichverteilt_exakt(100)[0] / math.sqrt(2 * math.pi * 100)
    q300 = AU.hoehe_gleichverteilt_exakt(300)[0] / math.sqrt(2 * math.pi * 300)
    assert 0.86 < q100 < 0.88 and 0.91 < q300 < 0.93 and q100 < q300


def test_borel_verteilung_gegen_formel_und_katalan():
    p = AU.borel_pmf(1.0, 6)
    for n in range(1, 7):
        assert p[n - 1] == pytest.approx(math.exp(-n) * n ** (n - 1) / math.factorial(n), rel=1e-12)
    # Poisson(1): P(N = 1) = e^-1 und P(N = 2) = e^-2 (Wurzel mit genau einem Kind, dann kinderlos: e^-1 · e^-1)
    assert p[0] == pytest.approx(math.exp(-1)) and p[1] == pytest.approx(math.exp(-2))
    # Summe der Borel-Wahrscheinlichkeiten gegen 1 bei μ < 1
    assert sum(AU.borel_pmf(0.9, 4000)) == pytest.approx(1.0, abs=1e-9)


def test_erwartung_gekappt_gegen_summe_der_tails_und_mittel_falle():
    mu = 0.9
    pmf = AU.borel_pmf(mu, 10000)
    ex100 = AU.erwartung_min_borel(mu, 100, pmf)
    direkt = sum(min(n, 100) * pmf[n - 1] for n in range(1, 10001))                # zweite Rechnung: Σ min(n, C) P(N = n) (Rest bei n > 10000 vernachlässigt)
    assert ex100 == pytest.approx(direkt + 100 * (1 - sum(pmf)), abs=1e-9)
    assert AU.erwartung_min_borel(mu, 10000, pmf) == pytest.approx(10.0, abs=0.01)    # E[N] = 1/(1−μ)
    tails = AU.tail_borel(1.0, 20000)
    assert tails[0] == 1.0 and all(a >= b for a, b in zip(tails, tails[1:]))
    # kritisch: E[min(N, C)] wächst etwa wie 2·√(2C/π)
    e1, e4 = AU.erwartung_min_borel(1.0, 1000), AU.erwartung_min_borel(1.0, 4000)
    assert 1.7 < e4 / e1 < 2.1
