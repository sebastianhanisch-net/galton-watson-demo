"""Orakel-Tests galton-watson-demo: jede Größe auf einem anderen Rechenweg als dem der Demo (ORACLE-PLAYBOOK).

* Aussterben: Vorwärtsfaltung der Generationen in Brüchen (P(Z_k = 0) ohne erzeugende Funktion), Lambert-W, brentq, Polynomwurzeln, geschlossene Formeln.
* Bäume: networkx (Baum, Abstände von der Wurzel) gegen die Tiefen der Demo; Aufzählung aller Prüfer-Codes und aller Elternvektoren in Brüchen gegen Formeln (H_n − 1, 1/2, (n−1)(1−1/n)^(n−2)).
* Schwellen der Chi-Quadrat-Tests gegen scipy.stats.chi2."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import gwa_aufzaehlung as AU
import gwa_baeume as BA
import gwa_fixpunkt as F
import gwa_pruefer as PR
import gwa_verteilung as V
from gwa_rng import SplitMix64


def _vorwaerts_null(pmf, k):
    """P(Z_1 = 0), …, P(Z_k = 0) durch Vorwärtsfaltung der Generationen (Brüche): keine erzeugende Funktion, nur Falten der Kinderverteilung z-mal."""
    pmf = [Fraction(p) for p in pmf]
    dist = {1: Fraction(1)}
    out = []
    faltung = {0: [Fraction(1)]}      # pmf^{*z}
    for _ in range(k):
        neu = {}
        for z, pz in dist.items():
            for zz in range(1, z + 1):
                if zz not in faltung:
                    prev = faltung[zz - 1]
                    res = [Fraction(0)] * (len(prev) + len(pmf) - 1)
                    for i, a in enumerate(prev):
                        for j, b in enumerate(pmf):
                            res[i + j] += a * b
                    faltung[zz] = res
            for j, c in enumerate(faltung[z]):
                if c:
                    neu[j] = neu.get(j, 0) + pz * c
        dist = neu
        assert sum(dist.values()) == 1
        out.append(dist.get(0, Fraction(0)))
    return out


@pytest.mark.parametrize("v", [V.eigene((20, 30, 25, 15, 10)), V.binomial(2, 0.5), V.zweipunkt(3, 0.4), V.eigene((10, 60, 30, 0, 0))])
def test_p_generation_leer_vorwaerts_gleich_iterierte(v):
    pmf = [Fraction(w).limit_denominator(10**6) for w in v.pmf]
    vorwaerts = _vorwaerts_null(pmf, 4)
    it = F.iterierte(v, 4)
    for k in range(4):
        assert float(vorwaerts[k]) == pytest.approx(it[k + 1], abs=1e-9), (v.name, k + 1)


def test_handbeispiel_vorwaerts_in_bruechen_gleich_hand_werten():
    vorwaerts = _vorwaerts_null([Fraction(1, 10), Fraction(6, 10), Fraction(3, 10)], 2)
    assert vorwaerts == [Fraction(1, 10), Fraction(163, 1000)]


@pytest.mark.parametrize("m", [1.05, 1.1, 1.5, 2.0, 3.0])
def test_poisson_q_gegen_lambert_w(m):
    sp = pytest.importorskip("scipy.special")
    assert F.fixpunkt(V.poisson(m)).q == pytest.approx(-sp.lambertw(-m * math.exp(-m), 0).real / m, abs=1e-12)


def test_q_gegen_brentq_fuer_viele_verteilungen():
    opt = pytest.importorskip("scipy.optimize")
    r = SplitMix64(2026)
    for _ in range(40):
        gew = tuple(r.below(10) for _ in range(5))
        if sum(gew) == 0:
            continue
        v = V.eigene(gew)
        fp = F.fixpunkt(v)
        if v.pmf[0] == 0.0:
            assert fp.q == 0.0
        elif v.mittel <= 1.0 + 1e-12:
            assert fp.q == 1.0
        elif v.mittel > 1.02:
            wurzel = opt.brentq(lambda s: V.pgf(v.pmf, s) - s, 0.0, 1.0 - 1e-9, xtol=1e-14)
            assert fp.q == pytest.approx(wurzel, abs=1e-9), gew


def test_q_gegen_polynomwurzeln_der_eigenen_verteilung():
    v = V.eigene((20, 30, 25, 15, 10))                                   # f(s) − s als Polynom 4. Grades
    koef = list(reversed(v.pmf))
    koef[-2] -= 1.0
    wurzeln = np.roots(koef)
    reell = sorted(float(w.real) for w in wurzeln if abs(w.imag) < 1e-9 and 0.0 <= w.real <= 1.0 + 1e-9)
    assert reell[0] == pytest.approx(F.fixpunkt(v).q, abs=1e-12) and reell[-1] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------------------------------------------------- Bäume

def test_tiefen_gegen_networkx_fuer_zufallsbaeume_aller_regeln():
    nx = pytest.importorskip("networkx")
    from gwa_block import BlockSplitMix64
    for modell in BA.MODELLE:
        for seed in range(5):
            n = 60
            par = BA.eltern(modell, n, BlockSplitMix64(seed))
            g = nx.Graph([(i, p) for i, p in enumerate(par) if p >= 0])
            assert nx.is_tree(g) and g.number_of_nodes() == n
            d = nx.single_source_shortest_path_length(g, par.index(-1))
            assert [d[i] for i in range(n)] == BA.tiefen_allgemein(par), (modell, seed)


def test_prufer_baum_gegen_networkx_baum_und_abstaende():
    nx = pytest.importorskip("networkx")
    r = SplitMix64(11)
    for n in (5, 12, 40):
        for _ in range(10):
            code = [r.below(n) for _ in range(n - 2)]
            eu, ev = PR.decode_schnell(code, n)
            g = nx.from_prufer_sequence(code)
            assert {frozenset(e) for e in g.edges} == {frozenset(e) for e in zip(eu, ev)}
            assert PR.tiefen_aus_code(code, n) == [nx.shortest_path_length(g, v, n - 1) for v in range(n)]


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_rekursiv_mittlere_tiefe_und_blattanteil_exakt_durch_aufzaehlung(n):
    """Alle (n−1)! Elternvektoren: E[Σ Tiefen]/n = H_n − 1 und E[Blätter] = n/2 (n ≥ 2), in Brüchen."""
    tiefe_summe = blaetter = 0
    anzahl = math.factorial(n - 1)
    for ch in itertools.product(*[range(i) for i in range(1, n)]):
        par = [-1] + list(ch)
        d = [0] * n
        for i in range(1, n):
            d[i] = d[par[i]] + 1
        tiefe_summe += sum(d)
        blaetter += n - len(set(ch))
    h_n = sum(Fraction(1, j) for j in range(1, n + 1))
    assert Fraction(tiefe_summe, anzahl * n) == h_n - 1
    assert Fraction(blaetter, anzahl) == Fraction(n, 2)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_gleichverteilt_blattanteil_exakt_durch_aufzaehlung_aller_codes(n):
    """Blätter außer der Wurzel n−1 sind die Knoten 0..n−2, die nicht im Code stehen; E = (n−1)(1−1/n)^(n−2) in Brüchen."""
    summe = 0
    for code in itertools.product(range(n), repeat=n - 2):
        summe += sum(1 for v in range(n - 1) if v not in code)
    erwartet = (n - 1) * (Fraction(n - 1, n)) ** (n - 2)
    assert Fraction(summe, n ** (n - 2)) == erwartet


def test_chi_quadrat_schwellen_der_baumtests_gegen_scipy():
    st = pytest.importorskip("scipy.stats")
    assert 0.0005 < st.chi2.sf(37.7, 15) < 0.0015          # n = 4: 16 Bäume, 15 Freiheitsgrade
    assert 0.0005 < st.chi2.sf(178.0, 124) < 0.002         # n = 5: 125 Bäume, 124 Freiheitsgrade


def test_anzahl_baeume_ist_cayley_ueber_prufer_und_ueber_elternfunktionen():
    for n in (3, 4, 5, 6):
        assert sum(AU.hoehenverteilung_gleichverteilt(n).values()) == 1
        zaehler = sum(1 for _ in itertools.product(range(n), repeat=n - 2))
        assert zaehler == n ** (n - 2)


def test_poisson_eins_gewichtsumme_gegen_borel_und_cayley():
    """Σ_ebene Bäume 1/Π k! · e^{−n} = Borel(1)-Wahrscheinlichkeit P(N = n) = e^{−n} n^{n−1}/n!."""
    for n in range(1, 8):
        w = float(AU.summe_gewichte_poisson1(n)) * math.exp(-n)
        assert w == pytest.approx(AU.borel_pmf(1.0, 7)[n - 1], rel=1e-12)
