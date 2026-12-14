"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Seeds."""

from fractions import Fraction

import pytest

import gwa_constants as C
import gwa_evaluation as ev


def _a(**kw):
    basis = dict(ok=True, fehler="", name="Poisson(1,1)", pmf=(0.3, 0.4, 0.3), m=1.1, varianz=0.5, q=0.8, regel="Iteration", kette=(), schritte=100, G=400, C=72, R=10000,
                 ausgestorben=8000, ueberlebt=2000, unentschieden=0, ks=(), exakt_k=(), sim_k=(), hinweis="")
    basis.update(kw)
    return ev.Aussterben(**basis)


# ---------------------------------------------------------------------------------------------------------------------- Experiment 1

def test_aussterben_m_groesser_eins_nennt_q_simulation_se_und_z():
    kind, text = ev.verdict_aussterben(_a(ausgestorben=8040))      # Anteil 0,8040; SE = √(0,8·0,2/10000) = 0,004; z = 0,004/0,004 = 1
    assert kind == "success"
    assert "**q = 0,8000**" in text and "10.000 Läufen zählt 8.040 ausgestorbene (0,8040)" in text and "Standardfehler √(q(1−q)/R) ist 0,0040" in text and "z = 1,00" in text
    assert "Abweichung ab" not in text and "unentschieden" not in text


def test_aussterben_schwelle_drei_ist_inklusive():
    assert ev.verdict_aussterben(_a(ausgestorben=8080))[0] == "success"       # SE 0,004: 0,808 − 0,8 = 0,008 → z = 2, unter der Schwelle
    kind, text = ev.verdict_aussterben(_a(ausgestorben=8130))                # z = 3,25
    assert kind == "warning" and "z = 3,25" in text and "ab |z| = 3" in text
    assert ev.verdict_aussterben(_a(ausgestorben=7870))[0] == "warning"       # z = −3,25: Vorzeichen egal
    assert ev.verdict_aussterben(_a(ausgestorben=8119))[0] == "success"       # z = 2,975 knapp unter der Schwelle
    assert ev.verdict_aussterben(_a(ausgestorben=8121))[0] == "warning"       # z = 3,025 knapp darüber


def test_aussterben_nennt_unentschiedene():
    kind, text = ev.verdict_aussterben(_a(ausgestorben=7990, ueberlebt=1990, unentschieden=20))
    assert "20 Läufe blieben bis Generation 400 unentschieden" in text and "bei 72" in text and "zählen nicht als ausgestorben" in text


def test_aussterben_unterkritisch_und_kritisch_und_ohne_kinderlose():
    unter = ev.verdict_aussterben(_a(m=0.9, q=1.0, regel="m <= 1", C=None, ausgestorben=10000, ueberlebt=0))
    assert unter[0] == "success" and "Mittel 0,90 ≤ 1" in unter[1] and "**q = 1**" in unter[1] and "10.000 von 10.000 Läufen ausgestorben (100,00 %)" in unter[1] and "0 leben noch" in unter[1]
    krit = ev.verdict_aussterben(_a(m=1.0, q=1.0, regel="m <= 1", C=None, ausgestorben=9902, ueberlebt=0, unentschieden=98, G=200))
    assert krit[0] == "warning" and "Mittel genau 1" in krit[1] and "99,02 % ausgestorben" in krit[1] and "(98 von 10.000 Läufen leben noch)" in krit[1] and "bis Generation 200" in krit[1]
    ohne = ev.verdict_aussterben(_a(m=1.2, q=0.0, regel="p0 = 0", C=1, ausgestorben=0, ueberlebt=10000))
    assert ohne[0] == "info" and "**q = 0**" in ohne[1] and "alle 10.000 von 10.000 Läufen die Größe C = 1" in ohne[1] and "Das Mittel 1,20 sagt darüber nichts" in ohne[1]


# ---------------------------------------------------------------------------------------------------------------------- Experiment 2

def _zeilen():
    return [{"name": "Poisson", "gleiches_mittel": True, "mittel": 1.2, "varianz": 1.2, "q": 0.686},
            {"name": "Binomial(2)", "gleiches_mittel": True, "mittel": 1.2, "varianz": 0.48, "q": 0.444},
            {"name": "Geometrisch", "gleiches_mittel": True, "mittel": 1.2, "varianz": 2.64, "q": 0.833},
            {"name": "Binomial(3)", "gleiches_mittel": True, "mittel": 1.2, "varianz": 0.72, "q": 0.557},
            {"name": "kein Individuum kinderlos (0 / 80 / 20 % auf 0 / 1 / 2 Kinder)", "gleiches_mittel": False, "mittel": 1.2, "varianz": 0.16, "q": 0.0}]


def test_mittel_verdikt_nennt_spanne_nur_der_gezeigten_und_den_gegenfall():
    kind, text = ev.verdict_mittel(_zeilen(), 1.2)
    assert kind == "warning"
    assert "**0,444** (Binomial(2), σ² = 0,48)" in text and "**0,833** (Geometrisch, σ² = 2,64)" in text and "in den 4 gezeigten Verteilungen" in text
    assert "**q = 0**" in text and "Mittel 1,20" in text


def test_mittel_verdikt_ohne_binomial_zwei_zaehlt_die_gezeigten():
    z = _zeilen()
    z[1] = {"name": "Binomial(2)", "gleiches_mittel": True, "mittel": None, "varianz": None, "q": None}
    assert "in den 3 gezeigten Verteilungen" in ev.verdict_mittel(z, 2.5)[1] and "**0,557**" in ev.verdict_mittel(z, 2.5)[1]


def test_mittel_verdikt_bei_m_hoechstens_eins():
    kind, text = ev.verdict_mittel(_zeilen(), 1.0)
    assert kind == "info" and "Mittel 1,00 ≤ 1" in text and "q = 1 für jede Verteilung mit P(1) < 1" in text
    assert ev.verdict_mittel(_zeilen(), 0.5)[0] == "info" and ev.verdict_mittel(_zeilen(), 1.05)[0] == "warning"


# ---------------------------------------------------------------------------------------------------------------------- Experiment 3

def test_kritisch_verdikt_wortlaut_nach_gegenlesen_b8():
    k = ev.Kritisch("Poisson(1)", 1.0, 200, 20000, (), (), (), (), 19804, 0.9902)
    kind, text = ev.verdict_kritisch(k)
    assert kind == "warning"
    assert "**99,02 %** der 20.000 Prozesse als bis Generation 200 ausgestorben (196 leben noch)" in text and "f^200(0) ist 0,9902" in text
    assert "misst nur P(ausgestorben bis Generation 200)" in text and "kann nicht sehen, dass der Prozess später noch ausstirbt" in text and "das wahre q ist 1 (Satz)" in text
    assert "σ² = 1,00" in text and "unterscheiden" not in text


# ---------------------------------------------------------------------------------------------------------------------- Experiment 4

def _h(modell="gleichverteilt", **kw):
    k = dict(hoehe=75.0, hoehe_se=1.5, hoehe_sd=15.0, tiefe=38.0, tiefe_se=0.8, blattanteil=0.37, blattanteil_se=0.003)
    basis = dict(ok=True, fehler="", modell=modell, n=1000, reps_wunsch=100, reps=100, s={}, kennzahl=k, exakt=None, konstante_name="√(2πn)", quotient=0.95, quotient_se=0.02)
    basis.update(kw)
    return ev.Hoehe(**basis)


def test_hoehe_live_nennt_regel_n_zahl_der_baeume_und_se():
    kind, text = ev.verdict_hoehe(_h())
    assert kind == "info"
    assert "Regel **gleichverteilt** (n = 1.000, 100 Bäume)" in text and "**75,00 (SE 1,50)**" in text and "Tiefe eines Knotens 38,00" in text and "Blattanteil 37,0 %" in text
    assert "Höhe ÷ √(2πn) = 0,95 (SE 0,02)" in text and "keine Messung der Konstante" in text and "Zeitbudget" not in text and "Exakt" not in text


def test_hoehe_live_zeitbudget_exakt_und_konstante_je_regel():
    text = ev.verdict_hoehe(_h(reps=40, exakt=21.7956))[1]
    assert "nur 40 statt 100 Bäumen" in text and "E[Höhe] = 21,7956" in text
    rr = ev.verdict_hoehe(_h("rekursiv", konstante_name="(e·ln n)", quotient=0.82, quotient_se=0.01))[1]
    assert "Höhe ÷ (e·ln n) = 0,82 (SE 0,01)" in rr and "Literaturaussage für den rekursiven Baum" in rr
    pa = ev.verdict_hoehe(_h("bevorzugt", quotient=None, quotient_se=None, konstante_name=""))[1]
    assert "kein Quotient" in pa and "÷" not in pa


def _raster():
    def z(modell, n, h, se):
        return {"modell": modell, "n": n, "hoehe": h, "hoehe_se": se, "reps": 10}
    return [z("gleichverteilt", 100000, 764.0, 14.5), z("rekursiv", 100000, 25.5, 0.12), z("gleichverteilt", 100, 21.5, 0.25), z("rekursiv", 100, 8.5, 0.03)]


def test_hoehe_raster_verdikt_nennt_beide_faktoren_mit_se():
    kind, text = ev.verdict_hoehe_raster(_raster())
    assert kind == "success"
    assert "**764,0 (SE 14,5)**" in text and "**25,50 (SE 0,12)**" in text and "das **30,0-Fache** (SE 0,6)" in text            # 764/25,5 = 29,96
    assert "21,5 gegen 8,5" in text and "das 2,53-Fache (SE 0,03)" in text and "kein fester Faktor" in text                     # 21,5/8,5 = 2,53


def test_konstante_nur_bei_der_passenden_regel():
    import math
    n = 1000
    assert ev.konstante("gleichverteilt", n) == ("√(2πn)", pytest.approx(math.sqrt(2 * math.pi * n)))
    assert ev.konstante("rekursiv", n) == ("(e·ln n)", pytest.approx(math.e * math.log(n)))
    assert ev.konstante("bevorzugt", n) is None


# ---------------------------------------------------------------------------------------------------------------------- Experiment 5 und 6

def _klein(gleich_poisson=True):
    g = {1: Fraction(1, 3), 2: Fraction(2, 3)}
    return ev.Klein(3, 3, 2, 2, g, {1: Fraction(1, 2), 2: Fraction(1, 2)}, g if gleich_poisson else {1: Fraction(1, 2), 2: Fraction(1, 2)}, Fraction(5, 3), Fraction(3, 2), Fraction(5, 3), gleich_poisson)


def test_klein_verdikt_bruecheprobe_und_widerspruch():
    kind, text = ev.verdict_klein(_klein())
    assert kind == "success"
    assert "n = 3 Knoten" in text and "(alle 3 Bäume gleich wahrscheinlich) **5/3 = 1,6667**" in text and "(alle 2 Elternvektoren gleich wahrscheinlich) **3/2 = 1,5000**" in text
    assert "genau 3 Knoten (Aufzählung aller 2 ebenen Bäume mit Gewicht)" in text and "dieselbe Höhenverteilung wie der gleichverteilte beschriftete Baum" in text and "n = 3 bis 7 nachgerechnet" in text
    kind, text = ev.verdict_klein(_klein(False))
    assert kind == "error" and "widerspricht dem Satz" in text


def _gesamt(mu, e_min, mittel_n):
    return ev.Gesamt(mu, (), (), (100, 1000, 10000), e_min, mittel_n, None)


def test_gesamt_verdikt_unterkritisch_und_kritisch():
    kind, text = ev.verdict_gesamt(_gesamt(0.9, (8.51, 10.0, 10.0), 10.0))
    assert kind == "info" and "Bei μ = 0,90 ist E[N] = 1/(1−μ) = 10,00" in text and "C = 100: 8,51, C = 1.000: 10,00, C = 10.000: 10,00" in text
    kind, text = ev.verdict_gesamt(_gesamt(1.0, (15.3, 49.8, 158.91), None))
    assert kind == "warning" and "Bei μ = 1 (kritisch)" in text and "Mittel ist unendlich" in text and "C = 100: 15,30, C = 1.000: 49,80, C = 10.000: 158,91" in text


# ---------------------------------------------------------------------------------------------------------------------- Formate

def test_zahlformate():
    assert ev.dz(1.5) == "1,50" and ev.dz(0.123456, 4) == "0,1235" and ev.dz(float("nan")) == "–" and ev.dz(2.0, 0) == "2" and ev.dz(-0.28) == "-0,28"
    assert ev.ganz(20000) == "20.000" and ev.ganz(999) == "999" and ev.ganz(1000000) == "1.000.000"
    assert ev.mit_se(781.26, 17.94) == "781,3 (SE 17,9)" and ev.mit_se(25.5, 0.12) == "25,50 (SE 0,12)"
    assert ev.prozent(0.9902) == "99,0 %" and ev.prozent(0.9902, 2) == "99,02 %" and ev.prozent(1.0, 0) == "100 %"
    assert ev.bruch(Fraction(5, 3)) == "5/3" and ev.bruch(Fraction(4, 2)) == "2"


def test_schwellen_der_demo():
    assert C.Z_SCHWELLE == 3.0
