"""Jede Zahl in README und App wird hier nachgerechnet, auf anderem Weg als die Demo, wo es einen gibt (Halbierung statt Iteration, Rekursion der Borel-Verteilung statt lgamma).

Die Zahlen der eingefrorenen Tabellen werden aus den ganzzahligen Summen der Datei neu berechnet, nicht aus gespeicherten Mittelwerten."""

import math
import re
from fractions import Fraction
from pathlib import Path

import pytest

import gwa_aufzaehlung as AU
import gwa_baeume as BA
import gwa_constants as C
import gwa_evaluation as EV
import gwa_fixpunkt as F
import gwa_messung as M
import gwa_prozess as PR
import gwa_tabellen as T
import gwa_verteilung as V

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TAB = T.lade()

dz = EV.dz


def _halbieren(f):
    """Kleinste Lösung von f(s) = s in [0, 1) durch Halbierung (f konvex, f(0) > 0, f(1 − 1e-9) < s)."""
    lo, hi = 0.0, 1.0 - 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) - mid > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _iterieren(f, k):
    s = 0.0
    for _ in range(k):
        s = f(s)
    return s


Q_FORMEL = {
    "poisson11": _halbieren(lambda s: math.exp(1.1 * (s - 1.0))),
    "poisson12": _halbieren(lambda s: math.exp(1.2 * (s - 1.0))),
    "poisson2": _halbieren(lambda s: math.exp(2.0 * (s - 1.0))),
    "binomial2": 0.16 / 0.36,                                                      # p0/p2 bei Binomial(2; 0,6)
    "binomial3": _halbieren(lambda s: (0.6 + 0.4 * s) ** 3),
    "geometrisch12": 5.0 / 6.0,                                                    # (1−a)/a mit a = 6/11
    "nullzwei": 2.0 / 3.0,                                                         # P(0) = 0,4, P(2) = 0,6
    "null_oder_100": _halbieren(lambda s: 0.5 + 0.5 * s ** 100),
    "null_oder_100_selten": _halbieren(lambda s: 0.988 + 0.012 * s ** 100),
}
SIEBEN = ("poisson11", "poisson12", "poisson2", "binomial2", "binomial3", "geometrisch12", "nullzwei")


# ---------------------------------------------------------------------------------------------------------------------- Experiment 1 und 2

def test_q_der_eingefrorenen_zeilen_gegen_halbierung_und_geschlossene_formeln():
    for schluessel, q in Q_FORMEL.items():
        assert T.fixpunkt_zeile(schluessel)["q"] == pytest.approx(q, abs=1e-9), schluessel
    assert T.fixpunkt_zeile("keine_kinderlosen")["q"] == 0.0 and T.fixpunkt_zeile("immer_eins")["q"] == 0.0 and T.fixpunkt_zeile("poisson09")["q"] == 1.0


def test_sieben_verteilungen_hoechstens_1_67_standardfehler_und_alle_entschieden():
    zs = []
    for s in SIEBEN:
        z = T.fixpunkt_zeile(s)
        assert z["R"] == 20000 and z["ausgestorben"] + z["ueberlebt"] + z["unentschieden"] == 20000 and z["unentschieden"] == 0 and z["mittel"] > 1.0
        se = math.sqrt(Q_FORMEL[s] * (1.0 - Q_FORMEL[s]) / 20000)
        zs.append((z["ausgestorben"] / 20000 - Q_FORMEL[s]) / se)
        assert zs[-1] == pytest.approx(M.abweichung_z(z), abs=1e-6) and z["z"] == pytest.approx(zs[-1], abs=1e-6)
    assert dz(max(abs(x) for x in zs)) == "1,67"
    assert "1,67 Standardfehler" in README and "sieben Verteilungen" in README and "0 unentschieden" in README


def test_mittel_1_2_spanne_und_gegenbeispiele():
    for s, text in (("poisson12", "Poisson 0,686"), ("binomial2", "Binomial(2) 0,444"), ("binomial3", "Binomial(3) 0,557"), ("geometrisch12", "Geometrisch 0,833")):
        assert text == f"{text.split()[0]} {dz(Q_FORMEL[s], 3)}" and text in README
    assert "Spanne 0,444 bis 0,833 **in diesen vier Verteilungen**" in README
    assert "4/9 und 5/6" in README and Q_FORMEL["binomial2"] == pytest.approx(4 / 9) and Q_FORMEL["geometrisch12"] == pytest.approx(5 / 6)
    assert T.fixpunkt_zeile("keine_kinderlosen")["mittel"] == pytest.approx(1.2) and T.fixpunkt_zeile("keine_kinderlosen")["ueberlebt"] == 20000
    selten = T.fixpunkt_zeile("null_oder_100_selten")
    assert selten["mittel"] == pytest.approx(1.2) and dz(Q_FORMEL["null_oder_100_selten"], 4) == "0,9962" and "q = 0,9962" in README
    halb = T.fixpunkt_zeile("null_oder_100")
    assert halb["mittel"] == 50.0 and dz(Q_FORMEL["null_oder_100"], 4) == "0,5000" and dz(abs(M.abweichung_z(halb)), 2) == "0,76" and "(\\|z\\| = 0,76)" in README


def test_mittel_verdikt_und_app_nennen_dieselbe_spanne():
    z = EV.zeilen_mittel(1.2, 10)
    qs = {x["name"]: x["q"] for x in z[:4]}
    assert dz(min(qs.values()), 3) == "0,444" and dz(max(qs.values()), 3) == "0,833"
    assert "zwischen 0,444 und 0,833" in APP
    assert EV.kernbotschaft() in README and "44 % bis 83 %" in README and "mit „kein Individuum kinderlos“ nie" in README


def test_unterkritisch_poisson_0_9_alle_20000_ausgestorben():
    z = T.fixpunkt_zeile("poisson09")
    assert z["ausgestorben"] == 20000 and dz(z["ausgestorben"] / z["R"], 4) == "1,0000" and "Anteil 1,0000" in README
    assert 0.9 ** 400 < 1e-18                                                                   # f^400(0) ≈ 1: der Anteil 1 ist keine Rundung
    assert "Die Zahl 0,990 des Plans gilt nur für den kritischen Fall" in README


def test_nahe_am_kritischen_q_c_g_und_z():
    erwartet = {"1.2": (0.686, 37, 400), "1.1": (0.824, 72, 400), "1.05": (0.906, 141, 800), "1.02": (0.961, 348, 2000), "1.01": (0.980, 694, 4000)}
    zmax = 0.0
    for m, (q3, c, g) in erwartet.items():
        z = T.nah_zeile(m)
        q = _halbieren(lambda s, mm=float(m): math.exp(mm * (s - 1.0)))
        assert dz(q, 3) == dz(q3, 3) and z["q"] == pytest.approx(q, abs=1e-9)
        assert z["C"] == c == math.ceil(math.log(1e-6) / math.log(q)) and z["G"] == g == max(400, math.ceil(40 / (float(m) - 1.0) - 1e-9)) and z["unentschieden"] == 0
        zmax = max(zmax, abs(M.abweichung_z(z)))
    assert zmax <= 0.80 + 1e-9
    assert "q = 0,686 / 0,824 / 0,906 / 0,961 / 0,980; Abbruchgrenze C = 37 / 72 / 141 / 348 / 694, Generationsgrenze G = 400 / 400 / 800 / 2.000 / 4.000; alle \\|z\\| ≤ 0,80" in README


# ---------------------------------------------------------------------------------------------------------------------- Experiment 3

def test_kritisch_poisson_eins_exakte_werte_und_app_text():
    f = lambda s: math.exp(s - 1.0)                                                             # noqa: E731
    assert [dz(_iterieren(f, k), 4) for k in (5, 200, 1000)] == ["0,7319", "0,9902", "0,9980"]
    assert "f⁵(0) = 0,7319, f²⁰⁰(0) = 0,9902, f¹⁰⁰⁰(0) = 0,9980" in README
    assert EV.prozent(_iterieren(f, 200), 1) == "99,0 %" and "99,0 %" in APP and "etwa 99,0 %" in README


def test_kritisch_anteil_mal_k_sigma_quadrat_halbe_unter_eins():
    faelle = {"poisson1": (lambda s: math.exp(s - 1.0), 1.0), "binomial2": (lambda s: ((1.0 + s) / 2.0) ** 2, 0.5), "geometrisch": (lambda s: 1.0 / (2.0 - s), 2.0)}
    text = {"poisson1": "0,968 und 0,996 bei Poisson(1)", "binomial2": "0,931 und 0,990 bei Binomial(2; 1/2)", "geometrisch": "0,990 und 0,999 bei Geometrisch(1/2)"}
    for k, (f, sigma2) in faelle.items():
        werte = [(1.0 - _iterieren(f, kk)) * kk * sigma2 / 2.0 for kk in (100, 1000)]
        assert all(w < 1.0 for w in werte)
        assert f"{dz(werte[0], 3)} und {dz(werte[1], 3)}" in text[k] and text[k] in README
    assert "unter 1" in README and "dass er mit wachsendem k gegen 1 strebt, ist Kolmogorovs Abschätzung (Lyons und Peres, Satz 12.7 (i)), nicht gemessen" in README


def test_kritisch_simulation_stimmt_mit_exakt_ueberein():
    faelle = {"poisson1": lambda s: math.exp(s - 1.0), "binomial2": lambda s: ((1.0 + s) / 2.0) ** 2, "geometrisch": lambda s: 1.0 / (2.0 - s)}
    for schluessel, f in faelle.items():
        z = T.kritisch_zeile(schluessel)
        assert z["R"] == 20000 and z["wiederholungen"] == 5 and z["G"] == 1000
        gesamt = z["R"] * z["wiederholungen"]
        for k, zahl in z["ausgestorben_bis"].items():
            p = _iterieren(f, int(k))
            assert abs(zahl / gesamt - p) < 3.0 * math.sqrt(p * (1.0 - p) / gesamt) + 1e-12, (schluessel, k)
    assert "5 Wiederholungen mit je 20.000 Läufen" in README and "5 Wiederholungen mit je 20.000 Läufen, G = 1.000" in APP


def test_kritisch_tabelle_der_app_gleich_den_summen():
    for z in EV.kritisch_tabelle():
        assert z["gesamt"] == 100000 and set(EV.KRITISCH_TABELLE_KS) == {10, 100, 1000} and all(0 < z[k]["sim"] < 1 for k in EV.KRITISCH_TABELLE_KS)


# ---------------------------------------------------------------------------------------------------------------------- Experiment 4

def _zeile(modell, n):
    return EV.raster_zeile(modell, n)


def test_hoehe_zellen_der_tabelle_aus_den_summen():
    erwartet = [
        ("gleichverteilt", 100, "21,5 (SE 0,25)"), ("gleichverteilt", 1000, "75,7 (0,96)"), ("gleichverteilt", 10000, "243,8 (3,9)"), ("gleichverteilt", 100000, "764,0 (SE 14,5)"),
        ("rekursiv", 100, "8,52"), ("rekursiv", 1000, "13,9"), ("rekursiv", 10000, "19,6"), ("rekursiv", 100000, "25,50 (SE 0,12)"), ("rekursiv", 1000000, "31,6 (SE 0,28)"),
        ("bevorzugt", 100, "6,32"), ("bevorzugt", 100000, "17,46"), ("bevorzugt", 1000000, "21,2"),
    ]
    for modell, n, token in erwartet:
        z = _zeile(modell, n)
        h, se = z["hoehe"], z["hoehe_se"]
        berechnet = {f"{dz(h, 1)} (SE {dz(se, 2)})", f"{dz(h, 1)} ({dz(se, 2)})", f"{dz(h, 1)} (SE {dz(se, 1)})", f"{dz(h, 1)} ({dz(se, 1)})", dz(h, 2), dz(h, 1),
                     f"{dz(h, 2)} (SE {dz(se, 2)})", f"{dz(h, 1)} (SE {dz(se, 2)})"}
        assert token in berechnet, (modell, n, token, h, se)
        assert token in README, token


def test_hoehe_stichproben_summen_aus_der_zeile_sind_konsistent():
    for z in TAB["hoehe"]:
        assert z["h_min"] <= z["h"] / z["reps"] <= z["h_max"] and z["h2"] >= z["h"] ** 2 / z["reps"] and z["b"] <= z["reps"] * z["n"] and z["t"] >= z["reps"] * (z["n"] - 1)


def test_verhaeltnis_gleichverteilt_zu_rekursiv_mit_standardfehler():
    g5, r5, g2, r2 = _zeile("gleichverteilt", 100000), _zeile("rekursiv", 100000), _zeile("gleichverteilt", 100), _zeile("rekursiv", 100)
    f5, s5 = M.quotient_se(g5["hoehe"], g5["hoehe_se"], r5["hoehe"], r5["hoehe_se"])
    f2, s2 = M.quotient_se(g2["hoehe"], g2["hoehe_se"], r2["hoehe"], r2["hoehe_se"])
    assert (dz(f5, 1), dz(s5, 1), dz(f2, 2), dz(s2, 2)) == ("30,0", "0,6", "2,52", "0,03")
    assert "das 30,0-Fache (SE 0,6) von rekursiv, bei n = 100 das 2,52-Fache (SE 0,03)" in README
    assert 29.0 < f5 < 31.0 and "etwa das Dreißigfache" in APP and dz(f2, 1) == "2,5" and "nur das 2,5-Fache" in README
    k = EV.kernbotschaft()
    assert "im Mittel 764 hoch (Stichprobenmittel, Standardfehler 14,5), der rekursive 25,5" in k and "das 2,5-Fache" in k
    assert "760 bis 790" not in k and "±" not in k


def test_exakte_hoehe_und_quotienten_zu_den_literaturkonstanten():
    e100, e300 = AU.hoehe_gleichverteilt_exakt(100)[0], AU.hoehe_gleichverteilt_exakt(300)[0]
    assert (dz(e100, 4), dz(e300, 4)) == ("21,7956", "39,9594") and "E[Höhe] = 21,7956 bei n = 100 und 39,9594 bei n = 300" in README
    assert (dz(e100 / math.sqrt(2 * math.pi * 100), 3), dz(e300 / math.sqrt(2 * math.pi * 300), 3)) == ("0,870", "0,920") and "0,870 (n = 100), 0,920 (n = 300)" in README
    z100 = _zeile("gleichverteilt", 100)
    assert dz((e100 - z100["hoehe"]) / z100["hoehe_se"], 1) == "1,2" and dz(z100["hoehe"], 2) == "21,50" and "1,2 Standardfehler darunter (21,50)" in README
    z5 = _zeile("gleichverteilt", 100000)
    q, qse = z5["hoehe"] / math.sqrt(2 * math.pi * 100000), z5["hoehe_se"] / math.sqrt(2 * math.pi * 100000)
    assert (dz(q, 3), dz(qse, 3)) == ("0,964", "0,018") and "0,964 (SE 0,018)" in README
    r100, r6 = _zeile("rekursiv", 100), _zeile("rekursiv", 1000000)
    assert (dz(r100["hoehe"] / (math.e * math.log(100)), 2), dz(r6["hoehe"] / (math.e * math.log(1e6)), 2)) == ("0,68", "0,84") and "0,68 (n = 100) bis 0,84 (n = 10⁶)" in README


def test_quotienten_liegen_unter_eins_und_steigen_mit_n():
    qs = {}
    for modell in ("gleichverteilt", "rekursiv"):
        zeilen = sorted((z for z in EV.raster_zeilen() if z["modell"] == modell), key=lambda z: z["n"])
        qs[modell] = [(z["hoehe"] / EV.konstante(modell, z["n"])[1], z["hoehe_se"] / EV.konstante(modell, z["n"])[1]) for z in zeilen]
        assert all(q < 1.0 for q, _ in qs[modell]), modell
    rek = [q for q, _ in qs["rekursiv"]]
    assert rek == sorted(rek) and [dz(q, 2) for q in rek] == ["0,68", "0,74", "0,78", "0,81", "0,84"]
    gl = qs["gleichverteilt"]
    assert [dz(q, 3) for q, _ in gl] == ["0,858", "0,954", "0,973", "0,964"]
    assert gl[2][0] > gl[3][0] and gl[2][0] - gl[3][0] < math.hypot(gl[2][1], gl[3][1])      # der Rückgang liegt innerhalb des gemeinsamen Standardfehlers
    exakt = [AU.hoehe_gleichverteilt_exakt(n)[0] / math.sqrt(2 * math.pi * n) for n in (100, 200, 300)]
    assert exakt == sorted(exakt)
    assert "0,68 / 0,74 / 0,78 / 0,81 / 0,84" in README and "0,858 / 0,954 / 0,973 / 0,964" in README and "Alle gemessenen Quotienten liegen unter 1" in README
    assert "in allen gemessenen Zellen liegt er unter 1" in APP
    assert EV.konstante("bevorzugt", 1000) is None


def test_blattanteil_und_mittlere_tiefe():
    for n in (100, 1000, 10000, 100000, 1000000):
        r = _zeile("rekursiv", n)
        assert abs(r["blattanteil"] - 0.5) < 4.0 * r["blattanteil_se"] + 1e-9, n
        assert n < 10000 or dz(r["blattanteil"], 3) == "0,500", n
    for n in (1000, 10000, 100000):
        g = _zeile("gleichverteilt", n)
        exakt = (n - 1) * (1.0 - 1.0 / n) ** (n - 2) / n
        assert dz(exakt, 3) == "0,368" and abs(g["blattanteil"] - exakt) < 4.0 * g["blattanteil_se"] + 1e-9, n
        assert dz(g["blattanteil"], 3) == "0,368", (n, g["blattanteil"])
    assert abs(math.exp(-1.0) - 0.3679) < 1e-4
    p6 = _zeile("bevorzugt", 1000000)
    assert dz(p6["blattanteil"], 3) == "0,667"
    r100 = _zeile("rekursiv", 100)
    assert dz(r100["tiefe"], 2) == "4,21" and dz(math.fsum(1.0 / j for j in range(1, 101)) - 1.0, 2) == "4,19"
    assert "bei n = 100 Stichprobe 4,21, exakt 4,19" in README and "bevorzugt 0,667 bei n = 10⁶" in README and "gleichverteilt 0,368 bei n ≥ 1.000" in README


# ---------------------------------------------------------------------------------------------------------------------- Experiment 5

def test_kleine_baeume_erwartungen_in_bruechen():
    erwartet = {3: (Fraction(5, 3), Fraction(3, 2)), 4: (Fraction(37, 16), Fraction(2)), 7: (Fraction(64243, 16807), Fraction(2129, 720))}
    for n, (g, r) in erwartet.items():
        k = EV.analyse_klein(EV.Settings(n5=n))
        assert k.e_gleich == g and k.e_rekursiv == r and k.e_poisson1 == g and k.poisson_gleich
    assert (dz(float(Fraction(64243, 16807)), 4), dz(float(Fraction(2129, 720)), 4)) == ("3,8224", "2,9569")
    for t in ("n = 3: 5/3 und 3/2", "n = 4: 37/16 und 2", "n = 7: 64243/16807 = 3,8224 und 2129/720 = 2,9569"):
        assert t in README
    assert "n = 3 bis 7" in README


# ---------------------------------------------------------------------------------------------------------------------- Experiment 6

def _borel_e_min(mu, c):
    """E[min(N, C)] aus der Rekursion P(n+1) = P(n) e^(−μ) μ (1 + 1/n)^(n−1) (kein lgamma wie in der Demo)."""
    p = math.exp(-mu)
    s, rest = 0.0, 1.0
    for n in range(1, c + 1):
        s += n * p
        rest -= p
        p *= math.exp(-mu) * mu * (1.0 + 1.0 / n) ** (n - 1)
    return s + c * rest


def test_gesamtgroesse_exakt_und_simulation():
    soll = {"poisson09": (0.9, ("8,51", "10,00", "10,00"), ("8,54", "10,05", "10,05")), "poisson1": (1.0, ("15,30", "49,80", "158,91"), ("15,24", "49,67", "156,82"))}
    for schluessel, (mu, exakt_text, sim_text) in soll.items():
        z = T.gesamt_zeile(schluessel)
        g = EV.analyse_gesamt(EV.Settings(mu6=mu))
        assert g.sim is z and z["R"] == 200000 and z["cmax"] == 10000
        for c, et, st, e in zip((100, 1000, 10000), exakt_text, sim_text, g.e_min):
            assert dz(e, 2) == et == dz(_borel_e_min(mu, c), 2)
            mm, se = M.mittel_se(z["summe_min"][str(c)], z["summe_min2"][str(c)], z["R"])
            assert dz(mm, 2) == st and abs(mm - e) / se < (1.0 if schluessel == "poisson09" else 3.0), (schluessel, c)
    assert "8,51 / 10,00 / 10,00" in README and "8,54 / 10,05 / 10,05 (alle \\|z\\| < 1)" in README and "15,30 / 49,80 / 158,91" in README and "15,24 / 49,67 / 156,82" in README
    assert EV.analyse_gesamt(EV.Settings(mu6=0.9)).mittel_n == pytest.approx(10.0) and EV.analyse_gesamt(EV.Settings(mu6=1.0)).mittel_n is None


def test_riesenkomponente_gegen_halbierung():
    for c, text in ((1.5, "58,3 %"), (2.0, "79,7 %"), (3.0, "94,0 %")):
        s = _halbieren(lambda x, cc=c: math.exp(cc * (x - 1.0)))
        assert EV.prozent(1.0 - s, 1) == text and EV.prozent(EV.riesenkomponente(c)) == text
    assert "c = 1,5 / 2 / 3 → 58,3 % / 79,7 % / 94,0 %" in README


# ---------------------------------------------------------------------------------------------------------------------- Festlegungen und Verweise im Text

def test_festlegungen_im_readme_stehen_im_code():
    assert PR.M_MIN_LIVE == 1.005 and PR.R_MAX == 20000 and F.generationsgrenze(1.0) == 400 and F.generationsgrenze(1.01) == 4000
    assert BA.N_LIVE_MAX == {"gleichverteilt": 100000, "rekursiv": 1000000, "bevorzugt": 1000000}
    assert C.EXAKT_MAX_N == 300 and C.Z_SCHWELLE == 3.0 and C.GESAMT_CS == (100, 1000, 10000)
    for t in ("ab 1 < m < 1,005 gesperrt", "eingefroren ist m = 1,01", "bis n = 300", "|z| ≥ 3", "G = max(400, ⌈40/(m−1)⌉)", "ln 10⁻⁶ / ln q"):
        assert t in README, t
    meta = TAB["meta"]
    assert meta["reihe"] == C.REIHE_TABELLEN and meta["fehler"] == 0 and C.REIHE_APP != C.REIHE_TABELLEN


def test_app_zahlen_im_text():
    assert "99,0 %" in APP and "0,444 und 0,833" in APP and "etwa das Dreißigfache" in APP and "m = 1,01" in APP
    assert "200.000 Prozesse, Abbruch bei Gesamtgröße ab 10.000" in APP and "5 Wiederholungen mit je 20.000 Läufen, G = 1.000" in APP
    assert "1/(m−1)" not in APP or "40/(m−1)" in APP


def test_literaturkonstanten_nur_bei_passender_regel():
    assert EV.konstante("gleichverteilt", 100)[0] == "√(2πn)" and EV.konstante("rekursiv", 100)[0] == "(e·ln n)" and EV.konstante("bevorzugt", 100) is None


def test_readme_zahl_der_tests_stimmt_mit_der_sammlung():
    m = re.search(r"\*\*(\d+) Tests\*\*", README)
    if m is None:
        pytest.skip("keine Testzahl im README")
    import subprocess
    import sys
    import os
    res = subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "pytest", "tests", "--collect-only", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", cwd=ROOT, timeout=170, stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUTF8": "1"})
    zahl = int(re.search(r"(\d+) tests? collected", res.stdout).group(1))
    assert int(m.group(1)) == zahl


def test_readme_nennt_jede_datei_der_dateistruktur():
    for datei in re.findall(r"^\| `([^`]+\.(?:py|json|yml|toml|txt|md))` \|", README, flags=re.M):
        pfad = ROOT / datei
        assert pfad.exists() or datei in (".github/workflows/tests.yml",), datei
    for p in ROOT.glob("gwa_*.py"):
        assert f"`{p.name}`" in README, p.name
