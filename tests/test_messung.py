"""Messhilfen: Zufalls-Seed-Mischung, Mittel und Standardfehler aus Summen, z-Wert, Messzeilen als ganze Zahlen."""

import math

import pytest

import gwa_messung as M
import gwa_verteilung as V


def test_mix_seed_ist_deterministisch_und_unterscheidet_teile():
    assert M.mix_seed(1, 2, 3) == M.mix_seed(1, 2, 3)
    werte = {M.mix_seed(1, 2, 3), M.mix_seed(1, 3, 2), M.mix_seed(2, 2, 3), M.mix_seed(1, 2), M.mix_seed(1, 2, 3, 0)}
    assert len(werte) == 5 and all(0 <= w < 2**64 for w in werte)


def test_mittel_se_handwert_und_randfaelle():
    # Werte 1, 2, 3: Summe 6, Quadratsumme 14, Mittel 2, Stichprobenvarianz (14 − 12)/2 = 1, SE = √(1/3)
    m, se = M.mittel_se(6, 14, 3)
    assert m == 2.0 and se == pytest.approx(math.sqrt(1 / 3))
    m, se = M.mittel_se(5, 25, 1)                 # eine Wiederholung: Standardfehler nicht definiert
    assert m == 5.0 and math.isnan(se)
    assert M.mittel_se(8, 32, 2) == (4.0, 0.0)    # zwei gleiche Werte 4, 4: Varianz 0
    assert M.mittel_se(6, 17, 3)[1] == pytest.approx(math.sqrt(((17 - 12) / 2) / 3))


def test_z_wert_und_quotient():
    assert M.z_wert(1.0, 0.5, 0.25) == 2.0 and M.z_wert(0.5, 0.5, 0.0) == 0.0 and M.z_wert(0.6, 0.5, 0.0) == math.inf
    r, se = M.quotient_se(10.0, 1.0, 2.0, 0.2)
    assert r == 5.0 and se == pytest.approx(5.0 * math.sqrt(0.01 + 0.01))


def test_hoehen_stichprobe_summen_gehoeren_zur_liste():
    s = M.hoehen_stichprobe("rekursiv", 200, 30, 5, mit_liste=True)
    h = s["hoehen"]
    assert len(h) == 30 and sum(h) == s["h"] and sum(x * x for x in h) == s["h2"] and min(h) == s["h_min"] and max(h) == s["h_max"]
    assert "hoehen" not in M.hoehen_stichprobe("rekursiv", 200, 30, 5)
    assert M.hoehen_stichprobe("rekursiv", 200, 30, 5)["h"] == s["h"]
    k = M.hoehen_kennzahlen(s)
    assert k["hoehe"] == sum(h) / 30 and k["blattanteil"] == pytest.approx(s["b"] / 30 / 200) and k["hoehe_sd"] == pytest.approx(k["hoehe_se"] * math.sqrt(30))


def test_aussterben_zeile_und_z():
    z = M.aussterben_zeile(V.poisson(1.2), 2000, 3)
    assert z["R"] == 2000 and z["ausgestorben"] + z["ueberlebt"] + z["unentschieden"] == 2000 and z["C"] == 37 and z["G"] == 400
    assert z["q"] == pytest.approx(0.6863016689587779)
    se = math.sqrt(z["q"] * (1 - z["q"]) / 2000)
    assert M.abweichung_z(z) == pytest.approx((z["ausgestorben"] / 2000 - z["q"]) / se)
    k = M.aussterben_zeile(V.poisson(0.9), 100, 3)
    assert k["C"] is None and k["q"] == 1.0 and k["ausgestorben"] == 100


def test_kritisch_zeile_zaehlt_kumulativ_ueber_wiederholungen():
    z = M.kritisch_zeile(V.poisson(1.0), 500, 30, 3, 7, (5, 10, 30))
    b = z["ausgestorben_bis"]
    assert 0 <= b["5"] <= b["10"] <= b["30"] <= 1500 and z["wiederholungen"] == 3 and z["R"] == 500


def test_gesamtgroesse_zeile_hat_ganze_zahlen_und_monotone_summen():
    z = M.gesamtgroesse_zeile(V.poisson(0.9), 500, 1000, (10, 100, 1000), (5, 50), 3)
    assert z["summe_min"]["10"] <= z["summe_min"]["100"] <= z["summe_min"]["1000"]
    assert z["summe_min"]["10"] >= 500 and z["groesser"]["5"] >= z["groesser"]["50"] and all(isinstance(v, int) for v in z["summe_min"].values())
    assert z["summe_min2"]["10"] >= z["summe_min"]["10"]
