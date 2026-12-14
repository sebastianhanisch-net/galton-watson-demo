"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): n = 1, 2, 3, R = 1, P(0) = 1, P(1) = 1, m genau 1, Rundung der eigenen Verteilung, Gegenproben zu absoluten Aussagen."""

import pytest

import gwa_baeume as BA
import gwa_constants as C
import gwa_evaluation as ev
import gwa_presets as P
import gwa_prozess as PR
from gwa_block import BlockSplitMix64

EIGENE = "Eigene (0 bis 4 Kinder)"


def _s(**kw):
    return ev.Settings(**kw)


def test_alle_gewichte_null_ist_ein_fehler_mit_text_kein_absturz():
    a = ev.analyse_aussterben(_s(fam=EIGENE, gewichte=(0, 0, 0, 0, 0)))
    assert not a.ok and "mindestens ein Gewicht über 0" in a.fehler


def test_kinderlos_mit_wahrscheinlichkeit_eins_stirbt_in_generation_eins():
    a = ev.analyse_aussterben(_s(fam=EIGENE, gewichte=(1, 0, 0, 0, 0), R=1000))
    assert a.ok and a.q == 1.0 and a.regel == "m <= 1" and a.ausgestorben == 1000 and a.sim_k[0] == 0.0 and a.sim_k[1] == 1.0
    assert ev.verdict_aussterben(a)[0] == "success"


def test_genau_ein_kind_stirbt_nie_aus_und_q_ist_null_nicht_eins():
    """P(1) = 1 hat Mittel 1, aber q = 0 (der Satz „m ≤ 1 gibt q = 1“ hat diese Ausnahme)."""
    a = ev.analyse_aussterben(_s(fam=EIGENE, gewichte=(0, 5, 0, 0, 0), R=1000))
    assert a.q == 0.0 and a.regel == "p0 = 0" and a.ueberlebt == 1000 and a.C == 1
    assert "**q = 0**" in ev.verdict_aussterben(a)[1]


def test_mittel_genau_eins_aus_der_eigenen_verteilung_trotz_rundung():
    for gew in ((1, 1, 1, 0, 0), (1, 0, 1, 0, 0), (2, 0, 0, 1, 0), (3, 0, 0, 0, 1)):        # alle mit Mittel genau 1 (Drittel, Viertel: Gleitkomma rundet)
        a = ev.analyse_aussterben(_s(fam=EIGENE, gewichte=gew, R=1000))
        assert a.ok and a.regel == "m <= 1" and a.q == 1.0 and abs(a.m - 1.0) < 1e-12, gew
        assert "Mittel genau 1" in ev.verdict_aussterben(a)[1]


def test_mittel_knapp_ueber_eins_wird_abgelehnt_und_darueber_gerechnet():
    zu_nah = ev.analyse_aussterben(_s(fam=EIGENE, gewichte=(999, 0, 1001, 0, 0), R=1000))
    assert not zu_nah.ok and "zwischen 1 und 1,005" in zu_nah.fehler and "1,0010" in zu_nah.fehler
    ok = ev.analyse_aussterben(_s(fam=EIGENE, gewichte=(994, 0, 1006, 0, 0), R=1000))
    assert ok.ok and ok.G == 6667 and 0.98 < ok.q < 0.99


def test_binomial_hat_hoechstmittel_und_zeigt_den_hinweis():
    a = ev.analyse_aussterben(_s(fam="Binomial(2)", m=3.0, R=1000))
    assert a.ok and a.m == pytest.approx(2.0) and "höchstens das Mittel 2" in a.hinweis
    assert ev.analyse_aussterben(_s(fam="Binomial(3)", m=3.0, R=1000)).hinweis == ""
    assert ev.analyse_aussterben(_s(fam="Binomial(2)", m=1.2, R=1000)).hinweis == ""


def test_ein_lauf_und_kleinster_regler_wert():
    a = ev.analyse_aussterben(_s(R=1))
    assert a.ok and a.ausgestorben + a.ueberlebt + a.unentschieden == 1
    assert ev.verdict_aussterben(a)[0] in ("success", "warning")


@pytest.mark.parametrize("modell", BA.MODELLE)
@pytest.mark.parametrize("n", [2, 3])      # n = 1 gibt es in der App nicht (kleinstes n der Auswahl ist 10); e·ln 1 = 0 ist als Quotient nicht definiert
def test_hoehe_analyse_bei_kleinsten_baeumen(modell, n):
    h = ev.analyse_hoehe(_s(modell=modell, n_hoehe=n, reps=10))
    assert h.ok and h.reps == 10 and len(h.eltern) == n and h.kennzahl["hoehe"] <= n - 1
    assert len(h.hoehen) == 10 and h.kennzahl["blattanteil"] > 0
    kind, text = ev.verdict_hoehe(h)
    assert kind == "info" and f"n = {n}" in text


def test_hoehe_reps_zeitbudget_monotone_und_untergrenze():
    for modell in BA.MODELLE:
        assert ev.hoehe_reps(modell, 10, 100) == 100
        assert ev.hoehe_reps(modell, 1_000_000, 400) >= 2 and ev.hoehe_reps(modell, 1_000_000, 400) <= 5
        assert ev.hoehe_reps(modell, 100_000, 100) >= ev.hoehe_reps(modell, 1_000_000, 100)
    assert ev.hoehe_reps("gleichverteilt", 100_000, 100) == 25 and ev.hoehe_reps("rekursiv", 100_000, 100) == 50


def test_hoehe_gleichverteilt_ueber_dem_live_limit_wird_abgelehnt():
    h = ev.analyse_hoehe(_s(modell="gleichverteilt", n_hoehe=1_000_000))
    assert not h.ok and "bis n = 100.000" in h.fehler
    assert ev.analyse_hoehe(_s(modell="rekursiv", n_hoehe=1_000_000, reps=10)).ok


def test_exakte_hoehe_nur_bis_n_300_und_nur_gleichverteilt():
    assert ev.analyse_hoehe(_s(modell="gleichverteilt", n_hoehe=300, reps=10)).exakt == pytest.approx(39.9594, abs=5e-5)
    assert ev.analyse_hoehe(_s(modell="gleichverteilt", n_hoehe=1000, reps=10)).exakt is None
    assert ev.analyse_hoehe(_s(modell="rekursiv", n_hoehe=100, reps=10)).exakt is None


def test_zeichnung_nur_bis_60_knoten():
    assert len(ev.analyse_hoehe(_s(n_hoehe=60, reps=10)).eltern) == 60 and ev.analyse_hoehe(_s(n_hoehe=100, reps=10)).eltern == ()


def test_kleine_baeume_alle_n5_werte():
    for n in range(C.N5_MIN, C.N5_MAX + 1):
        assert ev.analyse_klein(_s(n5=n)).poisson_gleich


def test_kritisch_analyse_an_den_reglerraendern():
    for dist in C.KRITISCH_VERTEILUNGEN:
        for g in C.G3_WERTE:
            k = ev.analyse_kritisch(_s(dist3=dist, g3=g, R=C.R_MIN))
            assert len(k.ks) == g and k.varianz > 0 and k.ausgestorben <= k.R and 0 < k.exakt_G < 1
            assert all(a >= b for a, b in zip(k.exakt_leben, k.exakt_leben[1:]))


def test_gesamt_analyse_an_den_reglerraendern():
    unten, oben = ev.analyse_gesamt(_s(mu6=C.MU6_MIN)), ev.analyse_gesamt(_s(mu6=C.MU6_MAX))
    assert unten.mittel_n == pytest.approx(2.0) and oben.mittel_n is None and oben.sim is not None and unten.sim is None
    assert unten.tail[0] == 1.0 and all(a >= b for a, b in zip(unten.tail, unten.tail[1:]))
    assert ev.analyse_gesamt(_s(mu6=0.9000000000000001)).sim is not None             # Gleitkomma-Reste im Regler


def test_mittel_zeilen_fuer_alle_reglerraender():
    for m2 in (C.M2_MIN, 1.0, C.M2_MAX):
        z = ev.zeilen_mittel(m2, C.K2_MIN)
        assert len(z) == 7 and z[0]["name"] == "Poisson" and all(x["q"] is None or 0.0 <= x["q"] <= 1.0 for x in z)
    assert ev.zeilen_mittel(3.0, 2)[2]["q"] is None                                   # Binomial(2) hat bei Mittel 3 keinen Wert
    assert ev.zeilen_mittel(0.5, 2)[0]["q"] == 1.0
    assert [z["q"] for z in ev.zeilen_mittel(1.2, 100)[-3:]][1] == 0.0


def test_permalink_begrenzen_faengt_unsinn_ab():
    s = P.SETTING_SPECS
    assert P.begrenzen(s["m_slider"], 99.0) == C.M_MAX and P.begrenzen(s["m_slider"], -1.0) == C.M_MIN and P.begrenzen(s["m_slider"], float("nan")) is None
    assert P.begrenzen(s["fam_select"], "Unsinn") is None and P.begrenzen(s["fam_select"], "Poisson") == "Poisson"
    assert P.begrenzen(s["g3_select"], 7) is None and P.begrenzen(s["g3_select"], 200) == 200
    assert P.begrenzen(s["runs_slider"], 10**9) == C.R_MAX and P.begrenzen(s["seed_input"], -5) == 0


def test_simulation_untergrenze_liegt_ueber_den_reglerwerten():
    """Die Regler lassen Mittel von 1,00 bis 1,01 zu (Schritt 0,01); 1,01 liegt über der Sperre 1,005, also läuft jeder Reglerwert."""
    assert 1.01 > PR.M_MIN_LIVE and C.M_STEP == 0.01
    a = ev.analyse_aussterben(_s(m=1.01, R=1000))
    assert a.ok and a.G == 4000


def test_block_zufall_kleine_anzahl_ganzzahlen():
    assert BlockSplitMix64(1).below(5, 1).tolist() == [0] * 5
