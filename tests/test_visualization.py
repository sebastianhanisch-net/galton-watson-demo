"""Abbildungen: alle Achsen gesperrt (fixedrange), Baumlayout von Hand, Daten der Kurven."""

from fractions import Fraction

import pytest

import gwa_evaluation as ev
import gwa_verteilung as V
import gwa_visualization as VIS
from gwa_fixpunkt import fixpunkt, iterierte


def _gesperrt(fig):
    achsen = [fig.layout[k] for k in fig.layout if k.startswith("xaxis") or k.startswith("yaxis")]
    assert achsen and all(a.fixedrange is True for a in achsen)


def test_layout_baum_handwerte():
    x, y, kinder = VIS.layout_baum([-1, 0, 0, 1])
    assert y == [0, -1, -1, -2] and x == [0.5, 0.0, 1.0, 0.0] and kinder == [[1, 2], [3], [], []]
    assert VIS.layout_baum([-1])[:2] == ([0.0], [0])
    x, y, _ = VIS.layout_baum([-1, 0, 1, 2])
    assert y == [0, -1, -2, -3] and x == [0.0] * 4


def test_alle_abbildungen_haben_gesperrte_achsen():
    v = V.poisson(1.1)
    fp = fixpunkt(v)
    it = iterierte(v, 10)
    _gesperrt(VIS.build_treppe(v.pmf, fp.kette, fp.q))
    _gesperrt(VIS.build_aussterben_kurve(range(11), it, it, fp.q))
    _gesperrt(VIS.build_mittel(ev.zeilen_mittel(1.2, 10)))
    _gesperrt(VIS.build_kritisch(range(1, 4), (0.5, 0.4, 0.3), (0.5, 0.0, 0.3), (0.6, 0.3, 0.2)))
    _gesperrt(VIS.build_hoehe_histogramm([3, 4, 4, 5], 4.0))
    _gesperrt(VIS.build_hoehe_raster(ev.raster_zeilen(), live=("rekursiv", 1000, 14.0)))
    _gesperrt(VIS.build_hoehe_raster(ev.raster_zeilen()))
    _gesperrt(VIS.build_baum([-1, 0, 0, 1], [0, 1, 1, 2]))
    _gesperrt(VIS.build_klein({"a": {1: Fraction(1, 3), 2: Fraction(2, 3)}, "b": {2: Fraction(1)}}))
    _gesperrt(VIS.build_gesamt((1, 2, 3), (1.0, 0.5, 0.2)))
    _gesperrt(VIS.build_gesamt((1, 2, 3), (1.0, 0.5, 0.2), (1, 2), (1.0, 0.0)))


def test_treppe_beginnt_bei_null_und_endet_beim_q():
    v = V.poisson(1.5)
    fp = fixpunkt(v)
    fig = VIS.build_treppe(v.pmf, fp.kette, fp.q)
    tr = next(t for t in fig.data if t.name and t.name.startswith("Iteration"))
    assert tr.x[0] == 0.0 and tr.y[0] == 0.0 and tr.x[-1] <= fp.q + 1e-12 and tr.y[-1] <= fp.q + 1e-12
    f = next(t for t in fig.data if t.name == "f(s)")
    assert f.y[0] == pytest.approx(V.pgf(v.pmf, 0.0)) and f.y[-1] == pytest.approx(1.0)


def test_kritisch_bild_laesst_nullen_der_simulation_weg_fuer_die_log_achse():
    fig = VIS.build_kritisch((1, 2, 3), (0.5, 0.4, 0.3), (0.5, 0.0, 0.3), (0.6, 0.3, 0.2))
    sim = next(t for t in fig.data if t.name == "Simulation")
    assert list(sim.y) == [0.5, None, 0.3]
    assert fig.layout.xaxis.type == "log" and fig.layout.yaxis.type == "log"


def test_raster_bild_hat_drei_regeln_und_optional_den_stern():
    fig = VIS.build_hoehe_raster(ev.raster_zeilen())
    assert [t.name for t in fig.data] == ["gleichverteilt", "rekursiv", "bevorzugt"]
    assert VIS.build_hoehe_raster(ev.raster_zeilen(), live=("rekursiv", 1000, 14.0)).data[-1].name == "Ihre Messung"
