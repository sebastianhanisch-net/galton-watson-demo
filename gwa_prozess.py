"""Simulation von R Verzweigungsprozessen gleichzeitig, Generation für Generation (numpy, Zufall aus `gwa_block`).

Regel (vorab festgelegt, im Plan hergeleitet): ein Prozess gilt als **ausgestorben**, wenn Z_g = 0 für ein g <= G; als **überlebt**, wenn Z_g >= C erreicht wird mit
C = ⌈ln 10⁻⁶ / ln q⌉ (ein späterer Zusammenbruch hat dann höchstens die Wahrscheinlichkeit q^C <= 10⁻⁶); **unentschieden**, wenn bis G weder das eine noch das andere eintrat.
Bei m <= 1 gibt es keinen Abbruch (q = 1): gezählt wird nur „ausgestorben bis G“. Die Prüfung auf Aussterben kommt vor der Prüfung auf C."""

from dataclasses import dataclass

import numpy as np

from gwa_block import BlockSplitMix64
from gwa_fixpunkt import abbruchgrenze, fixpunkt, generationsgrenze
from gwa_verteilung import Verteilung

CAP_KEIN = 1 << 62
M_MIN_LIVE = 1.005      # zwischen 1 und 1,005 dauert die Simulation zu lange (Kosten wachsen wie 1/(m−1)); darüber läuft R = 20.000 in unter 2 s
R_MAX = 20000


@dataclass(frozen=True)
class Simulation:
    R: int
    G: int
    cap: int                  # C; CAP_KEIN heißt: kein Abbruch
    gen_aus: np.ndarray       # Generation des Aussterbens je Prozess (0 = nicht ausgestorben bis G)
    ausgestorben: int
    ueberlebt: int            # C erreicht
    unentschieden: int

    def ausgestorben_bis(self, k: int) -> int:
        """Zahl der Prozesse, die in einer Generation g <= k ausgestorben sind."""
        return int(np.count_nonzero((self.gen_aus > 0) & (self.gen_aus <= k)))

    def anteil_bis(self, k: int) -> float:
        return self.ausgestorben_bis(k) / self.R


def _cdf(v: Verteilung) -> np.ndarray:
    cdf = np.cumsum(np.asarray(v.pmf, dtype=np.float64))
    cdf[-1] = 2.0     # die letzte Stufe fängt jede Zahl auf (Rundung der Summe unter 1)
    return cdf


def kinder(cdf: np.ndarray, brng: BlockSplitMix64, anzahl: int) -> np.ndarray:
    """Kinderzahlen von `anzahl` Individuen: Inversion der Verteilungsfunktion mit gleichverteilten 53-Bit-Zahlen."""
    return np.searchsorted(cdf, brng.random(anzahl), side="right")


def simuliere(v: Verteilung, R: int, G: int, cap: int, brng: BlockSplitMix64) -> Simulation:
    cdf = _cdf(v)
    z = np.ones(R, dtype=np.int64)
    alive = np.arange(R)
    gen_aus = np.zeros(R, dtype=np.int64)
    ueberlebt = 0
    for g in range(1, G + 1):
        if alive.size == 0:
            break
        zs = z[alive]
        total = int(zs.sum())
        kids = kinder(cdf, brng, total)
        owner = np.repeat(np.arange(alive.size), zs)
        znew = np.bincount(owner, weights=kids, minlength=alive.size).astype(np.int64)
        tot = znew == 0
        gen_aus[alive[tot]] = g
        gross = (znew >= cap) & ~tot
        ueberlebt += int(gross.sum())
        weiter = ~(tot | gross)
        z[alive[weiter]] = znew[weiter]
        alive = alive[weiter]
    ausgestorben = int(np.count_nonzero(gen_aus))
    return Simulation(R, G, cap, gen_aus, ausgestorben, ueberlebt, R - ausgestorben - ueberlebt)


def simuliere_standard(v: Verteilung, R: int, seed: int, G: int | None = None) -> tuple:
    """Simulation mit den Regeln des Plans: q aus der Iteration, C aus q, G aus m (bei m <= 1: 400, oder der übergebene Wert). Gibt (Fixpunkt, Simulation) zurück."""
    fp = fixpunkt(v)
    m = v.mittel
    if G is None:
        G = generationsgrenze(m)
    cap = abbruchgrenze(fp.q) if fp.q < 1.0 else CAP_KEIN
    return fp, simuliere(v, R, G, cap, BlockSplitMix64(seed))


def gesamtgroesse(v: Verteilung, R: int, cmax: int, brng: BlockSplitMix64):
    """Gesamtgröße N = Z₀ + Z₁ + ... von R Prozessen (Z₀ = 1), abgebrochen, sobald die Summe cmax erreicht.

    Gibt (N, zensiert): bei zensierten Prozessen ist N die Summe beim Abbruch (>= cmax; der wahre Wert ist nicht kleiner), sonst die exakte Gesamtgröße.
    Für jedes C <= cmax ist min(N, C) damit für alle Prozesse bekannt."""
    cdf = _cdf(v)
    z = np.ones(R, dtype=np.int64)
    tot = np.ones(R, dtype=np.int64)
    zensiert = np.zeros(R, dtype=bool)
    alive = np.arange(R)
    while alive.size:
        zs = z[alive]
        total = int(zs.sum())
        kids = kinder(cdf, brng, total)
        owner = np.repeat(np.arange(alive.size), zs)
        znew = np.bincount(owner, weights=kids, minlength=alive.size).astype(np.int64)
        tot[alive] += znew
        fertig = znew == 0
        gross = (tot[alive] >= cmax) & ~fertig
        zensiert[alive[gross]] = True
        weiter = ~(fertig | gross)
        z[alive[weiter]] = znew[weiter]
        alive = alive[weiter]
    return tot, zensiert
