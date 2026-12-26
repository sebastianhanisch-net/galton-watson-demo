"""Aussterbewahrscheinlichkeit q eines Verzweigungsprozesses: die kleinste Lösung von f(s) = s in [0, 1].

Verfahren (Iteration, englisch fixed-point iteration): s₀ = 0, s_{k+1} = f(s_k). Die Folge steigt monoton und bleibt unter q; f^k(0) = P(Generation k ist leer).
Sätze (Lyons und Peres, Folgerung 5.3 und Satz 5.4; die Demo misst sie nur): bei m ≤ 1 ist q = 1, außer P(1) = 1 (dann stirbt nie jemand aus, q = 0); bei m > 1 ist q < 1; bei p₀ = 0 ist q = 0.
Konvention: Z₀ = 1, ein Typ, unabhängige gleichverteilte Kinderzahlen."""

import math
from dataclasses import dataclass

from gwa_verteilung import Verteilung, pgf, pgf_geschlossen

MAX_SCHRITTE = 2_000_000
TOL = 1e-15
M_KRITISCH_TOL = 1e-12     # |m − 1| darunter gilt als m = 1 (Eingaben haben höchstens zwei Stellen, die pmf-Summe rundet auf 1e-16)
KETTE_LANG = 14            # so viele Iterierte gehen in die Treppenzeichnung


@dataclass(frozen=True)
class Fixpunkt:
    q: float
    schritte: int | None      # Iterationsschritte bis |Δ| <= 1e-15; None, wenn q aus dem Satz folgt (p0 = 0 oder m <= 1)
    kette: tuple              # f^k(0), k = 0..14 (für die Treppenzeichnung)
    regel: str                # "p0 = 0", "m <= 1", "Iteration"


def pgf_funktion(v: Verteilung):
    """f als Python-Funktion; Poisson und Geometrisch über die geschlossene Form (schnell), sonst Horner über die pmf."""
    if v.familie in ("Poisson", "Geometrisch", "Binomial"):
        return lambda s: pgf_geschlossen(v, s)
    pmf = v.pmf
    return lambda s: pgf(pmf, s)


def iterierte(v: Verteilung, k: int):
    """[f^0(0), ..., f^k(0)]: f^j(0) = P(Generation j ist leer) = P(ausgestorben bis Generation j)."""
    f = pgf_funktion(v)
    s, out = 0.0, [0.0]
    for _ in range(k):
        s = f(s)
        out.append(s)
    return out


def fixpunkt(v: Verteilung) -> Fixpunkt:
    f = pgf_funktion(v)
    kette = tuple(iterierte(v, KETTE_LANG))
    if v.pmf[0] == 0.0:
        return Fixpunkt(0.0, None, kette, "p0 = 0")
    if v.mittel <= 1.0 + M_KRITISCH_TOL:
        return Fixpunkt(1.0, None, kette, "m <= 1")
    s = 0.0
    for k in range(1, MAX_SCHRITTE + 1):
        t = f(s)
        if abs(t - s) <= TOL:
            return Fixpunkt(t, k, kette, "Iteration")
        s = t
    raise RuntimeError("Die Iteration ist nicht konvergiert (m zu nahe an 1).")


def abbruchgrenze(q: float, eps: float = 1e-6) -> int:
    """C = ⌈ln ε / ln q⌉: erreicht ein Prozess C Individuen in einer Generation, stirbt er danach höchstens mit Wahrscheinlichkeit q^C <= ε aus. Bei q = 0 gilt C = 1."""
    if q <= 0.0:
        return 1
    if q >= 1.0:
        raise ValueError("Bei q = 1 gibt es keine Abbruchgrenze.")
    return max(1, math.ceil(math.log(eps) / math.log(q)))


def generationsgrenze(m: float) -> int:
    """G der Simulation bei m > 1: so groß, dass die Prozesse mit q^C-Abbruch entschieden sind (G = max(400, ⌈40/(m−1)⌉)); bei m <= 1 gilt 400 (Vorgabe, keine Entscheidung)."""
    if m <= 1.0 + M_KRITISCH_TOL:
        return 400
    return max(400, math.ceil(40.0 / (m - 1.0)))
