"""Kinderzahl-Verteilungen eines Verzweigungsprozesses (englisch Galton–Watson process): Poisson, Binomial, Geometrisch, eigene Verteilung auf 0 bis 4, Zweipunkt.

Eine Verteilung ist ein Tupel `pmf` mit pmf[k] = P(ein Individuum hat k Kinder), Summe 1. Unendliche Träger (Poisson, Geometrisch) werden dort abgeschnitten,
wo der Einzelwert unter 1e-18 liegt (Poisson erst hinter dem Gipfel), und die Summe wird auf 1 normiert (Fehler höchstens 1e-16 je Eintrag). Mittelwert m = f'(1) und Varianz σ² kommen aus der pmf;
die erzeugende Funktion (probability generating function) ist f(s) = Σ pₖ sᵏ."""

import math
from dataclasses import dataclass

FAMILIEN = ("Poisson", "Binomial(3)", "Binomial(2)", "Geometrisch", "Eigene (0 bis 4 Kinder)")
EIGENE_MAX = 4          # eigene Verteilung auf 0..4 Kinder
SCHNITT = 1e-16         # Rest, ab dem ein unendlicher Träger abgeschnitten wird
PMF_MAX = 400           # harte Obergrenze der Länge (Geometrisch mit a bis 0,75: a^k < 1e-16 ab k ≈ 130)


@dataclass(frozen=True)
class Verteilung:
    name: str            # z. B. „Poisson(1,1)“
    pmf: tuple           # pmf[k] = P(k Kinder)
    familie: str
    parameter: tuple     # was die Familie festlegt (für Tests und Beschriftung)

    @property
    def mittel(self) -> float:
        return mittel(self.pmf)

    @property
    def varianz(self) -> float:
        return varianz(self.pmf)


def _normiert(werte):
    s = math.fsum(werte)
    return tuple(w / s for w in werte)


def mittel(pmf) -> float:
    return math.fsum(k * p for k, p in enumerate(pmf))


def varianz(pmf) -> float:
    m = mittel(pmf)
    return math.fsum(k * k * p for k, p in enumerate(pmf)) - m * m


def pgf(pmf, s):
    """Erzeugende Funktion f(s) = Σ pₖ sᵏ (Horner-Schema; funktioniert auch mit Fraction)."""
    r = 0
    for c in reversed(pmf):
        r = r * s + c
    return r


def poisson_pmf(m: float):
    """P(k) = e^(-m) m^k / k!, über die Rekursion p_k = p_(k-1) m / k, abgeschnitten bei Rest < 1e-16."""
    if m <= 0:
        raise ValueError("Der Mittelwert muss positiv sein.")
    p = math.exp(-m)
    werte = [p]
    k = 0
    while (k < m or p > SCHNITT * 1e-2) and k < PMF_MAX:   # erst hinter dem Gipfel (k >= m) und unter 1e-18 abschneiden
        k += 1
        p = p * m / k
        werte.append(p)
    return _normiert(werte)


def geometrisch_pmf(a: float):
    """P(k) = (1-a) a^k mit Mittel a/(1-a); abgeschnitten, wenn a^(k+1) < 1e-16."""
    if not 0.0 < a < 1.0:
        raise ValueError("a muss in (0, 1) liegen.")
    werte, p = [], 1.0 - a
    for _ in range(PMF_MAX):
        werte.append(p)
        p *= a
        if p < SCHNITT * 1e-2:
            break
    return _normiert(werte)


def binomial_pmf(n: int, p: float):
    if n < 1 or not 0.0 <= p <= 1.0:
        raise ValueError("Binomial(n; p) braucht n >= 1 und 0 <= p <= 1.")
    return tuple(math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(n + 1))


def poisson(m: float) -> Verteilung:
    return Verteilung(f"Poisson({_z(m)})", poisson_pmf(m), "Poisson", (m,))


def binomial(n: int, p: float) -> Verteilung:
    return Verteilung(f"Binomial({n}; {_z(p)})", binomial_pmf(n, p), "Binomial", (n, p))


def geometrisch(a: float) -> Verteilung:
    return Verteilung(f"Geometrisch(a = {_z(a, 3)})", geometrisch_pmf(a), "Geometrisch", (a,))


def zweipunkt(k: int, p: float = 0.5) -> Verteilung:
    """0 Kinder mit Wahrscheinlichkeit 1-p, k Kinder mit Wahrscheinlichkeit p."""
    if k < 1 or not 0.0 < p < 1.0:
        raise ValueError("Zweipunkt braucht k >= 1 und 0 < p < 1.")
    pmf = [1.0 - p] + [0.0] * (k - 1) + [p]
    return Verteilung(f"0 oder {k} Kinder (je {_z(p)})" if p == 0.5 else f"0 oder {k} Kinder", tuple(pmf), "Zweipunkt", (k, p))


def eigene(gewichte) -> Verteilung:
    """Gewichte (in %, beliebige Summe > 0) für 0..4 Kinder; die Summe wird auf 100 % normiert."""
    gewichte = tuple(float(g) for g in gewichte)
    if len(gewichte) != EIGENE_MAX + 1 or any(g < 0 for g in gewichte) or math.fsum(gewichte) <= 0:
        raise ValueError("Die Gewichte brauchen fünf Werte >= 0 mit positiver Summe.")
    pmf = _normiert(gewichte)
    return Verteilung("Eigene Verteilung " + "/".join(_z(100 * p, 1) for p in pmf) + " %", pmf, "Eigene", gewichte)


def aus_familie(familie: str, m: float, gewichte=None) -> Verteilung:
    """Verteilung der Familie mit Mittelwert m (Binomial(2) höchstens 2, Binomial(3) höchstens 3: darüber wird p = 1 gesetzt); `Eigene` nimmt die Gewichte."""
    if familie == "Poisson":
        return poisson(m)
    if familie == "Binomial(3)":
        return binomial(3, min(m / 3.0, 1.0))
    if familie == "Binomial(2)":
        return binomial(2, min(m / 2.0, 1.0))
    if familie == "Geometrisch":
        return geometrisch(m / (1.0 + m))
    if familie.startswith("Eigene"):
        return eigene(gewichte if gewichte is not None else (0, 0, 0, 0, 0))
    raise ValueError(f"unbekannte Familie {familie!r}")


def _z(x, stellen=2):
    """Zahl mit Dezimalkomma, ohne überflüssige Nullen (1,1 / 0,6 / 2)."""
    s = f"{x:.{stellen}f}".rstrip("0").rstrip(".")
    return s.replace(".", ",") if s not in ("", "-") else "0"


# --------------------------------------------------------------------------------------------- geschlossene Formeln (Zweitweg für Tests und Anzeige)

def pgf_geschlossen(v: Verteilung, s: float) -> float:
    """f(s) aus der Formel der Familie (nicht aus der abgeschnittenen pmf); Eigene und Zweipunkt über das Polynom."""
    if v.familie == "Poisson":
        return math.exp(v.parameter[0] * (s - 1.0))
    if v.familie == "Geometrisch":
        a = v.parameter[0]
        return (1.0 - a) / (1.0 - a * s)
    if v.familie == "Binomial":
        n, p = v.parameter
        return (1.0 - p + p * s) ** n
    return pgf(v.pmf, s)
