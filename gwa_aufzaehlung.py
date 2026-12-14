"""Exakte Rechnung für kleine und mittlere Bäume: Aufzählung aller Bäume (n <= 7), Aufzählung aller Verzweigungsbäume über Łukasiewicz-Folgen, Reihenrechnung der Höhe und Borel-Verteilung.

Zählweise überall: **beschriftete** Bäume mit Wurzel (gleichverteilt über alle n^(n-2), Wurzel ein fester Knoten); rekursiv: alle (n-1)! Elternvektoren; Verzweigungsbaum: **ebene** (geordnete) Bäume,
gewichtet mit ihrer Wahrscheinlichkeit. Brüche (Fraction) statt Gleitkomma, wo es geht."""

import itertools
import math
from collections import Counter
from fractions import Fraction

import numpy as np

from gwa_baeume import tiefen_allgemein
from gwa_pruefer import tiefen_aus_code

N_ENUM_MAX = 7           # größtes n der Live-Aufzählung


def hoehenverteilung_gleichverteilt(n: int) -> dict:
    """{Höhe: Wahrscheinlichkeit} aus allen n^(n-2) Prüfer-Codes (Wurzel = Knoten n-1; jeder Knoten ist als Wurzel gleichwertig)."""
    zaehler = Counter(max(tiefen_aus_code(list(c), n)) for c in itertools.product(range(n), repeat=max(n - 2, 0)))
    gesamt = sum(zaehler.values())
    return {h: Fraction(c, gesamt) for h, c in sorted(zaehler.items())}


def hoehenverteilung_rekursiv(n: int) -> dict:
    """{Höhe: Wahrscheinlichkeit} aus allen (n-1)! Elternvektoren (Elternknoten j < i)."""
    zaehler = Counter()
    for ch in itertools.product(*[range(i) for i in range(1, n)]):
        par = [-1] + list(ch)
        d = [0] * n
        for i in range(1, n):
            d[i] = d[par[i]] + 1
        zaehler[max(d)] += 1
    gesamt = math.factorial(n - 1)
    return {h: Fraction(c, gesamt) for h, c in sorted(zaehler.items())}


def hoehenverteilung_zweiter_weg(n: int) -> dict:
    """Zweiter, von Prüfer unabhängiger Weg zur gleichverteilten Höhenverteilung: alle Elternfunktionen ohne Zyklus (Wurzel 0, jeder andere Knoten wählt einen Elternknoten unter den anderen n-1)."""
    zaehler = Counter()
    gesamt = 0
    for wahl in itertools.product(*[[p for p in range(n) if p != i] for i in range(1, n)]):
        par = [-1] + list(wahl)
        if any(_erreicht_wurzel(par, i) is False for i in range(1, n)):
            continue
        zaehler[max(tiefen_allgemein(par))] += 1
        gesamt += 1
    return {h: Fraction(c, gesamt) for h, c in sorted(zaehler.items())}


def _erreicht_wurzel(par, i):
    x, schritte = i, 0
    while x != 0 and schritte <= len(par):
        x = par[x]
        schritte += 1
    return x == 0


def erwartung(verteilung: dict):
    return sum(h * p for h, p in verteilung.items())


# ---------------------------------------------------------------------------------------------------------------------- Verzweigungsbäume (ebene Bäume)

def lukasiewicz_folgen(n: int, erlaubt=None):
    """Alle Kinderzahl-Folgen (k_1, ..., k_n) ebener Bäume mit n Knoten in Tiefensuche-Reihenfolge (Łukasiewicz-Folgen); `erlaubt`: nur diese Kinderzahlen."""

    def rec(i, offen, pre):
        if i == n:
            if offen == 0:
                yield tuple(pre)
            return
        for k in range(0, n - i + 1):
            if erlaubt is not None and k not in erlaubt:
                continue
            neu = offen - 1 + k
            if i + 1 < n and neu < 1:
                continue
            if neu > n - (i + 1):
                continue
            pre.append(k)
            yield from rec(i + 1, neu, pre)
            pre.pop()

    yield from rec(0, 1, [])


def ebene_hoehe(folge) -> int:
    """Höhe des ebenen Baums zur Łukasiewicz-Folge (Kanten des längsten Wegs von der Wurzel)."""

    def parse(i):
        k = folge[i]
        i += 1
        h = 0
        for _ in range(k):
            ch, i = parse(i)
            h = max(h, ch + 1)
        return h, i

    h, ende = parse(0)
    assert ende == len(folge)
    return h


def gewicht_poisson1(folge) -> Fraction:
    """Wahrscheinlichkeit des ebenen Baums bei Poisson(1)-Kinderzahl, ohne den Faktor e^(-n): 1 / Π kᵢ!."""
    w = Fraction(1)
    for k in folge:
        w /= math.factorial(k)
    return w


def hoehenverteilung_poisson1_bedingt(n: int) -> dict:
    """{Höhe: Wahrscheinlichkeit} des Poisson(1)-Verzweigungsbaums, bedingt auf N = n Knoten (ungeordnete Version über die Höhe, die von der Ordnung nicht abhängt)."""
    gesamt = Fraction(0)
    nach = {}
    for f in lukasiewicz_folgen(n):
        w = gewicht_poisson1(f)
        gesamt += w
        h = ebene_hoehe(f)
        nach[h] = nach.get(h, 0) + w
    return {h: w / gesamt for h, w in sorted(nach.items())}


def summe_gewichte_poisson1(n: int) -> Fraction:
    """Σ über alle ebenen Bäume mit n Knoten von 1/Π kᵢ!; gleich n^(n-1)/n! (Aufzählung gegen Formel)."""
    return sum((gewicht_poisson1(f) for f in lukasiewicz_folgen(n)), Fraction(0))


# ---------------------------------------------------------------------------------------------------------------------- Borel-Verteilung (Gesamtgröße bei Poisson)

def borel_pmf(mu: float, nmax: int):
    """P(N = n) = e^(-μ n) (μ n)^(n-1) / n!, n = 1..nmax: Gesamtgröße eines Poisson(μ)-Verzweigungsprozesses mit μ <= 1 (Z₀ = 1)."""
    return [math.exp(-mu * n + (n - 1) * math.log(mu * n) - math.lgamma(n + 1)) for n in range(1, nmax + 1)]


def erwartung_min_borel(mu: float, c: int, pmf=None) -> float:
    """E[min(N, C)] = Σ_{n=1}^{C} P(N >= n), exakt aus der Borel-Verteilung."""
    p = pmf if pmf is not None else borel_pmf(mu, c)
    rest, summe = 1.0, 0.0
    for n in range(1, c + 1):
        summe += rest
        rest -= p[n - 1]
    return summe


def tail_borel(mu: float, nmax: int):
    """[P(N >= n) für n = 1..nmax]."""
    p = borel_pmf(mu, nmax)
    out, rest = [], 1.0
    for x in p:
        out.append(rest)
        rest -= x
    return out


# ---------------------------------------------------------------------------------------------------------------------- Höhe gleichverteilter Bäume aus erzeugenden Funktionen

def hoehe_gleichverteilt_exakt(n: int):
    """Exakte Höhenverteilung eines gleichverteilten beschrifteten Wurzelbaums mit n Knoten (n <= 300) aus T_h = z·exp(T_(h-1)), T_0 = z.

    n!·[z^n] T_h zählt die Wurzelbäume mit Höhe <= h; geteilt durch n^(n-1) (alle Wurzelbäume) ist das P(Höhe <= h). Gibt (E[Höhe], [P(Höhe <= h) für h = 0, 1, ...]) zurück.
    Dritter, von Aufzählung und Simulation unabhängiger Weg; Gleitkomma, Genauigkeit etwa 1e-12 (Test)."""
    if n < 1 or n > 300:
        raise ValueError("n muss in 1..300 liegen.")
    log_alle = (n - 1) * math.log(n)
    log_fak = math.lgamma(n + 1)
    t = np.zeros(n + 1)
    t[1] = 1.0
    kum = []
    for _ in range(0, n):
        if t[n] > 0:
            kum.append(min(1.0, math.exp(log_fak + math.log(t[n]) - log_alle)))
        else:
            kum.append(0.0)
        if kum[-1] >= 1.0 - 1e-15:
            break
        # T_(h+1) = z · exp(T_h): b = exp(t) über b_k = (1/k) Σ_{j=1..k} j t_j b_(k-j)
        jt = np.arange(n + 1) * t
        b = np.zeros(n + 1)
        b[0] = 1.0
        for k in range(1, n):
            b[k] = float(np.dot(jt[1 : k + 1], b[:k][::-1])) / k
        t = np.concatenate(([0.0], b[:n]))
    erwartet = math.fsum(1.0 - p for p in kum)
    return erwartet, kum
