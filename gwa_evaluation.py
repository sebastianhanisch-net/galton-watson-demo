"""Analysen der sechs Experimente, Verdikte (reine Funktionen (Art, Text)) und Zahlenformate.

Jede Analyse nimmt nur `Settings` und liefert Zahlen und Listen (cachebar); die App zeichnet sie. Jedes Verdikt bekommt Zahlen, nicht Seeds (tests/test_verdicts.py prüft jede Zahl im Text).
Zählweise der Bäume: gleichverteilt = beschriftet (alle n^(n−2) Bäume gleich wahrscheinlich), rekursiv = alle (n−1)! Elternvektoren gleich wahrscheinlich, Verzweigungsbaum = ebener Baum mit Gewicht."""

import math
from dataclasses import dataclass
from fractions import Fraction

import gwa_aufzaehlung as AU
import gwa_baeume as BA
import gwa_constants as C
import gwa_messung as M
import gwa_prozess as P
import gwa_tabellen as T
import gwa_verteilung as V
from gwa_block import BlockSplitMix64
from gwa_fixpunkt import abbruchgrenze, fixpunkt, generationsgrenze, iterierte


# ---------------------------------------------------------------------------------------------------------------------- Formate

def dz(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma (0,5 / 21,80)."""
    if x != x:
        return "–"
    return f"{x:.{stellen}f}".replace(".", ",")


def ganz(n: int) -> str:
    """Ganze Zahl mit Punkt als Tausendertrenner."""
    return f"{int(n):,}".replace(",", ".")


def mit_se(mittel: float, se: float) -> str:
    """„781,3 (SE 17,9)“ bzw. bei kleinen Werten mit zwei Stellen."""
    stellen = 1 if mittel >= 100 else 2
    return f"{dz(mittel, stellen)} (SE {dz(se, stellen)})"


def prozent(x: float, stellen: int = 1) -> str:
    return dz(100.0 * x, stellen) + " %"


def bruch(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


# ---------------------------------------------------------------------------------------------------------------------- Einstellungen

@dataclass(frozen=True)
class Settings:
    fam: str = C.FAMILIE_STANDARD
    m: float = C.DEFAULT_M
    gewichte: tuple = C.DEFAULT_GEWICHTE
    R: int = C.DEFAULT_R
    seed: int = C.DEFAULT_SEED
    m2: float = C.DEFAULT_M2
    k2: int = C.DEFAULT_K2
    dist3: str = C.DEFAULT_KRITISCH
    g3: int = C.DEFAULT_G3
    modell: str = C.DEFAULT_MODELL
    n_hoehe: int = C.DEFAULT_N_HOEHE
    reps: int = C.DEFAULT_REPS
    n5: int = C.DEFAULT_N5
    mu6: float = C.DEFAULT_MU6


def verteilung_von(s: Settings) -> V.Verteilung:
    """Verteilung der Einstellung; Binomial(2) und Binomial(3) schneiden das Mittel an ihrem Höchstwert ab (2 bzw. 3)."""
    return V.aus_familie(s.fam, s.m, s.gewichte)


def mittel_hinweis(s: Settings) -> str:
    if s.fam == "Binomial(2)" and s.m > 2.0 + 1e-12:
        return "Binomial(2) hat höchstens das Mittel 2; gerechnet wird mit Mittel 2."
    if s.fam == "Binomial(3)" and s.m > 3.0 + 1e-12:
        return "Binomial(3) hat höchstens das Mittel 3; gerechnet wird mit Mittel 3."
    return ""


# ---------------------------------------------------------------------------------------------------------------------- Experiment 1: Fixpunkt gegen Simulation

@dataclass(frozen=True)
class Aussterben:
    ok: bool
    fehler: str
    name: str = ""
    pmf: tuple = ()
    m: float = 0.0
    varianz: float = 0.0
    q: float = 0.0
    regel: str = ""
    kette: tuple = ()
    schritte: int | None = None
    G: int = 0
    C: int | None = None
    R: int = 0
    ausgestorben: int = 0
    ueberlebt: int = 0
    unentschieden: int = 0
    ks: tuple = ()
    exakt_k: tuple = ()
    sim_k: tuple = ()
    hinweis: str = ""


def analyse_aussterben(s: Settings) -> Aussterben:
    if s.fam.startswith("Eigene") and sum(s.gewichte) <= 0:
        return Aussterben(False, "Die fünf Gewichte sind alle 0: eine Verteilung braucht mindestens ein Gewicht über 0.")
    v = verteilung_von(s)
    m = v.mittel
    if 1.0 + 1e-12 < m < P.M_MIN_LIVE:
        return Aussterben(False, f"Bei Mittel {dz(m, 4)} (zwischen 1 und {dz(P.M_MIN_LIVE, 3)}) braucht die Simulation zu lange: die Zahl der Generationen wächst wie 1/(m−1). "
                                 "Wählen Sie ein Mittel von höchstens 1 oder mindestens 1,005; die eingefrorene Tabelle weiter unten zeigt m = 1,01.")
    fp = fixpunkt(v)
    G = generationsgrenze(m)
    cap = abbruchgrenze(fp.q) if fp.q < 1.0 else P.CAP_KEIN
    sim = P.simuliere(v, s.R, G, cap, BlockSplitMix64(M.mix_seed(C.REIHE_APP, 1, s.seed)))
    kmax = min(G, 120)
    ks = tuple(range(0, kmax + 1))
    exakt = tuple(iterierte(v, kmax))
    simk = tuple(sim.ausgestorben_bis(k) / s.R for k in ks)
    return Aussterben(True, "", v.name, v.pmf, m, v.varianz, fp.q, fp.regel, fp.kette, fp.schritte, G, None if cap == P.CAP_KEIN else cap, s.R,
                      sim.ausgestorben, sim.ueberlebt, sim.unentschieden, ks, exakt, simk, mittel_hinweis(s))


def standardfehler(q: float, R: int) -> float:
    """SE = √(q(1−q)/R) mit dem wahren q (nicht dem geschätzten)."""
    return math.sqrt(q * (1.0 - q) / R)


def verdict_aussterben(a: Aussterben) -> tuple[str, str]:
    """Verdikt zu Experiment 1 (aus der Analyse): drei Fälle (q = 0, m <= 1, m > 1)."""
    anteil = a.ausgestorben / a.R
    if a.regel == "p0 = 0":
        return "info", (f"Kein Individuum ist kinderlos (P(0) = 0), deshalb stirbt der Prozess nie aus: **q = 0**. In der Simulation erreichten alle {ganz(a.ueberlebt)} von {ganz(a.R)} Läufen die Größe C = 1; "
                        f"ausgestorben ist keiner ({ganz(a.ausgestorben)}). Das Mittel {dz(a.m)} sagt darüber nichts.")
    if a.regel == "m <= 1":
        if abs(a.m - 1.0) <= 1e-12:
            ende = (f"Im kritischen Fall m = 1 ist q = 1 ein Satz, aber die Simulation sieht bis Generation {a.G} nur {prozent(anteil, 2)} ausgestorben "
                    f"({ganz(a.unentschieden)} von {ganz(a.R)} Läufen leben noch): sie misst nur „ausgestorben bis Generation {a.G}“ (Experiment 3).")
            return "warning", f"Mittel genau 1: **q = 1** (Satz). {ende}"
        return "success", (f"Mittel {dz(a.m)} ≤ 1: **q = 1** (Satz). In der Simulation sind bis Generation {a.G} {ganz(a.ausgestorben)} von {ganz(a.R)} Läufen ausgestorben ({prozent(anteil, 2)}), "
                           f"{ganz(a.unentschieden)} leben noch. Eine Änderung der Familie oder der Form ändert daran nichts; der Fall m ≤ 1 hat keinen Effekt auf q.")
    se = standardfehler(a.q, a.R)
    z = M.z_wert(anteil, a.q, se)
    art = "success" if abs(z) < C.Z_SCHWELLE else "warning"
    text = (f"Die Iteration f(s) = s gibt **q = {dz(a.q, 4)}**; die Simulation mit {ganz(a.R)} Läufen zählt {ganz(a.ausgestorben)} ausgestorbene ({dz(anteil, 4)}), "
            f"der Standardfehler √(q(1−q)/R) ist {dz(se, 4)} und die Abweichung z = {dz(z, 2)}.")
    if abs(z) >= C.Z_SCHWELLE:
        text += f" Das ist eine Abweichung ab |z| = {dz(C.Z_SCHWELLE, 0)}: Simulation und Fixpunkt widersprechen sich hier."
    if a.unentschieden:
        text += f" {ganz(a.unentschieden)} Läufe blieben bis Generation {a.G} unentschieden (weder ausgestorben noch bei {ganz(a.C)}) und zählen nicht als ausgestorben."
    return art, text


# ---------------------------------------------------------------------------------------------------------------------- Experiment 2: der Mittelwert reicht nicht

def zeilen_mittel(m2: float, k2: int) -> list[dict]:
    """Verteilungen mit demselben Mittel m2 (vier Familien) plus Zweipunkt (0 oder K Kinder, je 1/2) und die zwei Gegenbeispiele; alles exakt (Iteration), keine Simulation."""
    zeilen = []
    for name, v in (("Poisson", V.poisson(m2)), ("Binomial(3)", V.binomial(3, min(m2 / 3.0, 1.0))),
                    ("Binomial(2)", V.binomial(2, m2 / 2.0) if m2 <= 2.0 + 1e-12 else None), ("Geometrisch", V.geometrisch(m2 / (1.0 + m2)))):
        if v is None:
            zeilen.append({"name": name, "gleiches_mittel": True, "mittel": None, "varianz": None, "q": None})
            continue
        zeilen.append({"name": name, "gleiches_mittel": True, "mittel": v.mittel, "varianz": v.varianz, "q": fixpunkt(v).q})
    return zeilen + zeilen_zusatz(k2)


def zeilen_zusatz(k2: int) -> list[dict]:
    out = []
    for name, v in ((f"0 oder {k2} Kinder, je 1/2", V.zweipunkt(k2, 0.5)), ("kein Individuum kinderlos (0 / 80 / 20 % auf 0 / 1 / 2 Kinder)", V.eigene((0, 80, 20, 0, 0))),
                    ("0 oder 100 Kinder, P(100) = 0,012", V.zweipunkt(100, 0.012))):
        out.append({"name": name, "gleiches_mittel": False, "mittel": v.mittel, "varianz": v.varianz, "q": fixpunkt(v).q})
    return out


def verdict_mittel(zeilen: list[dict], m2: float) -> tuple[str, str]:
    gleich = [z for z in zeilen if z["gleiches_mittel"] and z["q"] is not None]
    if m2 <= 1.0 + 1e-12:
        return "info", (f"Bei Mittel {dz(m2)} ≤ 1 ist q = 1 für jede Verteilung mit P(1) < 1 (Satz); die Verteilung spielt keine Rolle. Erst bei m > 1 entscheidet sie, wie groß q ist.")
    lo = min(gleich, key=lambda z: z["q"])
    hi = max(gleich, key=lambda z: z["q"])
    ohne = next(z for z in zeilen if z["name"].startswith("kein Individuum kinderlos"))
    return "warning", (f"Bei gleichem Mittel {dz(m2)} liegt q zwischen **{dz(lo['q'], 3)}** ({lo['name']}, σ² = {dz(lo['varianz'], 2)}) und **{dz(hi['q'], 3)}** ({hi['name']}, σ² = {dz(hi['varianz'], 2)}) "
                       f"in den {len(gleich)} gezeigten Verteilungen. Das Mittel allein legt q also nicht fest. Eine Verteilung ohne Kinderlose hat bei Mittel {dz(ohne['mittel'])} sogar **q = {dz(ohne['q'], 0)}**.")


# ---------------------------------------------------------------------------------------------------------------------- Experiment 3: kritischer Fall

KRITISCH_MAKE = {
    "Poisson(1)": lambda: V.poisson(1.0),
    "Binomial(2; 1/2)": lambda: V.binomial(2, 0.5),
    "Geometrisch(a = 1/2)": lambda: V.geometrisch(0.5),
}


KRITISCH_SCHLUESSEL = {"poisson1": "Poisson(1)", "binomial2": "Binomial(2; 1/2)", "geometrisch": "Geometrisch(a = 1/2)"}
KRITISCH_TABELLE_KS = (10, 100, 1000)


def kritisch_tabelle() -> list[dict]:
    """Zeilen der eingefrorenen kritischen Tabelle: Anteil bis Generation k ausgestorben (Simulation, alle Wiederholungen zusammen) gegen den exakten Wert f^k(0)."""
    out = []
    for z in T.lade()["kritisch"]:
        v = KRITISCH_MAKE[KRITISCH_SCHLUESSEL[z["schluessel"]]]()
        ex = iterierte(v, max(KRITISCH_TABELLE_KS))
        gesamt = z["R"] * z["wiederholungen"]
        out.append({"name": v.name, "varianz": v.varianz, "gesamt": gesamt,
                    **{k: {"sim": z["ausgestorben_bis"][str(k)] / gesamt, "exakt": ex[k]} for k in KRITISCH_TABELLE_KS}})
    return out


@dataclass(frozen=True)
class Kritisch:
    name: str
    varianz: float
    G: int
    R: int
    ks: tuple
    exakt_leben: tuple      # 1 − f^k(0)
    sim_leben: tuple
    naeherung: tuple        # 2/(σ² k)
    ausgestorben: int
    exakt_G: float          # f^G(0)


def analyse_kritisch(s: Settings) -> Kritisch:
    v = KRITISCH_MAKE[s.dist3]()
    G = s.g3
    sim = P.simuliere(v, s.R, G, P.CAP_KEIN, BlockSplitMix64(M.mix_seed(C.REIHE_APP, 3, s.seed, G)))
    ex = iterierte(v, G)
    ks = tuple(range(1, G + 1))
    sig2 = v.varianz
    return Kritisch(v.name, sig2, G, s.R, ks, tuple(1.0 - ex[k] for k in ks), tuple(1.0 - sim.ausgestorben_bis(k) / s.R for k in ks),
                    tuple(2.0 / (sig2 * k) for k in ks), sim.ausgestorben, ex[G])


def verdict_kritisch(k: Kritisch) -> tuple[str, str]:
    """Wortlaut nach Gegenlesen A3-B8: die Simulation misst P(ausgestorben bis G), nicht q; wahres q = 1 ist ein Satz."""
    anteil = k.ausgestorben / k.R
    lebt = k.R - k.ausgestorben
    return "warning", (f"Die Simulation zählt **{prozent(anteil, 2)}** der {ganz(k.R)} Prozesse als bis Generation {k.G} ausgestorben ({ganz(lebt)} leben noch); der exakte Wert f^{k.G}(0) ist {dz(k.exakt_G, 4)}. "
                       f"Sie misst nur P(ausgestorben bis Generation {k.G}) und kann nicht sehen, dass der Prozess später noch ausstirbt: das wahre q ist 1 (Satz). "
                       f"Der Anteil, der noch lebt, fällt wie 2/(σ² k) mit σ² = {dz(k.varianz, 2)} nur langsam.")


# ---------------------------------------------------------------------------------------------------------------------- Experiment 4: Höhe

@dataclass(frozen=True)
class Hoehe:
    ok: bool
    fehler: str
    modell: str = ""
    n: int = 0
    reps_wunsch: int = 0
    reps: int = 0
    s: dict = None
    kennzahl: dict = None
    exakt: float | None = None
    konstante_name: str = ""
    quotient: float | None = None
    quotient_se: float | None = None
    hoehen: tuple = ()
    eltern: tuple = ()
    tiefen: tuple = ()
    sekunden: float = 0.0


def hoehe_reps(modell: str, n: int, reps: int) -> int:
    """Wiederholungen, die das Zeitbudget erlaubt (mindestens 2, damit ein Standardfehler existiert)."""
    return max(2, min(reps, C.BUDGET_KNOTEN[modell] // n))


def hoehe_schaetzung_sekunden(modell: str, n: int, reps: int) -> float:
    return C.SEKUNDEN_JE_KNOTEN[modell] * n * hoehe_reps(modell, n, reps)


def konstante(modell: str, n: int):
    """(Name, Wert) der Literaturkonstante des passenden Modells; sonst None: √(2πn) nur für gleichverteilt, e·ln n nur für rekursiv."""
    if modell == "gleichverteilt":
        return "√(2πn)", math.sqrt(2.0 * math.pi * n)
    if modell == "rekursiv":
        return "(e·ln n)", math.e * math.log(n)
    return None


def analyse_hoehe(s: Settings) -> Hoehe:
    from gwa_baeume import N_LIVE_MAX
    if s.n_hoehe > N_LIVE_MAX[s.modell]:
        return Hoehe(False, f"Bei der Regel „{s.modell}“ rechnet die Demo live bis n = {ganz(N_LIVE_MAX[s.modell])} Knoten (Zeitbudget); die eingefrorene Tabelle zeigt n = 10.000 und 100.000.")
    reps = hoehe_reps(s.modell, s.n_hoehe, s.reps)
    st = M.hoehen_stichprobe(s.modell, s.n_hoehe, reps, M.mix_seed(C.REIHE_APP, 4, s.seed, s.n_hoehe), mit_liste=True)
    k = M.hoehen_kennzahlen(st)
    exakt = AU.hoehe_gleichverteilt_exakt(s.n_hoehe)[0] if s.modell == "gleichverteilt" and s.n_hoehe <= C.EXAKT_MAX_N else None
    kon = konstante(s.modell, s.n_hoehe)
    name, q, qse = "", None, None
    if kon:
        name = kon[0]
        q, qse = k["hoehe"] / kon[1], k["hoehe_se"] / kon[1]
    eltern, tiefen = (), ()
    if s.n_hoehe <= C.ZEICHNEN_MAX_N:
        par = BA.eltern(s.modell, s.n_hoehe, BlockSplitMix64(M.mix_seed(C.REIHE_APP, 44, s.seed, s.n_hoehe)))
        eltern, tiefen = tuple(par), tuple(BA.tiefen_allgemein(par))
    return Hoehe(True, "", s.modell, s.n_hoehe, s.reps, reps, st, k, exakt, name, q, qse, tuple(st["hoehen"]), eltern, tiefen,
                 hoehe_schaetzung_sekunden(s.modell, s.n_hoehe, s.reps))


def raster_zeile(modell: str, n: int) -> dict:
    """Eine Zelle der eingefrorenen Höhentabelle mit Mittel und SE."""
    z = T.hoehe_zeile(modell, n)
    k = M.hoehen_kennzahlen(z)
    k.update(modell=modell, n=n, reps=z["reps"])
    return k


def raster_zeilen() -> list[dict]:
    return [raster_zeile(z["modell"], z["n"]) for z in T.lade()["hoehe"]]


def verdict_hoehe(h: Hoehe) -> tuple[str, str]:
    """Verdikt zur Live-Messung (eigener Satz mit eigenem SE; die Zahlen des Rasters stehen im Verdikt darunter)."""
    k = h.kennzahl
    text = (f"Mit der Regel **{h.modell}** (n = {ganz(h.n)}, {ganz(h.reps)} Bäume) ist die mittlere Höhe **{mit_se(k['hoehe'], k['hoehe_se'])}**, "
            f"die mittlere Tiefe eines Knotens {dz(k['tiefe'], 2)} und der Blattanteil {prozent(k['blattanteil'])}.")
    if h.reps < h.reps_wunsch:
        text += f" Das Zeitbudget erlaubte nur {ganz(h.reps)} statt {ganz(h.reps_wunsch)} Bäumen."
    if h.exakt is not None:
        text += f" Exakt (erzeugende Funktionen) ist E[Höhe] = {dz(h.exakt, 4)}."
    if h.quotient is not None:
        text += (f" Höhe ÷ {h.konstante_name} = {mit_se(h.quotient, h.quotient_se)}"
                 + (": diese Konstante gehört zum Grenzwert der Literatur und gilt nur für diese Regel; der Quotient ist keine Messung der Konstante." if h.modell == "gleichverteilt" else
                    ": e·ln n ist die Literaturaussage für den rekursiven Baum (Höhe geteilt durch ln n); der Quotient ist keine Messung der Konstante und liegt bei endlichem n nur in ihrer Nähe."))
    else:
        text += " Für die bevorzugte Anlagerung wird kein Quotient gezeigt: die Konstanten oben gehören zu den anderen Regeln."
    return "info", text


def verdict_hoehe_raster(zeilen: list[dict]) -> tuple[str, str]:
    """Aus den eingefrorenen Zellen: Höhe bei n = 100.000 (gleichverteilt gegen rekursiv) und bei n = 100."""
    def z(modell, n):
        return next(x for x in zeilen if x["modell"] == modell and x["n"] == n)
    g5, r5, g2, r2 = z("gleichverteilt", 100000), z("rekursiv", 100000), z("gleichverteilt", 100), z("rekursiv", 100)
    f5, f5se = M.quotient_se(g5["hoehe"], g5["hoehe_se"], r5["hoehe"], r5["hoehe_se"])
    f2, f2se = M.quotient_se(g2["hoehe"], g2["hoehe_se"], r2["hoehe"], r2["hoehe_se"])
    return "success", (f"Bei n = 100.000 Knoten ist der gleichverteilte beschriftete Baum im Mittel **{mit_se(g5['hoehe'], g5['hoehe_se'])}** hoch, der rekursive Baum **{mit_se(r5['hoehe'], r5['hoehe_se'])}**: "
                       f"das **{dz(f5, 1)}-Fache** (SE {dz(f5se, 1)}). Bei n = 100 sind es nur {dz(g2['hoehe'], 1)} gegen {dz(r2['hoehe'], 1)}, also das {dz(f2, 2)}-Fache (SE {dz(f2se, 2)}): "
                       "der Unterschied wächst mit n und ist kein fester Faktor.")


# ---------------------------------------------------------------------------------------------------------------------- Experiment 5: kleine Bäume (exakt)

@dataclass(frozen=True)
class Klein:
    n: int
    anzahl_gleich: int
    anzahl_rekursiv: int
    anzahl_ebene: int
    gleich: dict
    rekursiv: dict
    poisson1: dict
    e_gleich: Fraction
    e_rekursiv: Fraction
    e_poisson1: Fraction
    poisson_gleich: bool


def analyse_klein(s: Settings) -> Klein:
    n = s.n5
    g = AU.hoehenverteilung_gleichverteilt(n)
    r = AU.hoehenverteilung_rekursiv(n)
    p = AU.hoehenverteilung_poisson1_bedingt(n)
    ebene = sum(1 for _ in AU.lukasiewicz_folgen(n))
    return Klein(n, n ** (n - 2) if n > 1 else 1, math.factorial(n - 1), ebene, g, r, p, AU.erwartung(g), AU.erwartung(r), AU.erwartung(p), p == g)


def verdict_klein(k: Klein) -> tuple[str, str]:
    teil = (f"Bei n = {k.n} Knoten ist E[Höhe] beim gleichverteilten beschrifteten Baum (alle {ganz(k.anzahl_gleich)} Bäume gleich wahrscheinlich) **{bruch(k.e_gleich)} = {dz(float(k.e_gleich), 4)}**, "
            f"beim rekursiven Baum (alle {ganz(k.anzahl_rekursiv)} Elternvektoren gleich wahrscheinlich) **{bruch(k.e_rekursiv)} = {dz(float(k.e_rekursiv), 4)}**.")
    if k.poisson_gleich:
        return "success", teil + (f" Der Poisson(1)-Verzweigungsbaum, bedingt auf genau {k.n} Knoten (Aufzählung aller {ganz(k.anzahl_ebene)} ebenen Bäume mit Gewicht), hat dieselbe Höhenverteilung wie der gleichverteilte beschriftete Baum: "
                                 "bewiesen ist das für jedes n in der Literatur, hier nur für n = 3 bis 7 nachgerechnet.")
    return "error", teil + " Die Höhenverteilung des bedingten Poisson(1)-Baums weicht von der des gleichverteilten Baums ab: das widerspricht dem Satz und wäre ein Fehler im Programm."


# ---------------------------------------------------------------------------------------------------------------------- Experiment 6: Gesamtgröße

@dataclass(frozen=True)
class Gesamt:
    mu: float
    ns: tuple
    tail: tuple             # P(N >= n) exakt
    cs: tuple
    e_min: tuple            # E[min(N, C)] exakt
    mittel_n: float | None  # E[N] = 1/(1−μ), None bei μ = 1
    sim: dict | None        # eingefrorene Simulation (R, Summen), falls μ eingefroren ist


def analyse_gesamt(s: Settings) -> Gesamt:
    mu = round(s.mu6, 6)
    nmax = max(C.GESAMT_CS)
    pmf = AU.borel_pmf(mu, nmax)
    ns = (1, 2, 3, 5, 10, 30, 100, 300, 1000, 3000, 10000)
    rest, tail = 1.0, [1.0]
    tails = {1: 1.0}
    for n in range(1, nmax + 1):
        tails[n + 1] = max(rest - pmf[n - 1], 0.0)
        rest = tails[n + 1]
    sim = None
    for z in T.lade().get("gesamt", []):
        if abs(z["mu"] - mu) < 1e-9:
            sim = z
    return Gesamt(mu, ns, tuple(tails[n] for n in ns), C.GESAMT_CS, tuple(AU.erwartung_min_borel(mu, c, pmf) for c in C.GESAMT_CS),
                  None if mu >= 1.0 - 1e-12 else 1.0 / (1.0 - mu), sim)


def verdict_gesamt(g: Gesamt) -> tuple[str, str]:
    teile = ", ".join(f"C = {ganz(c)}: {dz(e, 2)}" for c, e in zip(g.cs, g.e_min))
    if g.mittel_n is None:
        return "warning", (f"Bei μ = 1 (kritisch) ist die Gesamtgröße fast sicher endlich, aber ihr Mittel ist unendlich: das Mittel von min(N, C) wächst mit C ({teile}); "
                           "eine Simulation mit Abbruchgrenze C kann den Mittelwert der Gesamtgröße deshalb nicht messen.")
    return "info", f"Bei μ = {dz(g.mu)} ist E[N] = 1/(1−μ) = {dz(g.mittel_n, 2)}; das gekappte Mittel E[min(N, C)] ist {teile}: erst eine Abbruchgrenze weit über dem Mittel ändert es nicht mehr."


# ---------------------------------------------------------------------------------------------------------------------- Brücke zum Zufallsgraphen (H5)

def riesenkomponente(c: float) -> float:
    """S = 1 − q des Poisson(c)-Verzweigungsprozesses: der Anteil der Knoten in der Riesenkomponente des Zufallsgraphen G(n, c/n) für n → ∞ (S = 1 − e^(−cS))."""
    return 1.0 - fixpunkt(V.poisson(c)).q


# ---------------------------------------------------------------------------------------------------------------------- Kernbotschaft (aus den eingefrorenen Tabellen)

def kernbotschaft() -> str:
    q4 = [T.fixpunkt_zeile(k)["q"] for k in ("poisson12", "binomial2", "binomial3", "geometrisch12")]
    lo, hi = min(q4), max(q4)
    zeilen = raster_zeilen()
    art, _ = verdict_hoehe_raster(zeilen)
    g5 = next(x for x in zeilen if x["modell"] == "gleichverteilt" and x["n"] == 100000)
    r5 = next(x for x in zeilen if x["modell"] == "rekursiv" and x["n"] == 100000)
    g2 = next(x for x in zeilen if x["modell"] == "gleichverteilt" and x["n"] == 100)
    r2 = next(x for x in zeilen if x["modell"] == "rekursiv" and x["n"] == 100)
    f2, _ = M.quotient_se(g2["hoehe"], g2["hoehe_se"], r2["hoehe"], r2["hoehe_se"])
    return (f"Bei gleichem Mittel 1,2 stirbt der Prozess mit Wahrscheinlichkeit {prozent(lo, 0)} bis {prozent(hi, 0)} aus, je nach Verteilung der Kinderzahl (vier Verteilungen); "
            f"mit „kein Individuum kinderlos“ nie. Und ein „Zufallsbaum“ ohne Regel hat keine Höhe: bei 100.000 Knoten ist der gleichverteilte beschriftete Baum im Mittel {dz(g5['hoehe'], 0)} hoch (Stichprobenmittel, Standardfehler {dz(g5['hoehe_se'], 1)}), "
            f"der rekursive {dz(r5['hoehe'], 1)}, bei 100 Knoten nur das {dz(f2, 1)}-Fache.")
