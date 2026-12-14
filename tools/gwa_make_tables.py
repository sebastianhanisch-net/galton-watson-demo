"""Erzeugt die eingefrorenen Messtabellen `gwa_eingefroren.json` neu; mit `--check` rechnet es die kleinen Zellen neu und vergleicht.

Aufruf (aus dem Demo-Ordner; Python des Test-venv, jeder Aufruf mit `< /dev/null`, `OMP_NUM_THREADS=1`):
  python tools/gwa_make_tables.py            # alles rechnen (etwa eine Minute), schreibt gwa_eingefroren.json und gibt GESAMT aus
  python tools/gwa_make_tables.py --check    # nur die kleinen Zellen neu rechnen und mit der Datei vergleichen

ENTSCHEIDUNGSREGELN VOR DEM LAUF (Messreihe REIHE_TABELLEN; je Tabelle und Zelle ein eigener Zufalls-Seed `mix_seed(REIHE, Tabelle, ...)`, nichts wird abgestimmt):
* Aussterben: Z₀ = 1; „ausgestorben“ = Z_g = 0 für ein g <= G, „überlebt“ = Z_g >= C mit C = ⌈ln 10⁻⁶ / ln q⌉, sonst „unentschieden“; G = max(400, ⌈40/(m−1)⌉); R = 20.000 Läufe je Zelle.
  Maß der Abweichung: z = (ausgestorben/R − q) / √(q(1−q)/R) mit dem wahren q aus der Iteration. Ein Wert gilt als abweichend bei |z| >= 3 (Z_SCHWELLE);
  bei 14 Zellen mit richtigem Verfahren ist höchstens 1 Abweichung zu erwarten (0,27 % je Zelle), jede Abweichung wird im Bericht genannt, nicht weggestimmt.
* Kritischer Fall: 3 Verteilungen mit m = 1, je 5 Wiederholungen mit 20.000 Läufen und G = 1000, ohne Abbruch; gezählt wird je k, wie viele bis Generation k ausgestorben sind.
  Verglichen wird mit dem exakten f^k(0) (Iteration) und mit 2/(σ² k).
* Höhe: Wurzelbäume mit n Knoten nach drei Regeln (gleichverteilt, rekursiv, bevorzugt); je Zelle `reps` Bäume (Tabelle HOEHE unten); Höhe = Kanten des längsten Wegs von der Wurzel.
  Gleichverteilt: Erwartung der Höhe exakt aus erzeugenden Funktionen (n <= 300); mittlere Tiefe und Blattanteil: rekursiv H_n − 1 und 1/2 (exakt), gleichverteilt Blattanteil (n−1)(1−1/n)^(n−2)/n.
  Abweichung ebenfalls bei |z| >= 3.
* Gesamtgröße: Poisson(1) und Poisson(0,9), 200.000 Läufe, Abbruch bei Gesamtgröße >= 10.000; gezählt Σ min(N, C) für C = 100, 1000, 10.000 und die Zahl der Läufe mit N >= n.
  Verglichen mit der exakten Borel-Verteilung (Abweichung |z| >= 3 wie oben, SE aus den Summen der Quadrate).
* Prüfungen (zählen als Prüfungen, jede Verletzung ist ein Fehler): ausgestorben + überlebt + unentschieden = R; q aus der Iteration erfüllt f(q) = q auf 1e-12;
  Größen N >= 1; keine Zelle ohne Wiederholungen. Abweichungen bei |z| >= 3 sind ein Befund, kein Fehler."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gwa_aufzaehlung as AU  # noqa: E402
import gwa_constants as C  # noqa: E402
import gwa_messung as M  # noqa: E402
import gwa_verteilung as V  # noqa: E402
from gwa_fixpunkt import fixpunkt, iterierte  # noqa: E402

DATEI = Path(__file__).resolve().parent.parent / "gwa_eingefroren.json"
REIHE = C.REIHE_TABELLEN
R_AUSSTERBEN = 20000

FIXPUNKT_VERTEILUNGEN = (
    ("poisson11", lambda: V.poisson(1.1)),
    ("poisson12", lambda: V.poisson(1.2)),
    ("poisson2", lambda: V.poisson(2.0)),
    ("binomial2", lambda: V.binomial(2, 0.6)),
    ("binomial3", lambda: V.binomial(3, 0.4)),
    ("geometrisch12", lambda: V.geometrisch(1.2 / 2.2)),
    ("nullzwei", lambda: V.zweipunkt(2, 0.6)),
    ("poisson09", lambda: V.poisson(0.9)),
    ("immer_eins", lambda: V.eigene((0, 100, 0, 0, 0))),
    ("keine_kinderlosen", lambda: V.eigene((0, 80, 20, 0, 0))),
    ("null_oder_100", lambda: V.zweipunkt(100, 0.5)),
    ("null_oder_100_selten", lambda: V.zweipunkt(100, 0.012)),
)
NAHKRITISCH = (1.2, 1.1, 1.05, 1.02, 1.01)
KRITISCH_VERTEILUNGEN = (("poisson1", lambda: V.poisson(1.0)), ("binomial2", lambda: V.binomial(2, 0.5)), ("geometrisch", lambda: V.geometrisch(0.5)))
KRITISCH_KS = (5, 10, 25, 50, 100, 200, 1000)
KRITISCH_G, KRITISCH_WIEDERHOLUNGEN = 1000, 5
HOEHE = {   # Modell -> {n: Wiederholungen}
    "gleichverteilt": {100: 400, 1000: 300, 10000: 200, 100000: 100},
    "rekursiv": {100: 2000, 1000: 1000, 10000: 400, 100000: 200, 1000000: 50},
    "bevorzugt": {100: 2000, 1000: 1000, 10000: 400, 100000: 200, 1000000: 50},
}
GESAMT_VERTEILUNGEN = (("poisson1", lambda: V.poisson(1.0), 1.0), ("poisson09", lambda: V.poisson(0.9), 0.9))
GESAMT_R, GESAMT_CMAX = 200000, 10000
CHECK_HOEHE_N = 1000          # --check rechnet nur Höhezellen bis zu diesem n neu
CHECK_NAH_MIN = 1.05          # --check lässt die langsamen Zellen mit m < 1,05 aus


class Zaehler:
    def __init__(self):
        self.n = 0
        self.fehler = 0
        self.abweichungen = []
        self.meldungen = []

    def pruefe(self, ok, text):
        self.n += 1
        if not ok:
            self.fehler += 1
            if len(self.meldungen) < 30:
                self.meldungen.append(text)

    def abweichung(self, text):
        self.abweichungen.append(text)


def zeile_aussterben(name, v, seed, z, G=None):
    zeile = M.aussterben_zeile(v, R_AUSSTERBEN, seed, G)
    fp = fixpunkt(v)
    zeile["schluessel"] = name
    z.pruefe(zeile["ausgestorben"] + zeile["ueberlebt"] + zeile["unentschieden"] == zeile["R"], f"{name}: Summe der Ausgänge != R")
    f = V.pgf_geschlossen(v, fp.q)
    z.pruefe(abs(f - fp.q) <= 1e-12, f"{name}: f(q) != q ({f} gegen {fp.q})")
    if 0.0 < fp.q < 1.0:
        zz = M.abweichung_z(zeile)
        zeile["z"] = zz
        if abs(zz) >= C.Z_SCHWELLE:
            z.abweichung(f"Aussterben {name}: z = {zz:.2f}")
    return zeile


def tabelle_fixpunkt(z):
    return [zeile_aussterben(name, make(), M.mix_seed(REIHE, 1, i), z) for i, (name, make) in enumerate(FIXPUNKT_VERTEILUNGEN)]


def tabelle_nahkritisch(z, check):
    return [zeile_aussterben(f"poisson{m}", V.poisson(m), M.mix_seed(REIHE, 2, round(100 * m)), z)
            for m in NAHKRITISCH if not check or m >= CHECK_NAH_MIN]


def tabelle_kritisch(z):
    out = []
    for i, (name, make) in enumerate(KRITISCH_VERTEILUNGEN):
        v = make()
        zeile = M.kritisch_zeile(v, R_AUSSTERBEN, KRITISCH_G, KRITISCH_WIEDERHOLUNGEN, M.mix_seed(REIHE, 3, i), KRITISCH_KS)
        zeile["schluessel"] = name
        z.pruefe(abs(v.mittel - 1.0) < 1e-12, f"kritisch {name}: m != 1")
        out.append(zeile)
    return out


def zeile_hoehe(modell, n, reps, seed, z):
    s = M.hoehen_stichprobe(modell, n, reps, seed)
    k = M.hoehen_kennzahlen(s)
    z.pruefe(reps >= 2, f"Höhe {modell} n={n}: zu wenige Wiederholungen")
    pruef = []
    if modell == "gleichverteilt":
        if n <= C.EXAKT_MAX_N:
            ex, _ = AU.hoehe_gleichverteilt_exakt(n)
            s["hoehe_exakt"] = ex
            pruef.append(("Höhe", k["hoehe"], ex, k["hoehe_se"]))
        bl = M.blattanteil_gleichverteilt_exakt(n)
        pruef.append(("Blattanteil", k["blattanteil"], bl, k["blattanteil_se"]))
    elif modell == "rekursiv":
        pruef.append(("mittlere Tiefe", k["tiefe"], M.tiefe_rekursiv_exakt(n), k["tiefe_se"]))
        pruef.append(("Blattanteil", k["blattanteil"], 0.5, k["blattanteil_se"]))
    for was, wert, erw, se in pruef:
        zz = M.z_wert(wert, erw, se)
        if abs(zz) >= C.Z_SCHWELLE:
            z.abweichung(f"Höhe {modell} n={n} {was}: z = {zz:.2f}")
    return s


def tabelle_hoehe(z, check):
    out = []
    for j, (modell, zellen) in enumerate(HOEHE.items()):
        for n, reps in zellen.items():
            if check and n > CHECK_HOEHE_N:
                continue
            out.append(zeile_hoehe(modell, n, reps, M.mix_seed(REIHE, 4, j, n), z))
    return out


def tabelle_gesamt(z):
    out = []
    for i, (name, make, mu) in enumerate(GESAMT_VERTEILUNGEN):
        v = make()
        zeile = M.gesamtgroesse_zeile(v, GESAMT_R, GESAMT_CMAX, C.GESAMT_CS, C.GESAMT_NS, M.mix_seed(REIHE, 5, i))
        zeile["schluessel"] = name
        zeile["mu"] = mu
        z.pruefe(zeile["summe_min"]["100"] >= zeile["R"], f"Gesamtgröße {name}: N < 1")
        pmf = AU.borel_pmf(mu, GESAMT_CMAX)
        for c in C.GESAMT_CS:
            ex = AU.erwartung_min_borel(mu, c, pmf)
            m_, se = M.mittel_se(zeile["summe_min"][str(c)], zeile["summe_min2"][str(c)], zeile["R"])
            zz = M.z_wert(m_, ex, se)
            if abs(zz) >= C.Z_SCHWELLE:
                z.abweichung(f"Gesamtgröße {name} C={c}: z = {zz:.2f}")
        out.append(zeile)
    return out


def rechne(check):
    z = Zaehler()
    t0 = time.time()
    tab = {}
    print("Aussterben ...", flush=True)
    tab["fixpunkt"] = tabelle_fixpunkt(z)
    tab["nahkritisch"] = tabelle_nahkritisch(z, check)
    print(f"  {time.time() - t0:.0f} s; kritisch ...", flush=True)
    tab["kritisch"] = tabelle_kritisch(z)
    print(f"  {time.time() - t0:.0f} s; Höhe ...", flush=True)
    tab["hoehe"] = tabelle_hoehe(z, check)
    print(f"  {time.time() - t0:.0f} s; Gesamtgröße ...", flush=True)
    if not check:
        tab["gesamt"] = tabelle_gesamt(z)
    tab["meta"] = {"reihe": REIHE, "pruefungen": z.n, "fehler": z.fehler, "abweichungen_z3": z.abweichungen}
    print(f"  {time.time() - t0:.0f} s", flush=True)
    return tab, z


def gleich(a, b, pfad=""):
    """Vergleicht rekursiv; ganze Zahlen exakt, Gleitkommazahlen mit relativer Toleranz 1e-9, Rest exakt. Gibt Liste der Abweichungen zurück."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out.append(f"{pfad}/{k}: nur in einer Seite")
            else:
                out += gleich(a[k], b[k], f"{pfad}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{pfad}: Länge {len(a)} gegen {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += gleich(x, y, f"{pfad}[{i}]")
        return out
    if isinstance(a, float) or isinstance(b, float):
        ok = math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        return [] if ok else [f"{pfad}: {a} gegen {b}"]
    return [] if a == b else [f"{pfad}: {a} gegen {b}"]


def teilmenge(alt, neu):
    """Aus der vollen Datei nur die Zellen, die der Check-Lauf `neu` enthält (gleicher Schlüssel bzw. gleiches Modell und n)."""
    out = {}
    out["fixpunkt"] = alt["fixpunkt"]
    out["kritisch"] = alt["kritisch"]
    nah = {x["schluessel"] for x in neu["nahkritisch"]}
    out["nahkritisch"] = [x for x in alt["nahkritisch"] if x["schluessel"] in nah]
    zellen = {(x["modell"], x["n"]) for x in neu["hoehe"]}
    out["hoehe"] = [x for x in alt["hoehe"] if (x["modell"], x["n"]) in zellen]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="kleine Zellen neu rechnen und mit der Datei vergleichen")
    args = ap.parse_args()
    tab, z = rechne(args.check)
    if args.check:
        alt = json.loads(DATEI.read_text(encoding="utf-8"))
        neu = {k: v for k, v in tab.items() if k != "meta"}
        diffs = gleich(teilmenge(alt, neu), neu)
        print(f"GESAMT: {z.n} Prüfungen, {z.fehler} Fehler (davon {len(diffs)} abweichende Zeilen gegen die Datei)")
        for d in diffs[:20] + z.meldungen[:20]:
            print("  ", d)
        sys.exit(1 if z.fehler or diffs else 0)
    DATEI.write_text(json.dumps(tab, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"GESAMT: {z.n} Prüfungen, {z.fehler} Fehler; Abweichungen |z| >= {C.Z_SCHWELLE}: {len(z.abweichungen)}")
    for m in z.meldungen + z.abweichungen:
        print("  ", m)
    sys.exit(1 if z.fehler else 0)


if __name__ == "__main__":
    main()
