"""Konstanten: Regler-Grenzen, Voreinstellungen, Messraster, Farben und Presets.

Zufalls-Seeds: die App rechnet mit `REIHE_APP` und dem Zufalls-Seed des Nutzers (`gwa_messung.mix_seed`, je Abschnitt eigener Teil), die eingefrorenen Tabellen mit `REIHE_TABELLEN`
(`tools/gwa_make_tables.py`); beide Reihen sind getrennt, nichts wird auf Zufalls-Seeds abgestimmt, die später bewertet werden."""

from gwa_verteilung import FAMILIEN

# ---------------------------------------------------------------------------------------------------------------------- Regler: Experiment 1 (Fixpunkt gegen Simulation)
FAMILIE_STANDARD = "Poisson"
M_MIN, M_MAX, M_STEP, DEFAULT_M = 0.50, 3.00, 0.01, 1.10
GEWICHT_MIN, GEWICHT_MAX = 0, 100
DEFAULT_GEWICHTE = (20, 30, 25, 15, 10)              # eigene Verteilung auf 0..4 Kinder, Gewichte in % (die Summe wird auf 100 % normiert)
R_MIN, R_MAX, R_STEP, DEFAULT_R = 1000, 20000, 1000, 20000
SEED_MAX, DEFAULT_SEED = 999999, 2026

# ---------------------------------------------------------------------------------------------------------------------- Experiment 2 (der Mittelwert reicht nicht)
M2_MIN, M2_MAX, M2_STEP, DEFAULT_M2 = 0.50, 3.00, 0.05, 1.20
K2_MIN, K2_MAX, DEFAULT_K2 = 2, 100, 10              # Zweipunkt: 0 oder K Kinder, je mit Wahrscheinlichkeit 1/2
BEISPIEL_OHNE_KINDERLOSE = (0.0, 0.8, 0.2)           # P(0) = 0, P(1) = 0,8, P(2) = 0,2: m = 1,2 und q = 0
BEISPIEL_SELTENER_GROSSER_WURF = (100, 0.012)        # 0 oder 100 Kinder mit P(100) = 0,012: m = 1,2 und q = 0,9962 (Gegenleser B)

# ---------------------------------------------------------------------------------------------------------------------- Experiment 3 (kritisch)
KRITISCH_VERTEILUNGEN = ("Poisson(1)", "Binomial(2; 1/2)", "Geometrisch(a = 1/2)")
DEFAULT_KRITISCH = KRITISCH_VERTEILUNGEN[0]
G3_WERTE = (50, 200, 1000)
DEFAULT_G3 = 50
KRITISCH_KS = (5, 10, 25, 50, 100, 200)               # Generationen, für die Simulation und exakter Wert verglichen werden

# ---------------------------------------------------------------------------------------------------------------------- Experiment 4 (Höhe)
N_HOEHE_WERTE = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 1000000)
DEFAULT_N_HOEHE = 1000
DEFAULT_MODELL = "gleichverteilt"
REPS_MIN, REPS_MAX, REPS_STEP, DEFAULT_REPS = 10, 400, 10, 100
# Zeitbudget der Live-Läufe: höchstens so viele Knoten je Regel (Wiederholungen × n), damit eine Regel lokal in unter etwa einer Sekunde fertig ist.
BUDGET_KNOTEN = {"gleichverteilt": 2_500_000, "rekursiv": 5_000_000, "bevorzugt": 1_500_000}
SEKUNDEN_JE_KNOTEN = {"gleichverteilt": 3.0e-7, "rekursiv": 1.3e-7, "bevorzugt": 4.0e-7}   # grobe Richtwerte, auf einem Entwicklungsrechner gemessen
ZEICHNEN_MAX_N = 60
EXAKT_MAX_N = 300                                     # größtes n der exakten Höhe aus erzeugenden Funktionen (n! und e^n bleiben im Gleitkomma)

# ---------------------------------------------------------------------------------------------------------------------- Experiment 5 (kleine Bäume) und 6 (Gesamtgröße)
N5_MIN, N5_MAX, DEFAULT_N5 = 3, 7, 5
MU6_MIN, MU6_MAX, MU6_STEP, DEFAULT_MU6 = 0.50, 1.00, 0.05, 0.90
GESAMT_CS = (100, 1000, 10000)
GESAMT_NS = (10, 30, 100, 300, 1000, 3000, 10000)

# ---------------------------------------------------------------------------------------------------------------------- Messreihen, Schwellen
REIHE_APP = 100393                                    # Messreihe der App (mix_seed-Teil 0)
REIHE_TABELLEN = 200393                               # Messreihe der eingefrorenen Tabellen (getrennt von der App)
Z_SCHWELLE = 3.0                                      # |z| >= 3 gilt als Abweichung (vor dem Lauf festgelegt)

COLOR_MAIN = "#2F6B65"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"
COLOR_ACCENT = "#d95f02"
COLOR_BAD = "#b03a2e"
MODELL_FARBEN = {"gleichverteilt": "#2F6B65", "rekursiv": "#d95f02", "bevorzugt": "#4c78a8"}

# ---------------------------------------------------------------------------------------------------------------------- Presets
# Schlüssel eines Presets: fam, m, w0..w4 (Gewichte), R, seed, m2, k2, dist3, g3, n_hoehe, reps, n5, mu6; fehlt einer, gilt die Voreinstellung.
PRESETS = {
    "Standardfall: Poisson(1,1) gegen Simulation": {},
    "Unterkritisch: Poisson(0,9), q = 1": {"m": 0.90},
    "Mittel 1,2 mit Binomial(2)": {"fam": "Binomial(2)", "m": 1.20},
    "Kein Individuum kinderlos": {"fam": FAMILIEN[4], "w0": 0, "w1": 80, "w2": 20, "w3": 0, "w4": 0},
    "Nahe am Kritischen: Poisson(1,02)": {"m": 1.02},
    "Kritisch: Poisson(1), G = 200": {"m": 1.00, "g3": 200},
    "0 oder 100 Kinder": {"k2": 100},
    "Höhe bei n = 100.000": {"n_hoehe": 100000},
    "Höhe bei n = 100": {"n_hoehe": 100},
    "Kleine Bäume: n = 4": {"n5": 4},
    "Gesamtgröße: kritisch (μ = 1)": {"mu6": 1.00},
}
PRESET_HELP = {
    "Standardfall: Poisson(1,1) gegen Simulation": "Experiment 1: Fixpunkt und Simulation bei Poisson mit Mittel 1,1 (20.000 Läufe). Alle anderen Abschnitte stehen in ihrer Voreinstellung.",
    "Unterkritisch: Poisson(0,9), q = 1": "Experiment 1 ohne Effekt: bei Mittel 0,9 ist q = 1; die Simulation zeigt, wie viele der 20.000 Prozesse bis Generation 400 ausgestorben sind.",
    "Mittel 1,2 mit Binomial(2)": "Experiment 1 mit Binomial(2; 0,6): Mittel 1,2 und trotzdem q = 0,444 (bei Poisson(1,2) ist es 0,686).",
    "Kein Individuum kinderlos": "Experiment 1 mit eigener Verteilung 0 / 80 / 20 / 0 / 0 % auf 0 bis 4 Kinder: Mittel 1,2, aber q = 0, der Prozess stirbt nie aus.",
    "Nahe am Kritischen: Poisson(1,02)": "Experiment 1 bei Mittel 1,02: q liegt nahe bei 1, Abbruchgrenze C und Generationsgrenze G sind groß; die Simulation dauert länger als sonst.",
    "Kritisch: Poisson(1), G = 200": "Experiment 1 bei Mittel genau 1 (q = 1) und Experiment 3 mit G = 200: die Simulation misst nur „ausgestorben bis zur Generation G“, nicht q.",
    "0 oder 100 Kinder": "Experiment 2: 0 oder 100 Kinder mit je 1/2, Mittel 50, und q ist trotzdem etwa 1/2.",
    "Höhe bei n = 100.000": "Experiment 4 bei 100.000 Knoten: gleichverteilter beschrifteter Baum gegen rekursiven Baum gegen bevorzugte Anlagerung (wenige Wiederholungen wegen des Zeitbudgets).",
    "Höhe bei n = 100": "Experiment 4 bei 100 Knoten: der Unterschied zwischen den Regeln ist hier klein.",
    "Kleine Bäume: n = 4": "Experiment 5: alle 16 beschrifteten Bäume mit 4 Knoten und alle 6 rekursiven Bäume, E[Höhe] = 37/16 gegen 2.",
    "Gesamtgröße: kritisch (μ = 1)": "Experiment 6: Gesamtgröße eines kritischen Poisson(1)-Prozesses; das Mittel von min(N, C) wächst mit √C.",
}
