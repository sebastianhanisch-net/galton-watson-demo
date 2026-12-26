# Galton–Watson: Stirbt die Familie aus, wie hoch wird der Zufallsbaum? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-galton-watson-demo.streamlit.app/)**

Interaktive Konzept-Demo zum **Verzweigungsprozess** (englisch Galton–Watson process), ein Stück der Linie „Bäume zählen“ von [Sebastian Hanisch](https://sebastianhanisch.net). Das Repository gehört zu `github.com/sebastianhanisch-net/galton-watson-demo`. Die Demo rechnet die Aussterbewahrscheinlichkeit aus der erzeugenden Funktion, prüft sie an einer Simulation, zeigt, dass das Mittel der Kinderzahl allein nicht reicht und dass die Simulation im kritischen Fall nur „ausgestorben bis Generation G“ misst, und vergleicht die Höhe von Zufallsbäumen nach drei Erzeugungsregeln. Sie knüpft an die Demo `pruefer-code-demo` an (dort steht der gleichverteilte beschriftete Baum, hier seine Höhe) und nennt `gleichverteilt-ziehen-demo` und `zufallsgraph-demo` nur. Alle Daten sind erfunden; die Demo gibt keine Beratung. Anwendungsbeispiel: eine Familie mit erfundenen Zahlen, in der jedes Mitglied Kinder bekommt oder nicht; stirbt der Familienname aus?

## Kernfrage und Kernbotschaft

**Stirbt der Prozess aus, und wie hoch wird ein „Zufallsbaum“?** Antwort in einem Absatz (gerechnet und gemessen, Zählweise: Wurzelbäume mit beschrifteten Knoten, ein Individuum in Generation 0):

Bei gleichem Mittel 1,2 stirbt der Prozess mit Wahrscheinlichkeit 44 % bis 83 % aus, je nach Verteilung der Kinderzahl (vier Verteilungen); mit „kein Individuum kinderlos“ nie. Und ein „Zufallsbaum“ ohne Regel hat keine Höhe: bei 100.000 Knoten ist der gleichverteilte beschriftete Baum im Mittel 764 hoch (Stichprobenmittel, Standardfehler 14,5), der rekursive 25,5, bei 100 Knoten nur das 2,5-Fache.

Was die Aussage **nicht** sagt: nichts über Prozesse mit mehreren Typen oder abhängigen Kinderzahlen, nichts über andere Bäume als die drei Regeln, und die Höhenzahlen gelten für diese Regeln, nicht für „Bäume im Allgemeinen“.

## Modell

* **Prozess:** Z₀ = 1; jedes Individuum bekommt unabhängig k Kinder mit Wahrscheinlichkeit pₖ (ein Typ, dieselbe Verteilung); Z_{g+1} ist die Summe der Kinder der Generation g. Mittel m = Σ k·pₖ, Varianz σ², erzeugende Funktion f(s) = Σ pₖ sᵏ. Familien: Poisson, Binomial(3), Binomial(2), Geometrisch (alle mit eingestelltem Mittel), eine eigene Verteilung auf 0 bis 4 Kinder und die Zweipunkt-Verteilung „0 oder K Kinder“.
* **Aussterbewahrscheinlichkeit q:** die kleinste Lösung von f(s) = s in [0, 1], gerechnet durch die Iteration s₀ = 0, s_{k+1} = f(s_k); f^g(0) ist die Wahrscheinlichkeit, dass Generation g leer ist. Die Sätze „m ≤ 1 gibt q = 1“ (außer P(1) = 1) und „m > 1 gibt q < 1“ sind bewiesen (Lyons und Peres, Folgerung 5.3 und Satz 5.4); „P(0) = 0 gibt q = 0“ ist klar, weil dann keine Generation leer werden kann. Die Demo misst diese Sätze nur.
* **Simulationsregel:** „ausgestorben“ heißt Z_g = 0 für ein g ≤ G; „überlebt“ heißt Z_g ≥ C mit C = ⌈ln 10⁻⁶ / ln q⌉ (ein späteres Aussterben hat dann höchstens die Wahrscheinlichkeit 10⁻⁶); „unentschieden“ heißt keins von beidem bis G. G = max(400, ⌈40/(m−1)⌉). Die Prüfung auf Aussterben kommt vor der Prüfung auf C.
* **Zufallsbäume:** Zählweise immer genannt. **gleichverteilt** = alle n^(n−2) beschrifteten Bäume gleich wahrscheinlich (Prüfer-Code; die Wurzel ist der Knoten n−1, die Verteilung hängt nicht vom Namen der Wurzel ab, Test). **rekursiv** (englisch random recursive tree) = Knoten i hängt an einen gleichverteilt gewählten Knoten unter 0 bis i−1. **bevorzugt** = lineare bevorzugte Anlagerung (englisch preferential attachment), Start mit einer Kante, Elternwahl proportional zum Grad. Höhe = Zahl der Kanten des längsten Wegs von der Wurzel.
* Die Formeln stehen vollständig im 📐-Expander der App.

## Methodik

Zufall: ein exakt festgelegter SplitMix64 (`gwa_rng.py`, Kopie der Vorlage, per Hash geprüft) und seine blockweise Fassung `gwa_block.py` (die Vorlage liefert eine Zahl je Aufruf; die Blockfassung rechnet den Zähler `Zustand + i·γ` vektorisiert und ist in `tests/test_block.py` auf mehr als 10.000 Werten gleich der Vorlage). Der Prüfer-Dekoder `gwa_pruefer.py` ist eine eigene Kopie aus `pruefer-code-demo` mit Kopier-Test und Handwert H1 (nichts wird importiert). Jeder Zufalls-Seed einer Messung entsteht aus Messreihe, Abschnitt und Zelle (`mix_seed`), die Messreihe der App und die der eingefrorenen Tabellen sind getrennt. Stichproben werden als ganzzahlige Summen und Summen der Quadrate gehalten (Mittel und Standardfehler daraus). Die Abweichung der Simulation vom Fixpunkt ist z = (Anteil − q)/√(q(1−q)/R) mit dem wahren q; ab |z| ≥ 3 gilt sie als Abweichung (vor den Läufen festgelegt). Teure Raster liegen eingefroren in `gwa_eingefroren.json` (Erzeuger `tools/gwa_make_tables.py`, `--check` rechnet die kleinen Zellen neu und vergleicht; Ganzzahlen exakt, Gleitkommazahlen mit relativer Toleranz 10⁻⁹). Live gerechnet wird, was in wenigen Sekunden fertig ist (20.000 Läufe; Bäume bis 100.000 Knoten bei gleichverteilt, bis 1.000.000 bei den anderen Regeln, mit Zeitbudget).

## Befunde (gemessen oder exakt gerechnet)

Die Zahlen dieser Tabelle prüft `tests/test_claims.py`: wo es einen anderen Rechenweg gibt, auf diesem (z. B. Halbierung statt Iteration), sonst nur als Abgleich mit den Summen der eingefrorenen Tabellen und mit dem Wortlaut; der Test beweist also die Zahl nicht in jedem Fall unabhängig von der Demo. Zähleinheit je Befund in der Zeile.

| Frage | Befund (Voraussetzung) |
|---|---|
| Stimmt die Simulation mit dem Fixpunkt überein? | Bei sieben Verteilungen mit m > 1 (Poisson 1,1, 1,2 und 2; Binomial(2; 0,6); Binomial(3; 0,4); Geometrisch mit Mittel 1,2; „0 oder 2 Kinder“ mit P(2) = 0,6) liegt der Anteil der ausgestorbenen Prozesse in je 20.000 Läufen höchstens 1,67 Standardfehler von q entfernt (bei diesen Zufalls-Seeds; bei anderen Zufalls-Seeds bis etwa 2,5); alle Läufe sind entschieden (0 unentschieden). |
| Reicht das Mittel? | Bei Mittel 1,2 ist q für Poisson 0,686, Binomial(2) 0,444, Binomial(3) 0,557, Geometrisch 0,833 (exakt 4/9 und 5/6 bei den zwei geschlossenen Fällen): Spanne 0,444 bis 0,833 **in diesen vier Verteilungen**. Ohne Kinderlose (0 / 80 / 20 % auf 0 / 1 / 2 Kinder) ist q = 0, und „0 oder 100 Kinder“ mit P(100) = 0,012 hat ebenfalls Mittel 1,2 und q = 0,9962. „0 oder 100 Kinder je 1/2“ hat Mittel 50 und q = 0,5000 (\|z\| = 0,76). |
| Unterkritisch | Bei Poisson(0,9) sind in 20.000 Läufen alle 20.000 bis Generation 400 ausgestorben (Anteil 1,0000); q = 1 ist hier trivial. Die Zahl 0,990 des Plans gilt nur für den kritischen Fall (Mittel 1). |
| Nahe am Kritischen | Poisson 1,2 / 1,1 / 1,05 / 1,02 / 1,01: q = 0,686 / 0,824 / 0,906 / 0,961 / 0,980; Abbruchgrenze C = 37 / 72 / 141 / 348 / 694, Generationsgrenze G = 400 / 400 / 800 / 2.000 / 4.000; alle \|z\| ≤ 0,80, 0 unentschieden. |
| Kritischer Fall | Poisson(1), exakt gerechnet: f⁵(0) = 0,7319, f²⁰⁰(0) = 0,9902, f¹⁰⁰⁰(0) = 0,9980; eine Simulation bis G = 200 kann nur etwa 99,0 % ausgestorben zeigen, obwohl q = 1 ist. Der Anteil, der noch lebt, mal kσ²/2 liegt bei k = 100 und 1.000 unter 1 (0,968 und 0,996 bei Poisson(1); 0,931 und 0,990 bei Binomial(2; 1/2); 0,990 und 0,999 bei Geometrisch(1/2)), ist also bei k = 1.000 näher an 1 als bei k = 100 (nur diese zwei Werte von k gemessen); dass er mit wachsendem k gegen 1 strebt, ist Kolmogorovs Abschätzung (Lyons und Peres, Satz 12.7 (i)), nicht gemessen. 5 Wiederholungen mit je 20.000 Läufen stimmen mit dem exakten f^k(0) überein. |
| Wie hoch sind Zufallsbäume? | Mittlere Höhe in Kanten ab der Wurzel, eingefrorene Tabelle: gleichverteilt n = 100: 21,5 (SE 0,25), 1.000: 75,7 (0,96), 10.000: 243,8 (3,9), 100.000: 764,0 (SE 14,5); rekursiv n = 100: 8,52, 1.000: 13,9, 10.000: 19,6, 100.000: 25,50 (SE 0,12), 1.000.000: 31,6 (SE 0,28); bevorzugt n = 100: 6,32, 100.000: 17,46, 1.000.000: 21,2. Bei n = 100.000 ist gleichverteilt das 30,0-Fache (SE 0,6) von rekursiv, bei n = 100 das 2,52-Fache (SE 0,03). |
| Exakte Höhe gleichverteilter Bäume | E[Höhe] = 21,7956 bei n = 100 und 39,9594 bei n = 300 (erzeugende Funktionen, in der Demo bis n = 300 gerechnet); die Stichprobe n = 100 liegt 1,2 Standardfehler darunter (21,50). Verhältnis zu √(2πn): 0,870 (n = 100), 0,920 (n = 300); die Stichprobe bei n = 100.000 gibt 0,964 (SE 0,018), bei rekursiv Höhe ÷ (e·ln n) 0,68 (n = 100) bis 0,84 (n = 10⁶). Die Konstanten sind Literaturaussagen. Der exakte Quotient steigt mit n; bei rekursiv steigen auch die Stichproben-Quotienten (0,68 / 0,74 / 0,78 / 0,81 / 0,84 für n = 100 bis 10⁶), bei gleichverteilt (0,858 / 0,954 / 0,973 / 0,964 für n = 100 bis 100.000) nicht durchgehend: der Rückgang von 0,973 auf 0,964 liegt innerhalb der Standardfehler. Alle gemessenen Quotienten liegen unter 1. |
| Blätter und Tiefe | Blattanteil: rekursiv 0,500 (exakt 1/2), gleichverteilt 0,368 bei n ≥ 1.000 (exakt (n−1)(1−1/n)^(n−2)/n, gegen 1/e), bevorzugt 0,667 bei n = 10⁶ (Messung, ohne Formel in der Demo). Mittlere Tiefe rekursiv H_n − 1: bei n = 100 Stichprobe 4,21, exakt 4,19. |
| Kleine Bäume (Aufzählung) | E[Höhe] gleichverteilt/rekursiv: n = 3: 5/3 und 3/2, n = 4: 37/16 und 2, n = 7: 64243/16807 = 3,8224 und 2129/720 = 2,9569. Der Poisson(1)-Verzweigungsbaum, bedingt auf n Knoten (alle ebenen Bäume, Gewicht 1/∏kᵢ!), hat dieselbe Höhenverteilung wie der gleichverteilte beschriftete Baum, exakt in Brüchen für n = 3 bis 7. |
| Gesamtgröße | Poisson(0,9): E[min(N, C)] exakt (Borel-Verteilung) 8,51 / 10,00 / 10,00 für C = 100 / 1.000 / 10.000, Simulation (200.000 Läufe) 8,54 / 10,05 / 10,05 (alle \|z\| < 1). Poisson(1) (kritisch): 15,30 / 49,80 / 158,91, es wächst mit C; Simulation 15,24 / 49,67 / 156,82. |
| Brücke zum Zufallsgraphen | Bei Poisson(c) gibt S = 1 − q: c = 1,5 / 2 / 3 → 58,3 % / 79,7 % / 94,0 % (Anteil der Knoten in der Riesenkomponente von G(n, c/n) für n → ∞, van der Hofstad, Band 1, Satz 4.8). |

## Befunde und Korrekturen gegenüber dem Plan

* **Kritisch gegen unterkritisch:** „99,0 %“ gilt nur bei Mittel genau 1 und G = 200; unterkritisch zeigt die Simulation 1,0000. Beides steht getrennt in der App.
* **Spanne 0,444 bis 0,833:** gilt für die vier gezeigten Verteilungen mit Mittel 1,2, nicht für „jede Verteilung“; Gegenbeispiele „kein Individuum kinderlos“ (q = 0) und „0 oder 100 Kinder“ (Mittel 1,2: 0,9962) stehen daneben.
* **Zahl der Verteilungen:** sieben Verteilungen mit m > 1, nicht neun; die Fälle Poisson(0,9) und P(1) = 1 haben q = 1 bzw. q = 0 und kein z.
* **Gesamtgröße:** 8,51 / 10,00 / 10,00 (Poisson 0,9) und die Falle des kritischen Falls stehen im Reiter „Gesamtgröße“.
* **Höhe und √(2πn):** keine „Konstante 30,6“: gemessen 30,0 (SE 0,6) bei 100.000 Knoten und 2,52 (SE 0,03) bei 100 Knoten (Plan 30,6 und 2,56); der exakte Quotient zu √(2πn) steigt (0,870 bei n = 100, 0,920 bei n = 300), ohne dass die Demo den Grenzwert misst; die Stichproben-Quotienten steigen nicht durchgehend (siehe Befunde).
* **Blockzufall:** die Vorlage hat keinen vektorisierten SplitMix64; `gwa_block.py` ist eine eigene Fassung mit Gleichheitstest gegen die Vorlage, die Vorlage bleibt unverändert.
* **Literaturkonstanten nur bei der passenden Regel:** „÷ √(2πn)“ nur bei gleichverteilt, „÷ (e·ln n)“ nur bei rekursiv, sonst „–“.
* **Wortlaut des kritischen Falls:** die Simulation „misst nur P(ausgestorben bis Generation G)“ und kann ein späteres Aussterben nicht sehen; kein „kann 1 nicht von 0,99 unterscheiden“.
* **Dieselbe Höhenverteilung:** „bedingter Poisson(1)-Baum hat dieselbe Höhenverteilung wie der gleichverteilte beschriftete Baum“ (nachgerechnet für n = 3 bis 7), nicht „ist derselbe Baum“.
* **Abgrenzung zu A1:** der rekursive Baum („Zufallsanhängen“ in A1) kommt hier als Erzeugungsregel mit seiner Höhe; seine Erreichbarkeit (24 von 125 Bäumen bei n = 5) steht in A1.

## Ehrliche Grenzen

* Ein Typ, unabhängige Kinderzahlen derselben Verteilung, Start mit einem Individuum. Mehrtypen-Prozesse, Einwanderung und zeitabhängige Verteilungen sind nicht gebaut.
* Die Simulation misst q nur mit Abbruchgrenze C (Fehler höchstens 10⁻⁶ je Lauf, wenn q stimmt) und ist ab 1 < m < 1,005 gesperrt, weil die Rechenzeit mit 1/(m−1) wächst; eingefroren ist m = 1,01.
* Die Kritisch-Näherung 2/(σ²k) und die Konstanten √(2πn) und e·ln n sind Literaturaussagen (siehe Quellen), keine Messungen der Demo.
* „Bedingter Poisson(1)-Baum hat die Höhenverteilung des gleichverteilten Baums“ ist für n = 3 bis 7 nachgerechnet, für größere n Literatur (Janson, Beispiel 9.2). Für andere Kinderzahl-Verteilungen entstehen andere Bäume; das ist nicht gemessen.
* Bevorzugte Anlagerung: nur Höhe, mittlere Tiefe und Blattanteil, keine Gradverteilung.
* Die exakte Höhe aus erzeugenden Funktionen gilt bis n = 300 (Gleitkomma); darüber stehen nur Stichproben.
* Zeit wurde nicht gemessen; das Zeitbudget der Live-Läufe ist eine Obergrenze für die Zahl der Knoten.

## Quellen

* Lyons, R. und Peres, Y.: [Probability on Trees and Networks](https://rdlyons.pages.iu.edu/prbtree/) (freie Fassung der Autoren), Folgerung 5.3 und Satz 5.4 (Aussterben), Satz 12.7 (i) (Kolmogorovs Abschätzung im kritischen Fall).
* Grinstead, C. M. und Snell, J. L.: [Introduction to Probability](https://math.dartmouth.edu/~prob/prob/prob.pdf), Abschnitt 10.2 (Geschichte: Galton stellte 1873 die Frage nach dem Aussterben von Familiennamen).
* Rényi, A. und Szekeres, G. (1967): On the height of trees. Journal of the Australian Mathematical Society 7, 497–507 (mittlere Höhe etwa √(2πn)).
* Devroye, L., Fawzi, O. und Fraiman, N.: [Depth properties of scaled attachment random recursive trees](https://arxiv.org/abs/1210.7168) (Höhe rekursiver Bäume etwa e·ln n, dort als Satz von Pittel 1994 genannt und neu bewiesen).
* Janson, S.: [Simply generated trees, conditioned Galton–Watson trees, random allocations and condensation](https://arxiv.org/abs/1112.0510), Beispiel 9.2 (bedingte Bäume) und Gleichung (11.28) (Borel-Verteilung).
* van der Hofstad, R.: [Random Graphs and Complex Networks](https://rhofstad.win.tue.nl/NotesRGCN.pdf), Band 1, Satz 4.8 (Riesenkomponente).

## Verifikation

Die Suite hat **366 Tests**.

- **Kern:** Handbeispiel (0,1 / 0,6 / 0,3) von Hand gerechnet (`tests/conftest.py`): q = 1/3, f(0) = 1/10, f²(0) = 163/1000; Fehlerfinder „q = 1/m“, „Start bei 1“, „Tiefe ab 1“, „Elternwahl inklusive sich selbst“; Randfälle (n = 1, 2, 3; R = 1; P(0) = 1; P(1) = 1; m = 1 genau; Rundung der eigenen Verteilung).
- **Orakel:** `tests/test_oracle_galton_watson.py`: Lambert-W (scipy), brentq, Polynomwurzeln (numpy), Vorwärtsfaltung der Generationen in Brüchen, skalare Neuumsetzung der Simulation mit derselben Zufallsfolge, Aufzählung aller Bäume (zwei Wege), Łukasiewicz-Folgen, Borel-Verteilung, Katalan-Zahlen, erzeugende Funktion der Höhe (scipy und networkx mit importorskip).
- **Zahlen:** `tests/test_claims.py` prüft die Zahlen dieser README und der App (soweit möglich auf anderem Rechenweg als die Demo, sonst als Abgleich mit den Tabellensummen und dem Wortlaut); `tools/gwa_make_tables.py --check` wird in `tests/test_tools.py` ausgeführt.
- **Verdikte** an von Hand gesetzten Werten (`tests/test_verdicts.py`), **Presets** (jedes zeigt, was sein Name sagt, mindestens eins ohne Effekt), **Layout** (Schnellstart oben, aktives Preset hervorgehoben), **AppTest** (Standard, jedes Preset, jeder Regler am Rand, jede Auswahl), Footer, Laufzeit-Importe, Zufallsquelle per Hash, Kopier-Test des Prüfer-Dekoders.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `modul_frisch.py` | lädt Hilfsmodule nach einem Update neu |
| `gwa_aufzaehlung.py` | exakte Rechnung: Aufzählungen, Łukasiewicz-Folgen, Borel-Verteilung, Höhe aus erzeugenden Funktionen |
| `gwa_baeume.py` | Zufallsbäume (gleichverteilt, rekursiv, bevorzugt) und ihre Kennzahlen |
| `gwa_block.py` | SplitMix64 in Blöcken (numpy) |
| `gwa_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `gwa_evaluation.py` | Analysen der sechs Experimente, Verdikte, Zahlenformate |
| `gwa_fixpunkt.py` | Aussterbewahrscheinlichkeit, Abbruchgrenze C, Generationsgrenze G |
| `gwa_layout.py` | Fester Kopf (Stylesheet) |
| `gwa_messung.py` | Stichproben als ganzzahlige Summen, Mittel, Standardfehler, `mix_seed` |
| `gwa_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste), Zufalls-Seed-Button |
| `gwa_prozess.py` | Simulation vieler Prozesse Generation für Generation, Gesamtgröße |
| `gwa_pruefer.py` | Prüfer-Dekoder (Kopie aus A1 mit Kopier-Test, plus schnelle Fassung) |
| `gwa_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `gwa_tabellen.py` | liest `gwa_eingefroren.json` |
| `gwa_verteilung.py` | Kinderzahl-Verteilungen und erzeugende Funktion |
| `gwa_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `gwa_eingefroren.json` | eingefrorene Messtabellen |
| `tools/gwa_make_tables.py` | Erzeuger der Tabellen (`--check`) |
| `requirements-dev.txt` | Laufzeit plus pytest, scipy, networkx |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Tests wie oben |

## Bewusst nicht umgesetzt

Verzweigungsprozesse mit mehreren Typen, die Gradverteilung der bevorzugten Anlagerung, die Koaleszenz von Linien rückwärts in der Zeit (Stoff eines anderen Stücks der Linie), Rechnung für andere Verteilungen als Poisson(1) bei bedingten Bäumen, Zeit- und Speichermessungen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
