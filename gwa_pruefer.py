"""Prüfer-Code: Dekodieren (eigene Kopie) für die gleichverteilten Zufallsbäume.

Ein beschrifteter Baum auf n Knoten gehört zu genau einem Code aus n-2 Zahlen; ein gleichverteilter Zufallscode ergibt einen gleichverteilten Baum (Cayley: n^(n-2) Bäume).

**Herkunft:** `norm`, `pruefe_code` und `decode_zeiger` sind unverändert aus `pruefer-code-demo` (`prc_codec.py`) kopiert (Knoten 1..n, Zeigerfassung; dort gezählt in Zugriffen);
nur `norm` steht hier statt in einem zweiten Modul. `tests/test_pruefer.py` vergleicht den Quelltext der drei Funktionen mit einem gespeicherten Hash (Kopier-Test) und prüft die Handwerte H1 aus
`pruefer-code-demo`: n = 6, Kanten 1–3, 2–3, 3–4, 4–5, 4–6 gehören zum Code (3, 3, 4, 4). **Nichts darin ändern**, sonst bricht der Kopier-Test.
`decode_schnell` ist die Fassung der Demo (Knoten 0..n-1, ohne Zählung, Eltern-Array); sie ist gegen die Kopie auf allen Codes bis n = 7 und auf Zufallscodes geprüft."""

import numpy as np


def norm(kanten):
    """Kantenmenge mit (kleinerer, größerer) Knoten je Kante."""
    return frozenset((min(a, b), max(a, b)) for a, b in kanten)


def pruefe_code(code, n):
    """Wirft ValueError (deutsche Meldung), wenn `code` für n Knoten kein Prüfer-Code ist: falsche Länge oder ein Eintrag außerhalb 1..n."""
    if n < 1:
        raise ValueError("n muss mindestens 1 sein")
    soll = max(n - 2, 0)
    if len(code) != soll:
        raise ValueError(f"Der Code für n = {n} hat genau {soll} Einträge, eingegeben sind {len(code)}.")
    for v in code:
        if not isinstance(v, (int, np.integer)) or not 1 <= v <= n:
            raise ValueError(f"Eintrag {v} liegt nicht in 1..{n}.")


def decode_zeiger(code, n):
    """Zeigerfassung: ein Zeiger läuft nur aufwärts, ein neues Blatt unterhalb des Zeigers wird sofort weiterverwendet. Gibt (Kanten, Zugriffe auf das Gradfeld) zurück.

    Bekanntes Verfahren (Quelle nur Lesestufe S: Paulden und Smith 2007), hier selbst umgesetzt; die Zählung am Handbeispiel (3,3,4,4): 27 Zugriffe = 6n-9."""
    if n == 1:
        return frozenset(), 0
    pruefe_code(code, n)
    zugriffe = n
    deg = [1] * (n + 2)
    for v in code:
        deg[v] += 1
        zugriffe += 2
    zeiger = 1
    zugriffe += 1
    while deg[zeiger] != 1:
        zeiger += 1
        zugriffe += 1
    blatt = zeiger
    kanten = []
    for v in code:
        kanten.append((blatt, v))
        deg[v] -= 1
        zugriffe += 2
        if deg[v] == 1 and v < zeiger:
            blatt = v
        else:
            zeiger += 1
            zugriffe += 1
            while deg[zeiger] != 1:
                zeiger += 1
                zugriffe += 1
            blatt = zeiger
    kanten.append((blatt, n))
    return norm(kanten), zugriffe


# ---------------------------------------------------------------------------------------------------------------------- Fassung der Demo (Knoten 0..n-1)

def decode_schnell(code, n):
    """Dieselbe Zeigerfassung ohne Zählung, Knoten 0..n-1 (Code-Einträge 0..n-1). Gibt die Kanten als zwei Listen (Blatt, Nachbar) zurück; die letzte Kante endet in Knoten n-1.

    Entfernungsreihenfolge: die i-te Kante gehört dem i-ten entfernten Blatt, die letzte dem übrig bleibenden Paar. Gleich `decode_zeiger` bis auf die Knotennummern (Test)."""
    if n == 1:
        return [], []
    if n == 2:
        return [0], [1]
    deg = [1] * n
    for v in code:
        deg[v] += 1
    zeiger = 0
    while deg[zeiger] != 1:
        zeiger += 1
    blatt = zeiger
    eu, ev = [], []
    for v in code:
        eu.append(blatt)
        ev.append(v)
        deg[v] -= 1
        if deg[v] == 1 and v < zeiger:
            blatt = v
        else:
            zeiger += 1
            while deg[zeiger] != 1:
                zeiger += 1
            blatt = zeiger
    eu.append(blatt)
    ev.append(n - 1)
    return eu, ev


def eltern_aus_code(code, n):
    """Eltern-Array des Baums zum Code, gewurzelt im Knoten n-1 (der nie entfernt wird): eltern[n-1] = -1.

    Jede Kante (Blatt, Nachbar) zeigt vom früher entfernten Blatt zum später entfernten Nachbarn, also von der Wurzel weg: Nachbar = Elternknoten."""
    eu, ev = decode_schnell(code, n)
    eltern = [-1] * n
    for a, b in zip(eu, ev):
        eltern[a] = b
    return eltern


def tiefen_aus_code(code, n):
    """Tiefe jedes Knotens (Kanten bis zur Wurzel n-1) in einem Durchlauf rückwärts über die Entfernungsreihenfolge (kein Suchen, kein Stapel)."""
    eu, ev = decode_schnell(code, n)
    tiefe = [0] * n
    for i in range(len(eu) - 1, -1, -1):
        tiefe[eu[i]] = tiefe[ev[i]] + 1
    return tiefe
