"""Prüfer-Dekoder: Kopier-Test gegen A1, Handwert H1 aus pruefer-code-demo, schnelle Fassung gegen die Kopie auf allen Codes bis n = 7 und auf Zufallscodes."""

import hashlib
import inspect
import itertools
from collections import deque

import pytest

import gwa_pruefer as G
from gwa_rng import SplitMix64

# SHA-256 des Quelltexts von norm, pruefe_code und decode_zeiger (gleich dem Hash der Funktionen in pruefer-code-demo/prc_baum.py und prc_codec.py; Zeilenenden normalisiert).
KOPIE_SHA256 = "d4420ee97e4ea862a25f37e6ae1dc1502ac670a91406b47b4f3c7e3eeb3ababd"


def test_kopier_test_decode_zeiger_ist_wie_in_a1():
    text = "".join(inspect.getsource(f).replace("\r\n", "\n") for f in (G.norm, G.pruefe_code, G.decode_zeiger))
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == KOPIE_SHA256


def test_handwert_h1_aus_pruefer_code_demo():
    """n = 6, Kanten 1–3, 2–3, 3–4, 4–5, 4–6 gehören zum Code (3, 3, 4, 4); der Zeiger braucht 27 = 6n − 9 Zugriffe (Handwert von A1)."""
    kanten, zugriffe = G.decode_zeiger((3, 3, 4, 4), 6)
    assert kanten == frozenset({(1, 3), (2, 3), (3, 4), (4, 5), (4, 6)}) and zugriffe == 27 == 6 * 6 - 9


def _kanten_aus_schnell(code0, n):
    eu, ev = G.decode_schnell(code0, n)
    return frozenset((min(a, b) + 1, max(a, b) + 1) for a, b in zip(eu, ev))


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_schnelle_fassung_gleich_kopie_auf_allen_codes(n):
    for code0 in itertools.product(range(n), repeat=n - 2):
        kopie, _ = G.decode_zeiger(tuple(c + 1 for c in code0), n)
        assert _kanten_aus_schnell(list(code0), n) == kopie, code0


def test_schnelle_fassung_gleich_kopie_auf_zufallscodes():
    r = SplitMix64(2026)
    for n in (8, 20, 57, 200):
        for _ in range(20):
            code0 = [r.below(n) for _ in range(n - 2)]
            kopie, _ = G.decode_zeiger(tuple(c + 1 for c in code0), n)
            assert _kanten_aus_schnell(code0, n) == kopie


def test_kleine_faelle_n1_n2_n3():
    assert G.decode_schnell([], 1) == ([], [])
    assert G.decode_schnell([], 2) == ([0], [1])
    assert _kanten_aus_schnell([1], 3) == frozenset({(1, 2), (2, 3)})                  # Code (2) auf Knoten 1..3: Stern um Knoten 2
    assert G.decode_zeiger((), 1) == (frozenset(), 0)
    assert G.decode_zeiger((), 2)[0] == frozenset({(1, 2)})


def _bfs_tiefen(code0, n):
    eu, ev = G.decode_schnell(code0, n)
    adj = [[] for _ in range(n)]
    for a, b in zip(eu, ev):
        adj[a].append(b)
        adj[b].append(a)
    d = [-1] * n
    d[n - 1] = 0
    q = deque([n - 1])
    while q:
        v = q.popleft()
        for w in adj[v]:
            if d[w] < 0:
                d[w] = d[v] + 1
                q.append(w)
    return d


def test_tiefen_rueckwaerts_gleich_breitensuche_von_der_wurzel_n_minus_1():
    r = SplitMix64(7)
    for n in (2, 3, 5, 9, 40, 300):
        for _ in range(10):
            code0 = [r.below(n) for _ in range(n - 2)]
            assert G.tiefen_aus_code(code0, n) == _bfs_tiefen(code0, n)
            par = G.eltern_aus_code(code0, n)
            assert par[n - 1] == -1 and all(0 <= p < n for i, p in enumerate(par) if i != n - 1)


def test_pfad_und_stern_haben_die_richtigen_tiefen():
    """Fehlerfinder „Tiefe ab 1“ und „falsche Wurzel“: Pfad 0–1–…–(n−1) hat von n−1 aus die Höhe n−1; der Stern um n−1 hat Höhe 1, um 0 aber Höhe 2."""
    n = 8
    pfad = list(range(1, n - 1))                      # Code (1, 2, …, n−2) gehört zum Pfad
    assert max(G.tiefen_aus_code(pfad, n)) == n - 1
    stern_wurzel = [n - 1] * (n - 2)
    assert max(G.tiefen_aus_code(stern_wurzel, n)) == 1
    stern_blatt = [0] * (n - 2)
    assert max(G.tiefen_aus_code(stern_blatt, n)) == 2


@pytest.mark.parametrize("code,n", [((1, 2), 5), ((1, 2, 7), 5), ((0, 1, 2), 5), ((1, 2, 3), 0)])
def test_pruefe_code_lehnt_falsche_codes_ab(code, n):
    with pytest.raises(ValueError):
        G.pruefe_code(code, n)
