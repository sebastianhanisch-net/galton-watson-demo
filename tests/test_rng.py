"""Zufallsquelle gwa_rng: Referenzfolge, Vorlagentreue, Verhalten von below/shuffle."""

import hashlib
from pathlib import Path

import gwa_rng as R

# SHA-256 der ersten 83 Zeilen von gwa_rng.py (= die Vorlage tools/templates/rng_splitmix64_exact.py der Website, byte-gleich; Zeilenenden normalisiert).
VORLAGE_ZEILEN = 83
VORLAGE_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def test_vorlage_ist_unveraendert():
    text = Path(R.__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    kopf = b"\n".join(text[:VORLAGE_ZEILEN]) + b"\n"
    assert hashlib.sha256(kopf).hexdigest() == VORLAGE_SHA256


def test_referenzfolge_seed_0():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_below_liegt_im_bereich_und_trifft_alle_werte():
    r = R.SplitMix64(1)
    werte = [r.below(7) for _ in range(2000)]
    assert min(werte) == 0 and max(werte) == 6 and set(werte) == set(range(7))
    assert all(R.SplitMix64(s).below(1) == 0 for s in range(5))


def test_shuffle_ist_eine_anordnung_und_stabil():
    a = list(range(10))
    R.SplitMix64(3).shuffle(a)
    b = list(range(10))
    R.SplitMix64(3).shuffle(b)
    assert a == b and sorted(a) == list(range(10)) and a != list(range(10))
