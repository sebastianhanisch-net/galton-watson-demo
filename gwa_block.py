"""Zufallszahlen in Blöcken: SplitMix64 vektorisiert (numpy, uint64), dieselbe Folge wie `gwa_rng.SplitMix64`.

`gwa_rng.py` ist die unveränderte Vorlage (Kopier-Test); sie liefert eine Zahl je Aufruf. Die Simulation der Verzweigungsprozesse und die Zufallsbäume brauchen
Millionen Zahlen je Klick. SplitMix64 ist ein Zähler: das i-te Ergebnis ist eine feste Mischfunktion von `Zustand + i·γ`, also lässt sich ein ganzer Block ohne Schleife rechnen.
`tests/test_block.py` prüft, dass jeder Block gleich der Folge der Vorlage ist (mehr als 10.000 Werte, auch über Blockgrenzen)."""

import numpy as np

from gwa_rng import MASK, SplitMix64

GAMMA = 0x9E3779B97F4A7C15
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_G = np.uint64(GAMMA)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
TWO53 = float(1 << 53)


class BlockSplitMix64:
    """Wie `SplitMix64`, aber in Blöcken: `u64(k)` gibt die nächsten k Werte als Array, `random(k)` gleichverteilt in [0, 1) mit 53 Bit, `below(k, n)` Werte in 0..n-1 (Rest der Division)."""

    def __init__(self, seed: int):
        self.state = seed & MASK

    @classmethod
    def aus(cls, rng: SplitMix64) -> "BlockSplitMix64":
        """Setzt dort fort, wo die skalare Vorlage steht."""
        return cls(rng.state)

    def u64(self, k: int) -> np.ndarray:
        k = int(k)
        if k <= 0:
            return np.zeros(0, dtype=np.uint64)
        idx = np.arange(1, k + 1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = np.uint64(self.state) + idx * _G
            z = (z ^ (z >> _S30)) * _M1
            z = (z ^ (z >> _S27)) * _M2
            z = z ^ (z >> _S31)
        self.state = (self.state + k * GAMMA) & MASK
        return z

    def random(self, k: int) -> np.ndarray:
        return (self.u64(k) >> _S11).astype(np.float64) / TWO53

    def below(self, k: int, n: int) -> np.ndarray:
        return self.u64(k) % np.uint64(n)
