"""Blockzufall gwa_block gegen die skalare Vorlage gwa_rng (Gegenprobe zum Plan A3-B5: „vektorisierter SplitMix64“ gibt es in der Vorlage nicht)."""

import numpy as np
import pytest

from gwa_block import GAMMA, BlockSplitMix64
from gwa_rng import MASK, SplitMix64


def _skalar(seed, k):
    r = SplitMix64(seed)
    return [r.next_u64() for _ in range(k)]


@pytest.mark.parametrize("seed", [0, 1, 12345, 2**63, MASK])
def test_block_gleich_skalar_ueber_mehr_als_10000_werte_und_blockgrenzen(seed):
    erwartet = _skalar(seed, 20000)
    b = BlockSplitMix64(seed)
    teile = [b.u64(1), b.u64(7), b.u64(0), b.u64(9992), b.u64(10000)]
    assert np.concatenate(teile).tolist() == erwartet


def test_referenzfolge_seed_0_im_block():
    assert BlockSplitMix64(0).u64(3).tolist() == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_zustand_springt_um_k_mal_gamma_und_wickelt_um():
    b = BlockSplitMix64(MASK - 5)
    b.u64(10)
    assert b.state == ((MASK - 5) + 10 * GAMMA) & MASK
    r = SplitMix64(MASK - 5)
    for _ in range(10):
        r.next_u64()
    assert b.state == r.state


def test_random_und_below_gleich_skalar():
    r = SplitMix64(77)
    erwartet_r = [r.random() for _ in range(3000)]
    assert BlockSplitMix64(77).random(3000).tolist() == erwartet_r
    r = SplitMix64(78)
    erwartet_b = [r.below(7) for _ in range(3000)]
    assert BlockSplitMix64(78).below(3000, 7).tolist() == erwartet_b


def test_random_liegt_in_null_bis_eins_und_ist_gleichverteilt_grob():
    u = BlockSplitMix64(5).random(100000)
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.005


def test_aus_setzt_dort_fort_wo_die_skalare_quelle_steht():
    r = SplitMix64(9)
    for _ in range(5):
        r.next_u64()
    b = BlockSplitMix64.aus(r)
    assert b.u64(4).tolist() == [r.next_u64() for _ in range(4)]


def test_leerer_block_aendert_den_zustand_nicht():
    b = BlockSplitMix64(3)
    s = b.state
    assert b.u64(0).size == 0 and b.u64(-4).size == 0 and b.state == s
