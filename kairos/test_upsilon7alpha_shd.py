# SPDX-License-Identifier: MIT
"""Tests of the SHD validation split by held-out speakers (synthetic labels, CPU).
Run: python test_upsilon7alpha_shd.py

S1 held-out speakers: exactly N_VAL_SPEAKERS, all their utterances in validation,
   train and validation disjoint and covering everything;
S2 independent of the order of the utterances (hash ranking, not a Generator);
S3 the ranking is sha256("<seed>:<speaker>"), and another seed gives another choice.
"""

import hashlib

import numpy as np

import upsilon7alpha_shd as S


def _data(order_seed=0):
    rng = np.random.default_rng(order_seed)
    spk = np.repeat([0, 1, 2, 3, 6, 7, 8, 9, 10, 11], 40)
    lab = np.tile(np.arange(20), 20)
    p = rng.permutation(len(spk))
    return lab[p], spk[p]


def test_s1_split():
    lab, spk = _data()
    tr, va, vs = S.val_split_speakers(lab, spk)
    assert len(vs) == S.N_VAL_SPEAKERS
    assert set(spk[va].tolist()) == set(vs) and not set(spk[tr].tolist()) & set(vs)
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(spk)
    assert (np.isin(spk, vs).sum()) == len(va)
    print("S1 ok:", vs)


def test_s2_order():
    a = S.val_speakers(_data(0)[1])
    b = S.val_speakers(_data(1)[1])
    assert a == b
    print("S2 ok")


def test_s3_hash():
    spk = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    want = sorted(sorted(spk, key=lambda k: hashlib.sha256(f"{S.VAL_SPEAKERS_SEED}:{k}".encode()).hexdigest())[:2])
    assert S.val_speakers(np.array(spk)) == want
    others = {tuple(S.val_speakers(np.array(spk), seed=f"other:{i}")) for i in range(5)}
    assert len(others) > 1
    print("S3 ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("shd split tests passed")
