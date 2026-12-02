# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import os; os.makedirs(str(__import__('stage1b').CACHE / 'audit'), exist_ok=True)
import torch, numpy as np, re
from collections import defaultdict
d = torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'), weights_only=False)
N = len(d['word'])
k = d['k'].numpy(); seg = d['seg'].numpy(); widx = d['w_idx'].numpy()
gr = d['gap_real'].numpy(); gs = d['gap_shuf'].numpy()
cr = d['cls_real'].numpy(); cs = d['cls_shuf'].numpy()
words = np.array(d['word'], dtype=object)
nats = {kk: v.numpy() for kk, v in d['nats'].items()}
Dseed = [nats[f'next_shuffled:{s}:own'] - nats[f'next:{s}:real'] for s in range(3)]
D = np.mean(Dseed, 0)
Dix = np.mean([nats[f'index:{s}:real'] - nats[f'next:{s}:real'] for s in range(3)], 0)
Ddual = np.mean([nats[f'dual:{s}:real'] - nats[f'next:{s}:real'] for s in range(3)], 0)
Dsr = np.mean([nats[f'next_shuffled:{s}:real'] - nats[f'next:{s}:real'] for s in range(3)], 0)
scored = ~np.isnan(D)
print('N', N, 'scored', scored.sum(), 'mean D', np.nanmean(D), 'per seed', [np.nanmean(x) for x in Dseed])

def pclass(w):
    w = w.lower()
    if w.startswith(('sh', 'th', 'ch', 'ph', 'wh', 'kn', 'wr', 'ps', 'gn')):
        return {'sh': 'fric', 'th': 'fric', 'ph': 'fric', 'ch': 'affr', 'wh': 'glide', 'kn': 'nasal', 'wr': 'liquid', 'ps': 'fric', 'gn': 'nasal'}[w[:2]]
    c = w[0]
    if c == 'c':
        return 'stop' if (len(w) > 1 and w[1] not in 'eiy') else 'fric'
    if c == 'g':  # mostly hard
        return 'stop'
    if c in 'ptkbdq': return 'stop'
    if c in 'fvszh': return 'fric'
    if c == 'j': return 'affr'
    if c == 'x': return 'fric'
    if c in 'mn': return 'nasal'
    if c in 'lr': return 'liquid'
    if c in 'wy': return 'glide'
    if c in 'aeiou': return 'vowel'
    return 'other'
def vstop(w):  # voiceless vs voiced stop
    c = w[0]
    if c in 'ptkq' or (c == 'c' and pclass(w) == 'stop'): return 'stop_vl'
    return 'stop_vd'
def fine(w):
    p = pclass(w)
    return vstop(w) if p == 'stop' else p

wi = (k == 0)
valid = wi & ~np.isnan(gr) & (cr >= 0) & (cr != 3) & (gr < 0.3) & scored
print('word-initial units', wi.sum(), 'valid short-gap same-utt', valid.sum(), 'frac of scored', valid.sum() / scored.sum())
# also note: cls is "gap class of the previous word"; check consistency
print('cls_real counts among wi', {c: int(((cr == c) & wi).sum()) for c in [-1, 0, 1, 2, 3]})
idx = np.where(valid)[0]
cl = np.array([pclass(words[i]) for i in idx]); fl = np.array([fine(words[i]) for i in idx])
g = gr[idx]
print('\n(1) real gap distribution per class (k==0, gap<0.3, same utt)')
print(f"{'class':9s} {'n':>6s} {'frac0':>6s} {'med_ms':>7s} {'mean_ms':>7s} {'>20ms':>6s} {'mean_nz':>7s} | {'D':>7s} {'D|g=0':>7s} {'D|0<g<.3':>8s} {'D_nz-D0':>7s} {'idx-next':>8s} {'shufreal':>8s}")
for c in ['stop_vl', 'stop_vd', 'stop', 'affr', 'fric', 'nasal', 'liquid', 'glide', 'vowel', 'other', 'ALL']:
    m = (cl == c) if c in ['stop'] else ((fl == c) if c != 'ALL' else np.ones(len(cl), bool))
    gg = g[m]; dd = D[idx][m]
    z = gg == 0; nz = gg > 0
    print(f"{c:9s} {m.sum():6d} {z.mean():6.3f} {np.median(gg)*1e3:7.1f} {gg.mean()*1e3:7.1f} {(gg>0.02).mean():6.3f} {gg[nz].mean()*1e3 if nz.any() else 0:7.1f} | {dd.mean():7.4f} {dd[z].mean():7.4f} {dd[nz].mean():8.4f} {dd[nz].mean()-dd[z].mean():7.4f} {Dix[idx][m].mean():8.4f} {Dsr[idx][m].mean():8.4f}")

# (2) MI between binned gap and class
def mi(x, y):
    xs, xi = np.unique(x, return_inverse=True); ys, yi = np.unique(y, return_inverse=True)
    J = np.zeros((len(xs), len(ys))); np.add.at(J, (xi, yi), 1); J /= J.sum()
    px = J.sum(1, keepdims=True); py = J.sum(0, keepdims=True)
    nz = J > 0
    return (J[nz] * np.log(J[nz] / (px @ py)[nz])).sum(), J.shape
def miller_madow(x, y, n):
    v, sh = mi(x, y)
    return v - (sh[0] - 1) * (sh[1] - 1) / (2 * n)
binsets = {
    'zero/nz': [0, 1e-9, 1],
    '0,10ms steps to 300': [0, 1e-9] + list(np.arange(0.01, 0.31, 0.01)),
    'fine 10ms + log': [0, 1e-9, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.13, 0.17, 0.22, 0.3],
}
print('\n(2) MI(gap bin ; initial class) in nats, plug-in / Miller-Madow / shuffle-null mean')
rng = np.random.default_rng(0)
nwi_frac = valid.sum() / scored.sum()
H = lambda y: (lambda p: -(p * np.log(p)).sum())(np.unique(y, return_counts=True)[1] / len(y))
print('H(coarse class)', H(cl), 'H(fine)', H(fl))
ws = np.array([words[i] for i in idx])
# gaps quantized
gq = np.round(g, 3)
print('unique gap values', len(np.unique(gq)), 'smallest nonzero', np.unique(gq)[1:6])
for name, b in binsets.items():
    gb = np.digitize(g, b)
    for lab, y in [('coarse', cl), ('fine', fl), ('first letter', np.array([w[0] for w in ws]))]:
        v, sh = mi(gb, y)
        mm = miller_madow(gb, y, len(y))
        null = np.mean([mi(gb, rng.permutation(y))[0] for _ in range(20)])
        print(f"  {name:22s} {lab:12s} plug {v:.4f}  MM {mm:.4f}  null {null:.4f}  net {v-null:.4f}  -> per-unit-overall {(v-null)*nwi_frac:.5f}")
# exact gap value (10ms quantized as in data), as max
gb = np.round(g / 0.01).astype(int)
for lab, y in [('coarse', cl), ('fine', fl), ('first letter', np.array([w[0] for w in ws]))]:
    v, _ = mi(gb, y); null = np.mean([mi(gb, rng.permutation(y))[0] for _ in range(20)])
    print(f"  exact-10ms             {lab:12s} plug {v:.4f} null {null:.4f} net {v-null:.4f} -> overall {(v-null)*nwi_frac:.5f}")
# MI between gap and actual word identity (upper bound of anything gap can say about the word), bias-corrected via null
wid = ws
gb2 = np.digitize(g, binsets['fine 10ms + log'])
v, _ = mi(gb2, wid); null = np.mean([mi(gb2, rng.permutation(wid))[0] for _ in range(10)])
print(f"  MI(gap bin; word identity) plug {v:.4f} null {null:.4f} net {v-null:.4f} -> overall {(v-null)*nwi_frac:.5f}")
# conditional on previous word too? MI(gap; class | prev class) skipped

# contribution of short-gap word-initial units to total D
tot = np.nansum(D)
print('\nShare of total N1 D sum from: ')
for lab, m in [('valid short-gap wi', valid),
               ('  of which gap==0', valid & (gr == 0)), ('  of which 0<gap<0.3', valid & (gr > 0)),
               ('wi pause (cls 2)', wi & (cr == 2) & scored), ('wi utt change (3)', wi & (cr == 3) & scored),
               ('wi first word (-1)', wi & (cr == -1) & scored), ('non-initial k>0', (k > 0) & scored)]:
    print(f"  {lab:22s} n={m.sum():6d} frac={m.sum()/scored.sum():.3f} meanD={D[m].mean():.4f} sumshare={D[m].sum()/tot:.3f} contrib/unit={D[m].sum()/scored.sum():.4f}")
np.savez(str(__import__('stage1b').CACHE / 'audit') + '/leak_cache.npz', idx=idx, cl=cl, fl=fl)
