# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np
d = torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'), weights_only=False)
N = d['nats']
k = d['k'].numpy(); gr = d['gap_real'].numpy(); gs = d['gap_shuf'].numpy()
cr = d['cls_real'].numpy(); cs = d['cls_shuf'].numpy()

def stack(arm, ev):
    return np.stack([N[f'{arm}:{s}:{ev}'].numpy() for s in range(3)])

ns_own = stack('next_shuffled', 'own'); nx = stack('next', 'real'); ix = stack('index', 'real')
ns_real = stack('next_shuffled', 'real'); du = stack('dual', 'real')

EDGES = ['first', '0', '(0,.02]', '(.02,.05]', '(.05,.1]', '(.1,.2]', '(.2,.3)', '[.3,1)', '>=1s', 'utt']
def bucket(g, c):
    b = np.full(len(g), -1)
    b[c == -1] = 0
    m = c >= 0
    b[m & (g == 0)] = 1
    b[m & (g > 0) & (g <= .02)] = 2
    b[m & (g > .02) & (g <= .05)] = 3
    b[m & (g > .05) & (g <= .1)] = 4
    b[m & (g > .1) & (g <= .2)] = 5
    b[m & (g > .2) & (g < .3)] = 6
    b[m & (g >= .3) & (g < 1)] = 7
    b[m & (g >= 1)] = 8
    b[c == 3] = 9  # utterance change overrides
    return b
br = bucket(gr, cr); bs = bucket(gs, cs)
assert (br >= 0).all() and (bs >= 0).all()

def report(name, A, B, mask=None):
    D = A - B  # (3, U)
    ok = ~np.isnan(D).any(0)
    if mask is not None: ok &= mask
    Dm = D[:, ok]; Ntot = ok.sum()
    tot = Dm.mean(1)
    print(f'\n=== {name}: N={Ntot}, mean D per seed={np.round(tot,4)}, avg={tot.mean():.4f}')
    print(f'{"bucket":22s} {"share%":>7s} {"meanD":>8s} {"contrib":>8s} {"%ofTot":>7s} {"contrib sd":>9s}')
    def row(lab, m):
        mm = m[ok]
        if mm.sum() == 0: return
        c = Dm[:, mm].sum(1) / Ntot
        print(f'{lab:22s} {100*mm.mean():7.2f} {Dm[:,mm].mean():8.4f} {c.mean():8.4f} {100*c.mean()/tot.mean():7.1f} {c.std():9.4f}')
    row('k>0 (non-initial)', k > 0)
    row('k==0 (initial) all', k == 0)
    for b, lab in enumerate(EDGES):
        row('  k0 real ' + lab, (k == 0) & (br == b))
    # k>0 split by real bucket of the word, for completeness
    for b, lab in enumerate(EDGES):
        row('  k>0 real ' + lab, (k > 0) & (br == b))
    return D, ok, tot.mean()

D, ok, tot = report('N1: next_shuffled:own - next:real', ns_own, nx)
# cross tab for k==0
Dm = D.mean(0)
print('\nCross-tab k==0: rows=REAL bucket, cols=SHUF bucket; cell = contribution (nats, to overall mean) [n units]')
print(' ' * 11 + ''.join(f'{e:>16s}' for e in EDGES))
for a, la in enumerate(EDGES):
    s = f'{la:11s}'
    for b in range(len(EDGES)):
        m = ok & (k == 0) & (br == a) & (bs == b)
        s += f'{Dm[m].sum()/ok.sum():9.4f}[{m.sum():5d}]'
    print(s)
print('\nCross-tab k==0 mean D per cell')
print(' ' * 11 + ''.join(f'{e:>10s}' for e in EDGES))
for a, la in enumerate(EDGES):
    s = f'{la:11s}'
    for b in range(len(EDGES)):
        m = ok & (k == 0) & (br == a) & (bs == b)
        s += f'{(Dm[m].mean() if m.sum()>=30 else np.nan):10.3f}'
    print(s)
print('\nk==0 by SHUF bucket (marginal):')
for b, lab in enumerate(EDGES):
    m = ok & (k == 0) & (bs == b)
    print(f'  {lab:10s} share {100*m.sum()/ok.sum():6.2f}% meanD {Dm[m].mean():7.4f} contrib {Dm[m].sum()/ok.sum():7.4f}')
same = (br == bs)
print(f'\nunits with same real/shuf bucket: {100*same[ok].mean():.1f}% (k==0: {100*same[ok&(k==0)].mean():.1f}%)')

report('index - next (real)', ix, nx)
report('dual - next (real)', du, nx)
report('N1 restricted to same real/shuf bucket', ns_own, nx, mask=same)
report('next_shuffled:real - next:real (shuf model on real data)', ns_real, nx)
report('next_shuffled:own - next_shuffled:real (same model, data effect)', ns_own, ns_real)
