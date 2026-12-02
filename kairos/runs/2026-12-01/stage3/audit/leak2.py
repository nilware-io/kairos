# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np
from collections import Counter
_src=open('/tmp/claude-1000/-home-skmp/b45e61c6-6121-4c2c-a409-249eda65f2d3/scratchpad/audit/leak.py').read().split("wi = (k == 0)")[0]
exec(_src.split("print('N'")[0]); exec('def pclass'+_src.split('def pclass')[1])
c = np.load('/tmp/claude-1000/-home-skmp/b45e61c6-6121-4c2c-a409-249eda65f2d3/scratchpad/audit/leak_cache.npz')
idx, cl, fl = c['idx'], c['cl'], c['fl']
g = gr[idx]; gsh = gs[idx]; dd = D[idx]
ws = np.array([words[i] for i in idx])
print('gap bins x fine class: n / D / P(class|bin) / pmi')
bins = [(0, 0), (0.03, 0.05), (0.06, 0.1), (0.11, 0.2), (0.21, 0.3)]
classes = ['stop_vl', 'stop_vd', 'fric', 'nasal', 'liquid', 'glide', 'vowel', 'affr']
P = {cc: (fl == cc).mean() for cc in classes}
for lo, hi in bins:
    m = (g >= lo - 1e-9) & (g <= hi + 1e-9) & ((g > 0) if lo > 0 else (g == 0))
    print(f'gap {lo*1e3:.0f}-{hi*1e3:.0f}ms n={m.sum()} D={dd[m].mean():.4f}')
    for cc in classes:
        mm = m & (fl == cc)
        pc = mm.sum() / m.sum()
        print(f'   {cc:8s} n={mm.sum():6d} p={pc:.3f} pmi={np.log(pc/P[cc]):+.3f} D={dd[mm].mean():.4f}')
# (4) signature match: pmi of the word's class given its gap bin
bin_of = np.digitize(g, [1e-9, 0.055, 0.105, 0.205])
pmi = np.zeros(len(g))
for b in range(5):
    m = bin_of == b
    for cc in classes:
        mm = m & (fl == cc)
        if mm.sum(): pmi[mm] = np.log((mm.sum() / m.sum()) / P[cc])
nz = g > 0
print('\n(4) nonzero-gap words, D by sign of pmi(class;gapbin)')
for lab, m in [('pmi>0 (class favoured by gap)', nz & (pmi > 0)), ('pmi<=0 (class disfavoured)', nz & (pmi <= 0))]:
    print(f'  {lab:32s} n={m.sum()} D={dd[m].mean():.4f} mean pmi={pmi[m].mean():+.3f}')
print('  corr(pmi, D) nonzero gaps', np.corrcoef(pmi[nz], dd[nz])[0, 1])
# top words after nonzero short gaps and their D, vs same words at gap 0
print('\nTop words after 0<gap<0.3: n, D(nz gap), D(gap0)')
cnt = Counter(ws[nz])
for w, n in cnt.most_common(15):
    a = dd[nz & (ws == w)].mean(); b = dd[(~nz) & (ws == w)].mean()
    print(f'  {w:8s} {fine(w):8s} n={n:4d} Dnz={a:.4f} D0={b:.4f}')
# exclude function words: words outside top-50 most frequent overall
top = set(w for w, _ in Counter(ws).most_common(50))
cw = np.array([w not in top for w in ws])
print('\nContent words only (not in top-50), nonzero gap D by class:')
for cc in classes:
    m = nz & cw & (fl == cc)
    m0 = (~nz) & cw & (fl == cc)
    print(f'  {cc:8s} n={m.sum():5d} Dnz={dd[m].mean():.4f}  D0={dd[m0].mean():.4f} frac_nz={m.sum()/(m.sum()+m0.sum()):.3f}')
# does shuffled gap differ from real?
print('\nreal vs shuffled gap at these units:')
same = np.isclose(g, gsh)
for lab, m in [('gap0 & shuf==real', (g == 0) & same), ('gap0 & shuf!=real', (g == 0) & ~same),
               ('nz & shuf==real', nz & same), ('nz & shuf!=real', nz & ~same)]:
    print(f'  {lab:20s} n={m.sum():6d} D={dd[m].mean():.4f}  contrib/unit-overall={dd[m].sum()/len(D):.4f}')
# MI conditional on previous word's class (does context sharpen leak?)
pw = np.array([d['prev_word'][i] for i in idx])
pcl = np.array([pclass(w) if w else 'none' for w in pw])
def mi(x, y):
    xs, xi = np.unique(x, return_inverse=True); ys, yi = np.unique(y, return_inverse=True)
    J = np.zeros((len(xs), len(ys))); np.add.at(J, (xi, yi), 1); J /= J.sum()
    px = J.sum(1, keepdims=True); py = J.sum(0, keepdims=True); m = J > 0
    return (J[m] * np.log(J[m] / (px @ py)[m])).sum()
gb = np.digitize(g, [1e-9, 0.035, 0.045, 0.055, 0.07, 0.09, 0.12, 0.16, 0.22])
rng = np.random.default_rng(1)
for lab, ctx in [('prev-word class', pcl), ('prev-word last letter', np.array([w[-1] if w else '_' for w in pw]))]:
    tot = 0; totnull = 0
    for v in np.unique(ctx):
        m = ctx == v
        w_ = m.mean()
        tot += w_ * mi(gb[m], fl[m])
        totnull += w_ * np.mean([mi(gb[m], rng.permutation(fl[m])) for _ in range(5)])
    print(f'  CMI(gap; fine class | {lab}) = {tot:.4f} null {totnull:.4f} net {tot-totnull:.4f} -> overall {(tot-totnull)*len(idx)/len(D):.5f}')
