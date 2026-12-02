# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np, collections
d = torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'), weights_only=False)
N = d['nats']
k = d['k'].numpy(); gr = d['gap_real'].numpy(); gs = d['gap_shuf'].numpy()
cr = d['cls_real'].numpy(); cs = d['cls_shuf'].numpy(); dp = d['dur_prev'].numpy()
word = np.array(d['word']); prev = np.array(d['prev_word'])
st = lambda a, e: np.stack([N[f'{a}:{s}:{e}'].numpy() for s in range(3)]).mean(0)
D = st('next_shuffled', 'own') - st('next', 'real')
IX = st('index', 'real') - st('next', 'real')
Ntot = len(D)
w0 = (k == 0) & (cr >= 0)

# utterance-change gap distribution vs pauses
for lab, m in [('utt', w0 & (cr == 3)), ('pause', w0 & (cr == 2)), ('short', w0 & (cr == 1))]:
    print(lab, 'n', m.sum(), 'gap quantiles 5/25/50/75/95', np.round(np.quantile(gr[m], [.05, .25, .5, .75, .95]), 3))
print('fraction of utt-change gaps that are exactly 0:', (gr[w0 & (cr == 3)] == 0).mean())
print('min nonzero gap', gr[w0 & (gr > 0)].min(), ' gaps<0.03 nonzero:', ((gr > 0) & (gr < .03) & w0).sum())

# stop-initial hypothesis
def stop_initial(w):
    if w.startswith(('th', 'ph', 'ch', 'sh', 'kn', 'gn', 'gh')): return False
    return w[:1] in set('ptkbdg')
stop = np.array([stop_initial(w) for w in word])
bins = [(0, 0, '0'), (1e-9, .05, '(0,.05]'), (.05, .1, '(.05,.1]'), (.1, .3, '(.1,.3)'), (.3, 99, '>=.3')]
print('\nP(real gap bucket | stop-initial) among same-utterance k==0 word boundaries')
su = w0 & (cr != 3)
for lab, m in [('stop', su & stop), ('nonstop', su & ~stop)]:
    row = []
    for lo, hi, bl in bins:
        mm = m & ((gr == 0) if hi == 0 else ((gr >= lo) & (gr <= hi) if hi < 99 else gr >= lo))
        if lo == .1: mm = m & (gr > .1) & (gr < .3)
        if lo == .05: mm = m & (gr > .05) & (gr <= .1)
        row.append(f'{bl}:{100*mm.sum()/m.sum():5.2f}%')
    print(f'  {lab:8s} n={m.sum():6d}', ' '.join(row))
print('\nmean D (N1) by bucket x stop-initial (same utterance, k==0)')
for lo, hi, bl in bins:
    if hi == 0: g = gr == 0
    elif lo == 1e-9: g = (gr > 0) & (gr <= .05)
    elif lo == .05: g = (gr > .05) & (gr <= .1)
    elif lo == .1: g = (gr > .1) & (gr < .3)
    else: g = gr >= .3
    a = su & g & stop; b = su & g & ~stop
    print(f'  {bl:9s} stop n={a.sum():6d} D={D[a].mean():.4f} | nonstop n={b.sum():6d} D={D[b].mean():.4f}')

def H(labels):
    c = np.array(list(collections.Counter(labels).values()), float); p = c / c.sum()
    return -(p * np.log(p)).sum()
def MI(x, y):
    return H(x) + H(y) - H(list(zip(x, y)))
def gb(g, c):
    out = np.where(c == 3, 9, np.digitize(g, [1e-9, .05, .1, .2, .3, 1.0]))
    return out
bR = gb(gr, cr)
m = w0
print('\nMutual information (nats, plug-in) with REAL gap bucket, k==0 units:')
print('  I(stop-initial; bucket) =', round(MI(list(stop[m]), list(bR[m])), 5))
fl = np.array([w[:1] for w in word])
print('  I(first letter; bucket) =', round(MI(list(fl[m]), list(bR[m])), 5))
# for comparison: same with a word-class indicator from prev word / function words
print('  I(word; bucket) [plug-in, upward biased] =', round(MI(list(word[m]), list(bR[m])), 5))
# shuffle control for bias: permute buckets
rng = np.random.default_rng(0); pb = rng.permutation(bR[m])
print('  I(word; permuted bucket) bias estimate =', round(MI(list(word[m]), list(pb)), 5))
print('  H(bucket) =', round(H(list(bR[m])), 4))
# first-letter MI only within same utterance & short gaps (<0.3)
mm = w0 & (cr != 3) & (gr < .3)
print('  within same-utt gaps <0.3: I(stop;bucket)=', round(MI(list(stop[mm]), list(bR[mm])), 5),
      ' I(first letter;bucket)=', round(MI(list(fl[mm]), list(bR[mm])), 5),
      ' perm-bias first letter=', round(MI(list(fl[mm]), list(rng.permutation(bR[mm]))), 5))

# top words contributing at both-zero units
both0 = (k == 0) & (gr == 0) & (gs == 0) & (cr >= 0)
cnt = collections.defaultdict(lambda: [0, 0.0])
for w, x in zip(word[both0], D[both0]):
    cnt[w][0] += 1; cnt[w][1] += x
top = sorted(cnt.items(), key=lambda t: -t[1][1])[:20]
print('\nboth-gap-0 units: total contrib', D[both0].sum() / Ntot)
print('top words by summed D (contrib to overall mean, n, mean D):')
for w, (n, s) in top:
    print(f'  {w:10s} {s/Ntot:.4f} n={n:6d} meanD={s/n:.3f}')
bot = sorted(cnt.items(), key=lambda t: t[1][1])[:8]
print('most negative:', [(w, round(s / Ntot, 4), n) for w, (n, s) in bot])
# D at both-zero split by duration of previous word (phrase-final lengthening proxy)
q = np.quantile(dp[both0], [.25, .5, .75, .9])
print('\nboth-0: mean D by prev-word duration quantile', np.round(q, 3))
edges = np.digitize(dp[both0], q)
for i in range(5):
    sel = edges == i
    print(f'  q{i}: n={sel.sum()} meanD={D[both0][sel].mean():.4f} contrib={D[both0][sel].sum()/Ntot:.4f}')
# what does real model gain at gap0 relative to index (prev-word duration info)?
print('\nIX at both-0 by prev dur quantile:', [round(IX[both0][edges == i].mean(), 3) for i in range(5)])
