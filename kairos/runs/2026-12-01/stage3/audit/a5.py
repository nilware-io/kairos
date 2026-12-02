# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, collections
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=P['nats']; avg=lambda arm,ev: sum(N[f'{arm}:{s}:{ev}'] for s in range(3))/3
nx=avg('next','real'); sh=avg('next_shuffled','own'); d=sh-nx; U=len(d)
k=P['k']; gr=P['gap_real']; W=P['word']; cr=P['cls_real']
m0=(k==0)&(cr>=0)
for lo,hi in ((0,1e-9),(1e-9,0.05),(0.05,0.1),(0.1,0.3),(0.3,1),(1,99)):
    m=(m0&(gr>=lo)&(gr<hi)).nonzero().flatten().tolist()
    c=collections.Counter(W[u] for u in m); n=len(m)
    print(f'[{lo},{hi}) n={n}', [(w,round(v/n,3)) for w,v in c.most_common(10)])
V=set('aeiou')
for lo,hi in ((1e-9,0.1),(0.1,0.3)):
  for cond,name in ((lambda w:w[0] in V,'vowel'),(lambda w:w[0] not in V,'nonvowel')):
    m=torch.tensor([bool(m0[u]) and lo<=gr[u]<hi and cond(W[u]) for u in range(U)])
    print(f'gap[{lo},{hi}) {name}: n={int(m.sum())} d={float(d[m].mean()):.4f} contrib={float(d[m].sum()/U):.5f}')
# within-utterance short gaps only (cls_real 1)
