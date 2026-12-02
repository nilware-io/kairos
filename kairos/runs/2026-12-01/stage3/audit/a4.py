# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, math, collections
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=P['nats']
avg=lambda arm,ev: sum(N[f'{arm}:{s}:{ev}'] for s in range(3))/3
nx=avg('next','real'); sh=avg('next_shuffled','own'); d=sh-nx; U=len(d)
k=P['k']; gr=P['gap_real']; gs=P['gap_shuf']; cr=P['cls_real']; W=P['word']
STOP=set('pbtdgkcq')
def fl(w):
    c=w[0]
    return 'stop' if c in STOP else ('vowel' if c in 'aeiou' else 'other')
idx=((k==0)&(cr>=0)).nonzero().flatten().tolist()
def bin_(g):
    if g<1e-9: return '0'
    if g<0.05: return '(0,.05)'
    if g<0.1: return '[.05,.1)'
    if g<0.3: return '[.1,.3)'
    if g<1: return '[.3,1)'
    return '>=1'
B=['0','(0,.05)','[.05,.1)','[.1,.3)','[.3,1)','>=1']
for gname,G in (('real',gr),('shuf',gs)):
    tab=collections.defaultdict(collections.Counter)
    for u in idx: tab[bin_(float(G[u]))][fl(W[u])]+=1
    print(gname)
    for b in B:
        c=tab[b]; n=sum(c.values())
        print(f'  gap {b:9s} n={n:6d} stop={c["stop"]/n:.3f} vowel={c["vowel"]/n:.3f} other={c["other"]/n:.3f}')
# stop-initial words: P(0<gap<0.1) real
for cls in ('stop','vowel','other'):
    us=[u for u in idx if fl(W[u])==cls]
    t=torch.tensor(us)
    g=gr[t]; 
    print(cls,'n',len(us),'P(0<gap<.1)',float(((g>0)&(g<0.1)).double().mean()),'P(gap>=.3)',float((g>=.3).double().mean()),'N1 mean d',float(d[t].mean()),
          'd in short(0,.1)', float(d[t][(g>0)&(g<0.1)].mean()), 'd gap0', float(d[t][g==0].mean()))
# by first letter: P(0<gap<0.1)
c=collections.Counter(); c2=collections.Counter()
for u in idx:
    l=W[u][0]; c[l]+=1
    if 0<gr[u]<0.1: c2[l]+=1
print('P(0<gap<0.1) by first letter (n>=1000):', {l:round(c2[l]/c[l],3) for l in sorted(c) if c[l]>=1000})
# MI between first letter and gap bin, real vs shuf
def MI(G):
    j=collections.Counter(); a=collections.Counter(); b=collections.Counter(); n=len(idx)
    for u in idx:
        x=W[u][0]; y=bin_(float(G[u])); j[(x,y)]+=1; a[x]+=1; b[y]+=1
    return sum(v/n*math.log(v*n/(a[x]*b[y])) for (x,y),v in j.items())
print('MI(first letter; gap bin) real',MI(gr),'shuf',MI(gs))
# MI between word identity (top words) and gap bin
def MIw(G):
    j=collections.Counter(); a=collections.Counter(); b=collections.Counter(); n=len(idx)
    for u in idx:
        x=W[u]; y=bin_(float(G[u])); j[(x,y)]+=1; a[x]+=1; b[y]+=1
    return sum(v/n*math.log(v*n/(a[x]*b[y])) for (x,y),v in j.items())
print('MI(word; gap bin) real',MIw(gr),'shuf',MIw(gs),'(plug-in, biased upward)')
