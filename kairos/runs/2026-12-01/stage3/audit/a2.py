# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, math, collections
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=P['nats']
def avg(arm,ev): return sum(N[f'{arm}:{s}:{ev}'] for s in range(3))/3
nx=avg('next','real'); sh=avg('next_shuffled','own'); shr=avg('next_shuffled','real'); ix=avg('index','real'); du=avg('dual','real')
d=sh-nx; U=len(d)
k=P['k']; cr=P['cls_real']; cs=P['cls_shuf']; gr=P['gap_real']; gs=P['gap_shuf']
def row(name,m):
    n=int(m.sum()); 
    print(f'{name:40s} n={n:7d} frac={n/U:.3f} next={nx[m].mean():.3f} shuf_own={sh[m].mean():.3f} d={d[m].mean():+.4f} contrib={d[m].sum()/U:+.4f} index-next={(ix-nx)[m].mean():+.3f} shuf_real-next={(shr-nx)[m].mean():+.4f}')
row('all',torch.ones(U,dtype=bool))
row('k>0 (inside word)',k>0)
row('k==0 first word of seg',(k==0)&(cr==-1))
for c in range(4): row(f'k==0 cls_real={c}',(k==0)&(cr==c))
print('-- by shuffled class of the gap seen in shuffled data')
for c in range(4): row(f'k==0 cls_shuf={c}',(k==0)&(cs==c))
print('-- joint')
for c in range(4):
  for c2 in range(4): row(f'k==0 real={c} shuf={c2}',(k==0)&(cr==c)&(cs==c2))
print('-- by real gap bins (k==0)')
bins=[0,1e-9,0.05,0.1,0.15,0.2,0.3,0.5,1.0,10]
for lo,hi in zip(bins[:-1],bins[1:]):
    row(f'gap_real in [{lo},{hi})',(k==0)&(gr>=lo)&(gr<hi))
# position i: k of the unit *before*; units k>0 by k
print('-- k>0 by k')
for kk in range(1,10): row(f'k=={kk}' if kk<9 else 'k>=9',(k==kk) if kk<9 else (k>=9))
