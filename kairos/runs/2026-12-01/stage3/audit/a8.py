# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=P['nats']; avg=lambda arm,ev: sum(N[f'{arm}:{s}:{ev}'] for s in range(3))/3
nx=avg('next','real'); sh=avg('next_shuffled','own'); ix=avg('index','real'); d=sh-nx
k=P['k']; gr=P['gap_real']; cr=P['cls_real']
for lo,hi in ((0.3,0.5),(0.5,0.7),(0.7,1.0),(1.0,3)):
  for c in (2,3):
    m=(k==0)&(cr==c)&(gr>=lo)&(gr<hi)
    if m.sum()>50: print(f'gap[{lo},{hi}) cls={c} n={int(m.sum())} d={float(d[m].mean()):.3f} index-next={float((ix-nx)[m].mean()):.3f} index={float(ix[m].mean()):.3f}')
for c in (2,3):
    m=(k==0)&(cr==c); print('cls',c,'gap deciles',[round(float(x),2) for x in torch.quantile(gr[m],torch.linspace(0.1,0.9,9,dtype=torch.float64))])
