# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np
d=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
n=d['nats']
def m(a,e): return np.mean([n[f"{a}:{s}:{e}"].numpy() for s in range(3)],0)
I=m('index','real');Du=m('dual','real');N=m('next','real');Sr=m('next_shuffled','real');So=m('next_shuffled','own')
k=np.asarray(d['k']);cr=np.asarray(d['cls_real']);cs=np.asarray(d['cls_shuf'])
gr=np.nan_to_num(np.asarray(d['gap_real'],float),nan=-1);gs=np.nan_to_num(np.asarray(d['gap_shuf'],float),nan=-1)
print("means I Du N Sr So",I.mean(),Du.mean(),N.mean(),Sr.mean(),So.mean())
sl={'k>0':k>0,'k0 c0':(k==0)&(cr==0),'k0 c1':(k==0)&(cr==1),'k0 c2':(k==0)&(cr==2),'k0 c3':(k==0)&(cr==3),
 'k0 both0':(k==0)&(gr==0)&(gs==0)&(cr==0)&(cs==0),'k0 real0 shuf>0':(k==0)&(gr==0)&(cr==0)&(gs>0)}
for nm,s in sl.items():
  print(f"{nm:16s} n={s.sum():6d} I-So={np.mean(I[s]-So[s]):.4f} Du-So={np.mean(Du[s]-So[s]):.4f} I-N={np.mean(I[s]-N[s]):.4f} frac(So>I)={np.mean(So[s]>I[s]):.3f}")
# shuffled model on own data vs real data at shuffled-gap-inserted units
s=(k==0)&(cr==0)&(gs>0)
print("real0,shuf>0: So-N",np.mean(So[s]-N[s]),"Sr-N",np.mean(Sr[s]-N[s]))
# fraction of N1 where So worse than index (channel actively harmful)
D=So-N; harm=np.clip(So-I,0,None)
print("N1",D.mean()," mean(So-I) positive part",harm.mean(), " sum(So-I) on k0",np.sum((So-I)[k==0])/len(D))
# Does shuffled model beat dual/index everywhere by class of SHUFFLED gap
for c in range(4):
  s=(k==0)&(cs==c); print("shufcls",c,s.sum(),"I-So",np.mean(I[s]-So[s]).round(4),"I-N(real cls same units)",np.mean(I[s]-N[s]).round(4))
