# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np
d=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
n=d['nats']
def m(a,ev): return np.mean([n[f"{a}:{s}:{ev}"].numpy() for s in range(3)],0)
I=m('index','real');Du=m('dual','real');N=m('next','real');S=m('next_shuffled','own');SR=m('next_shuffled','real')
print('means index dual next shuf_own shuf_real',[round(float(x.mean()),4) for x in (I,Du,N,S,SR)])
k=np.asarray(d['k']);cr=np.asarray(d['cls_real']);gr=np.asarray(d['gap_real'],float)
w0=k==0
for nm,msk in [('all',np.ones_like(w0)),('k0',w0),('k>0',~w0),('k0 cls0',w0&(cr==0)),('k0 cls1',w0&(cr==1)),('k0 cls2',w0&(cr==2)),('k0 cls3',w0&(cr==3))]:
  print(nm,msk.sum(),'index-shuf',round(float((I-S)[msk].mean()),4),'dual-shuf',round(float((Du-S)[msk].mean()),4),'index-next',round(float((I-N)[msk].mean()),4),'N1',round(float((S-N)[msk].mean()),4))
# entropy of real class at k0
c=cr[w0&(cr>=0)];p=np.bincount(c)/len(c);print('P cls',p,'H',-(p*np.log(p)).sum())
# total budget: fraction of index-next explained
print('N1/(index-next)',(S-N).mean()/(I-N).mean())
