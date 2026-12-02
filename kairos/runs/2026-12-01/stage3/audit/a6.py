# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, collections, statistics
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=P['nats']; avg=lambda arm,ev: sum(N[f'{arm}:{s}:{ev}'] for s in range(3))/3
nx=avg('next','real'); sh=avg('next_shuffled','own'); d=sh-nx; U=len(d)
k=P['k']; gr=P['gap_real']; gs=P['gap_shuf']; W=P['word']; cr=P['cls_real']; seg=P['seg']
tr=P['tau_real']; ts=P['tau_shuf']
same=torch.cat([torch.tensor([False]),seg[1:]==seg[:-1]])
dtr=torch.full((U,),float('nan'),dtype=torch.float64); dts=dtr.clone()
dtr[1:]=tr[1:]-tr[:-1]; dts[1:]=ts[1:]-ts[:-1]
b=same&(k==0)
for nm,x in (('real',dtr),('shuf',dts)):
    print(nm,'word-boundary gap feature <=0.0100001 s:',int((x[b]<=0.0100001).sum()),' <=0:',int((x[b]<=0).sum()),' within-word value set:',sorted(set((x[same&(k>0)]*1000).round().tolist())))
# d vs words since last real long silence (>=0.3 or utterance) for units with gap_real==0 and gap_shuf==0
since=torch.zeros(U,dtype=torch.long); c=999
for u in range(U):
    if k[u]==0:
        if cr[u]==-1: c=999
        elif cr[u]>=2: c=0
        else: c+=1
    since[u]=c
m=(k==0)&(gr==0)&(gs==0)&(cr>=0)
print('real=0 & shuf=0 word-initial units, d by #words since last real pause>=0.3s/utt change:')
for lo,hi in ((1,1),(2,2),(3,4),(5,8),(9,16),(17,998)):
    mm=m&(since>=lo)&(since<=hi)
    print(f'  {lo}-{hi}: n={int(mm.sum())} d={float(d[mm].mean()):.4f}')
# duration residual of previous word by next-word first letter class (gap_real==0)
mm=((k==0)&(cr>=0)).nonzero().flatten().tolist()
by=collections.defaultdict(list)
for u in mm: by[P['prev_word'][u]].append(float(P['dur_prev'][u]))
mean={w:statistics.fmean(v) for w,v in by.items()}
res=collections.defaultdict(list)
V=set('aeiou'); S=set('pbtdgkcq')
for u in mm:
    pw=P['prev_word'][u]
    if len(by[pw])<20: continue
    r=float(P['dur_prev'][u])/mean[pw]
    f=W[u][0]; cl='stop' if f in S else 'vowel' if f in V else 'other'
    res[(cl,'gap0' if gr[u]==0 else 'gap>0')].append(r)
for kk,v in sorted(res.items()): print('dur_prev/mean(prev word)',kk,len(v),round(statistics.fmean(v),4))
