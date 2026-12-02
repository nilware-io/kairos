# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np, collections
d=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=d['nats']; S=[0,1,2]
k=d['k'].numpy(); seg=d['seg'].numpy(); gr=d['gap_real'].numpy(); cr=d['cls_real'].numpy(); gs=d['gap_shuf'].numpy()
word=np.array(d['word'],dtype=object)
Ds=np.stack([(N[f'next_shuffled:{s}:own']-N[f'next:{s}:real']).numpy() for s in S]); D=Ds.mean(0)
G=np.stack([(N[f'index:{s}:real']-N[f'next:{s}:real']).numpy() for s in S]).mean(0)
wi=k==0
segs,inv=np.unique(seg,return_inverse=True); ns=len(segs)
sumD=np.bincount(inv,D,ns); sumDs=[np.bincount(inv,x,ns) for x in Ds]; cnt=np.bincount(inv,minlength=ns)
g0=(wi&(cr==0)&(gs==0)).astype(float); sumD0=np.bincount(inv,D*g0,ns)
rng=np.random.default_rng(0); B=2000
bs=[];bs0=[]; bseed=[[] for _ in S]
for b in range(B):
    r=rng.integers(0,ns,ns); c=cnt[r].sum()
    bs.append(sumD[r].sum()/c); bs0.append(sumD0[r].sum()/sumD[r].sum())
    for i in S: bseed[i].append(sumDs[i][r].sum()/c)
print('segments',ns,'units/seg mean',cnt.mean())
print('N1 seed-avg',D.mean(),'95% CI (segment bootstrap)',np.percentile(bs,[2.5,97.5]))
for i in S: print(' seed',i,Ds[i].mean(),np.percentile(bseed[i],[2.5,97.5]))
print('share of N1 at gap0-both, CI',np.percentile(bs0,[2.5,97.5]))
segmean=sumD/cnt
print('per-segment mean D: frac segments >0:',np.mean(segmean>0),' median',np.median(segmean),' quantiles 5/25/75/95',np.percentile(segmean,[5,25,75,95]))
# top-decile segment concentration
o=np.sort(sumD)[::-1]; print('share of total D from top 10% segments:',o[:ns//10].sum()/o.sum())
# seed consistency: per-unit and per-word correlations
print('per-unit corr of D across seeds:',np.corrcoef(Ds)[0,1],np.corrcoef(Ds)[0,2],np.corrcoef(Ds)[1,2])
agg=collections.defaultdict(lambda:np.zeros(4))
for u in np.where(wi)[0]:
    a=agg[word[u]]; a[0]+=1; a[1:]+=Ds[:,u]
W=[w for w,a in agg.items() if a[0]>=50]; M=np.array([agg[w][1:]/agg[w][0] for w in W])
print('per-word mean D (words n>=50, %d words) corr across seeds:'%len(W),np.corrcoef(M.T)[0,1],np.corrcoef(M.T)[0,2],np.corrcoef(M.T)[1,2])
# by gap class, per seed
for c in [0,1,2,3]:
    m=wi&(cr==c); print(' cls',c,[round(Ds[i][m].mean(),4) for i in S])
m=wi&(cr==0)&(gs==0); print(' gap0-both',[round(Ds[i][m].mean(),4) for i in S])
# utterance change gap distribution vs pause
for c in [2,3]:
    m=wi&(cr==c); print('cls',c,'gap quantiles',np.round(np.nanpercentile(gr[m],[1,10,50,90,99]),3))
# utterance-change vs pause, matched gap bins
for a,b in [(0.3,0.5),(0.5,0.7),(0.7,1.0),(1.0,3)]:
    r=[]
    for c in [2,3]:
        m=wi&(cr==c)&(gr>=a)&(gr<b); r.append(f'cls{c} n={m.sum():5d} D={D[m].mean():+.3f} G={G[m].mean():+.3f}')
    print(f'[{a},{b})',' | '.join(r))
