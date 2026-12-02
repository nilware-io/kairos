# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import os; os.makedirs(str(__import__('stage1b').CACHE / 'audit'), exist_ok=True)
import torch, numpy as np, collections
d=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=d['nats']; S=[0,1,2]
k=d['k'].numpy(); seg=d['seg'].numpy(); gr=d['gap_real'].numpy(); gs=d['gap_shuf'].numpy()
cr=d['cls_real'].numpy(); cs=d['cls_shuf'].numpy(); dp=d['dur_prev'].numpy()
word=np.array(d['word'],dtype=object); prev=np.array(d['prev_word'],dtype=object)
Ds=np.stack([(N[f'next_shuffled:{s}:own']-N[f'next:{s}:real']).numpy() for s in S])
Gs=np.stack([(N[f'index:{s}:real']-N[f'next:{s}:real']).numpy() for s in S])
Xs=np.stack([(N[f'next_shuffled:{s}:real']-N[f'next:{s}:real']).numpy() for s in S])
D=Ds.mean(0); G=Gs.mean(0)
ok=~np.isnan(D)
n=ok.sum(); print('scored units',n,'of',len(D))
print('N1 per seed', np.nanmean(Ds,1), 'mean',np.nanmean(D))
print('G per seed', np.nanmean(Gs,1))
print('next_shuffled evaluated on REAL minus next:', np.nanmean(Xs,1))
wi=(k==0)&ok
tot=np.nansum(D)
print('\n== D split by word-initial vs internal ==')
for nm,m in [('k==0',wi),('k>0',ok&(k>0)),('k==0 first word (cls -1)',wi&(cr==-1))]:
    print(f'{nm:28s} n={m.sum():7d} meanD={D[m].mean():+.4f} share={D[m].sum()/tot:.3f} meanG={G[m].mean():+.4f}')
# k>0 by k
for kk in range(1,8):
    m=ok&(k==kk); 
    if m.sum(): print(' k',kk,m.sum(),f'{D[m].mean():+.4f}')
print('\n== word-initial, by real gap class ==')
for c in [-1,0,1,2,3]:
    m=wi&(cr==c); print(f'cls_real {c:2d} n={m.sum():6d} meanD={D[m].mean():+.4f} shareN1={D[m].sum()/tot:.3f} meanG={G[m].mean():+.4f}')
print('\n== word-initial, real class x shuffled class: mean D (n) ==')
for c in [0,1,2,3]:
    row=[]
    for c2 in [0,1,2,3]:
        m=wi&(cr==c)&(cs==c2); row.append(f'{D[m].mean():+.3f}({m.sum()})' if m.sum() else '   -   ')
    print(c,'  '.join(row))
same=wi&(np.abs(gr-gs)<1e-9)&(cr>=0)
diff=wi&(np.abs(gr-gs)>=1e-9)
print('\nword-initial gap unchanged by shuffle: n',same.sum(),'meanD',D[same].mean(),'share',D[same].sum()/tot)
print('  of which gap==0 both:', (same&(gr==0)).sum(), D[same&(gr==0)].mean(), D[same&(gr==0)].sum()/tot)
print('word-initial gap changed: n',diff.sum(),'meanD',D[diff].mean(),'share',D[diff].sum()/tot)

FW=set('the and a of to in he she it i but that was his her they we you as for with at so then when'.split())
isf=np.array([w in FW for w in word])
print('\n== function vs content (word-initial), by real gap ==')
bins=[('first',cr==-1),('gap=0',(cr>=0)&(gr==0)),('0<gap<0.3',(gr>0)&(gr<0.3)&(cr!=3)),('0.3-1',(gr>=0.3)&(gr<1)&(cr!=3)),('>=1 noUC',(gr>=1)&(cr!=3)),('utt change',cr==3)]
for nm,b in bins:
    out=[]
    for lab,f in [('func',isf),('cont',~isf)]:
        m=wi&b&f; out.append(f'{lab} n={m.sum():6d} D={D[m].mean():+.4f} G={G[m].mean():+.4f} share={D[m].sum()/tot:+.3f}')
    print(f'{nm:11s}',' | '.join(out))
print('\n== top 30 words by total D (word-initial units only) / and over all units of the word ==')
agg=collections.defaultdict(lambda:[0,0.,0.,0.,0, 0.])
idx=np.where(wi)[0]
for u in idx:
    a=agg[word[u]]; a[0]+=1; a[1]+=D[u]; a[2]+= (gr[u] if not np.isnan(gr[u]) else 0); a[3]+= (1 if (cr[u]==2 or cr[u]==3) else 0); a[5]+=G[u]
# all-unit totals per word
allt=collections.defaultdict(float)
for u in np.where(ok)[0]: allt[word[u]]+=D[u]
top=sorted(agg.items(),key=lambda kv:-kv[1][1])[:30]
print(f'{"word":12s} {"n":>6s} {"totD":>8s} {"meanD":>7s} {"meanG":>7s} {"gap":>6s} {"frPause":>7s} {"totD_allunits":>8s}')
for w,a in top:
    print(f'{w:12s} {a[0]:6d} {a[1]:8.1f} {a[1]/a[0]:+7.3f} {a[5]/a[0]:+7.3f} {a[2]/a[0]:6.3f} {a[3]/a[0]:7.3f} {allt[w]:8.1f}')
print('top30 share of N1 total:', sum(a[1] for w,a in top)/tot)
print('bottom 10 words:')
for w,a in sorted(agg.items(),key=lambda kv:kv[1][1])[:10]:
    print(f'{w:12s} {a[0]:6d} {a[1]:8.1f} {a[1]/a[0]:+7.3f}')
np.save(str(__import__('stage1b').CACHE / 'audit') + '/D.npy',D)
