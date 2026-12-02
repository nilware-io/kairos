# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np, collections, re
d=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
N=d['nats']; S=[0,1,2]
k=d['k'].numpy(); seg=d['seg'].numpy(); gr=d['gap_real'].numpy(); gs=d['gap_shuf'].numpy()
cr=d['cls_real'].numpy(); cs=d['cls_shuf'].numpy(); dp=d['dur_prev'].numpy()
word=np.array(d['word'],dtype=object); prev=np.array(d['prev_word'],dtype=object)
Ds=np.stack([(N[f'next_shuffled:{s}:own']-N[f'next:{s}:real']).numpy() for s in S]); D=Ds.mean(0)
Xs=np.stack([(N[f'next_shuffled:{s}:real']-N[f'next:{s}:real']).numpy() for s in S]); X=Xs.mean(0)
G=np.stack([(N[f'index:{s}:real']-N[f'next:{s}:real']).numpy() for s in S]).mean(0)
Gd=np.stack([(N[f'index:{s}:real']-N[f'dual:{s}:real']).numpy() for s in S]).mean(0)
tot=D.sum(); n=len(D)
wi=k==0
g0=wi&(cr==0)&(gs==0)   # gap 0 in both real and shuffled
print('== gap0-both: D (own) vs X (shuffled model on REAL data) ==')
print('n',g0.sum(),'D',D[g0].mean(),'X',X[g0].mean(),'G',G[g0].mean(),'index-dual',Gd[g0].mean())
print('overall X',X.mean(),' D',D.mean())
for c in [0,1,2,3]:
    m=wi&(cr==c); print(' cls',c,'D',round(D[m].mean(),4),'X',round(X[m].mean(),4),'G',round(G[m].mean(),4),'idx-dual',round(Gd[m].mean(),4))
# dur_prev residual (phrase-final lengthening) at gap0-both
pw=prev[g0]; dd=dp[g0]; Dg=D[g0]; Gg=G[g0]
mu=collections.defaultdict(list)
for w,x in zip(pw,dd): mu[w].append(np.log(x))
stat={w:(np.mean(v),np.std(v)+1e-3,len(v)) for w,v in mu.items()}
z=np.array([(np.log(x)-stat[w][0])/stat[w][1] if stat[w][2]>=20 else np.nan for w,x in zip(pw,dd)])
print('\n== gap0-both, by z-scored log duration of previous word (prev words with >=20 tokens) ==')
qs=np.nanquantile(z,[0,.2,.4,.6,.8,1])
for a,b in zip(qs[:-1],qs[1:]):
    m=(z>=a)&(z<=b); print(f' z[{a:+.2f},{b:+.2f}] n={m.sum():6d} D={Dg[m].mean():+.4f} G={Gg[m].mean():+.4f}')
# what follows: is next word after a long prev word a sentence-start-ish word? D on gap0 for func/content
FW=set('the and a of to in he she it i but that was his her they we you as for with at so then when'.split())
print('\n== gap0-both top 15 words by total D ==')
agg=collections.defaultdict(lambda:[0,0.])
for u in np.where(g0)[0]: a=agg[word[u]]; a[0]+=1; a[1]+=D[u]
for w,a in sorted(agg.items(),key=lambda kv:-kv[1][1])[:15]: print(f'  {w:10s} n={a[0]:6d} tot={a[1]:7.1f} mean={a[1]/a[0]:+.3f}')
print('gap0-both share of N1:', D[g0].sum()/tot)
# top prev words at gap0 (D by previous word)
agg=collections.defaultdict(lambda:[0,0.])
for u in np.where(g0)[0]: a=agg[prev[u]]; a[0]+=1; a[1]+=D[u]
print('gap0-both top 15 PREVIOUS words by total D:')
for w,a in sorted(agg.items(),key=lambda kv:-kv[1][1])[:15]: print(f'  {w:10s} n={a[0]:6d} tot={a[1]:7.1f} mean={a[1]/a[0]:+.3f}')

# Artifact (a): stop-initial words
def stop(w):
    if w[:2] in ('th','ch','ph','sh','gh','kn','gn','ce','ci','cy','ps','pn'): return False
    return w[0] in 'ptkbdgcq'
isst=np.array([stop(w) for w in word]); isf=np.array([w in FW for w in word])
print('\n== stop-initial vs other, CONTENT words, word-initial units ==')
for nm,m0 in [('gap=0',(cr==0)),('short',cr==1),('pause',cr==2),('utt',cr==3)]:
    r=[]
    for lab,f in [('stop',isst),('other',~isst)]:
        m=wi&m0&f&~isf
        r.append(f'{lab} n={m.sum():6d} gap={np.nanmean(gr[m]):.3f} D={D[m].mean():+.4f} G={G[m].mean():+.4f}')
    print(f'{nm:6s}',' | '.join(r))
# short-gap length distribution: stop vs other (closure leak predicts many short gaps before stops)
m=wi&(cr>=0)&(cr<3)&~isf
for lab,f in [('stop',isst),('other',~isst)]:
    mm=m&f; print(f'P(gap in (0,0.1]) {lab}: {np.mean((gr[mm]>0)&(gr[mm]<=0.1)):.4f}  P(gap>0) {np.mean(gr[mm]>0):.4f}')
# Within cls1 (short gaps), D as function of gap length bins
print('\n== D,G by real gap length bins (word-initial, excluding utterance change) ==')
for a,b in [(0,1e-9),(1e-9,0.05),(0.05,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.5),(0.5,1),(1,9)]:
    m=wi&(cr>=0)&(cr<3)&(gr>=a)&(gr<b) if a>0 else wi&(cr==0)
    print(f' [{a:.2f},{b:.2f}) n={m.sum():6d} D={D[m].mean():+.4f} G={G[m].mean():+.4f} share={D[m].sum()/tot:+.3f}')
