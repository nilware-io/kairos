# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, numpy as np, collections
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
n=P['nats']; D=np.mean([(n[f"next_shuffled:{s}:own"]-n[f"next:{s}:real"]).numpy() for s in range(3)],0)
X=np.mean([(n[f"next_shuffled:{s}:real"]-n[f"next:{s}:real"]).numpy() for s in range(3)],0)
k=np.asarray(P['k']); gr=np.asarray(P['gap_real'],float); gs=np.asarray(P['gap_shuf'],float)
cr=np.asarray(P['cls_real']); w=list(P['word']); pw=list(P['prev_word']); dp=np.asarray(P['dur_prev'],float)
def cls(s):
    if s[:2] in('th','sh','ph','ch','kn','gn','wh','wr'): return 'other'
    c=s[0]
    if c in 'ptkbdg': return 'stop'
    if c in 'aeiou': return 'vowel'
    return 'other'
oc=np.array([cls(x) if x else 'none' for x in w])
bz=(k==0)&(cr==0)&(gr==0)&(gs==0)
print("both0 n",bz.sum(),"D",D[bz].mean())
for c in ['stop','vowel','other']:
    m=bz&(oc==c); print(c,m.sum(),"D %.4f X %.4f"%(D[m].mean(),X[m].mean()))
# duration residual of prev word (z within prev word type)
idx=np.where(bz)[0]
byw=collections.defaultdict(list)
for i in idx: byw[pw[i]].append(i)
z=np.full(len(D),np.nan)
for t,ii in byw.items():
    if len(ii)>=20:
        v=np.log(dp[ii]); z[ii]=(v-v.mean())/(v.std()+1e-9)
m=bz&np.isfinite(z)
for c in ['stop','vowel','other']:
    mm=m&(oc==c); q=np.quantile(z[m],[.2,.4,.6,.8]); b=np.digitize(z[mm],q)
    print(c,"D by z-quintile",[round(D[mm][b==j].mean(),3) for j in range(5)], "P(class) by quintile",)
qz=np.digitize(z[m],np.quantile(z[m],[.2,.4,.6,.8]))
print("P(onset) by z quintile:",[{c:round(np.mean(oc[m][qz==j]==c),3) for c in ['stop','vowel']} for j in range(5)])
# word-type fixed effect: fraction of both0 D variance across onset classes explained by word means
wm=collections.defaultdict(list)
for i in idx: wm[w[i]].append(D[i])
mean_w={a:np.mean(b) for a,b in wm.items()}
resid=np.array([D[i]-mean_w[w[i]] for i in idx])
oci=oc[idx]
for c in ['stop','vowel','other']: print("resid after word-FE",c,round(resid[oci==c].mean(),5))
# within same word, D vs z interaction
zz=z[idx]; ok=np.isfinite(zz)
print("corr(resid, z) overall",np.corrcoef(resid[ok],zz[ok])[0,1])
for c in ['stop','vowel','other']:
    o=ok&(oci==c); print(" corr",c,np.corrcoef(resid[o],zz[o])[0,1], o.sum())
cnt=collections.Counter(w[i] for i in np.where(k==0)[0]); top=set(x for x,_ in cnt.most_common(50))
cont=np.array([x not in top for x in w])
qs=np.quantile(z[m],[.2,.4,.6,.8])
for c in ['stop','vowel','other']:
    mm=m&(oc==c)&cont; b=np.digitize(z[mm],qs)
    print("content",c,mm.sum(),"D by z-q",[round(D[mm][b==j].mean(),3) for j in range(5)])
mc=m&cont; qb=np.digitize(z[mc],qs)
print("content P(vowel) by z-q",[round(np.mean(oc[mc][qb==j]=='vowel'),3) for j in range(5)])
# total contribution of vowel x top-zquintile at both0
N=len(D); mm=m&(oc=='vowel'); b=np.digitize(z[mm],qs)
print("contrib vowel both0 excess over 'other' level", (D[mm].sum()-0.0607*mm.sum())/N, "contrib vowel content", (D[m&(oc=='vowel')&cont].sum()-0.0607*(m&(oc=='vowel')&cont).sum())/N)
for t in ['and','of','in','is','it','a','i','as','on','are']:
    mm=m&(np.array(w)==t) if False else None
W=np.array(w)
for t in ['and','of','in','is','as','on','are','it']:
    mm=m&(W==t); b=np.digitize(z[mm],qs); print(t,mm.sum(),[round(D[mm][b==j].mean(),3) for j in range(5)])
