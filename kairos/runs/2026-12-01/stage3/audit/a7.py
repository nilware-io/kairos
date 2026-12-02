# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import torch, collections, statistics, math, random
P=torch.load(str(__import__('stage1b').CACHE / 's3_probe.pt'),weights_only=False)
k=P['k']; gr=P['gap_real']; W=P['word']; cr=P['cls_real']; PW=P['prev_word']; D=P['dur_prev']
mm=((k==0)&(cr>=0)).nonzero().flatten().tolist()
by=collections.defaultdict(list)
for u in mm: by[PW[u]].append(float(D[u]))
mean={w:statistics.fmean(v) for w,v in by.items() if len(v)>=20}
rows=[(W[u], float(D[u])/mean[PW[u]], float(gr[u])) for u in mm if PW[u] in mean]
def mi(pairs):
    n=len(pairs); j=collections.Counter(pairs); a=collections.Counter(x for x,_ in pairs); b=collections.Counter(y for _,y in pairs)
    return sum(v/n*math.log(v*n/(a[x]*b[y])) for (x,y),v in j.items())
def run(rows,label,key):
    r=[x[1] for x in rows]; qs=statistics.quantiles(r,n=10)
    dec=lambda v: sum(v>q for q in qs)
    pairs=[(key(w),dec(rr)) for w,rr,_ in rows]
    real=mi(pairs)
    ys=[p[1] for p in pairs]; random.Random(0).shuffle(ys)
    null=mi([(p[0],y) for p,y in zip(pairs,ys)])
    print(f'{label}: n={len(rows)} MI={real:.4f} null={null:.4f} net={real-null:.4f} nats/word')
g0=[x for x in rows if x[2]==0]
run(g0,'gap0: first letter vs prev-word duration-residual decile',lambda w:w[0])
run(g0,'gap0: word identity vs prev-word duration-residual decile',lambda w:w)
run(rows,'all: word identity vs prev-word duration-residual decile',lambda w:w)
# gap bins MI with word identity, real vs shuffled, with permutation null
def gb(g): return 0 if g<1e-9 else 1 if g<.1 else 2 if g<.3 else 3 if g<1 else 4
gs=P['gap_shuf']
pr=[(W[u],gb(float(gr[u]))) for u in mm]; ps=[(W[u],gb(float(gs[u]))) for u in mm]
ys=[p[1] for p in pr]; random.Random(1).shuffle(ys)
print('word vs real gap bin MI',round(mi(pr),4),'shuf',round(mi(ps),4),'perm null',round(mi([(p[0],y) for p,y in zip(pr,ys)]),4))
