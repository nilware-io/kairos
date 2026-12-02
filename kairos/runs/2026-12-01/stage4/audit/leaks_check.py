# SPDX-License-Identifier: MIT
# Stage 4 audit (exploratory, after the runs). Copied from ~/.cache/kairos/stage4/audit/leaks/check.py; run with: heavy .venv/bin/python <file>
# Stage 4 audit (exploratory, leaks lens): feature placement checks + per-unit slice decomposition (seed 0)
import sys, collections, math, statistics as st
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import torch, stage1, stage1b, stage4, timing
P = stage4.CACHE / "audit" / "interp"
A = torch.load(P/"u_bnd_dur_0_sil.pt"); B = torch.load(P/"u_bnd_dur_sil_0_sil.pt"); S = torch.load(P/"u_bnd_dur_sil_uttshuf_0_sil_us0.pt")
f = torch.load(stage4.CACHE/"valid_feat.pt"); d = stage1b.load("valid")
U = len(A); uf = d["uflag"].long(); uoff = d["u_off"]
print("nan", int(A.isnan().sum()), int(B.isnan().sum()), int(S.isnan().sum()))
print("means A B S", float(A.mean()), float(B.mean()), float(S.mean()), "(summary s0: 4.949469 4.868691 4.936782)")
for k,v in [("rest",0),("after_pause",1),("after_long_silence",2)]:
    m = uf==v; print("slice", k, int(m.sum()), "A", round(float(A[m].mean()),6), "B", round(float(B[m].mean()),6), "S", round(float(S[m].mean()),6))
b, dur, sil = f["b"], f["dur"], f["sil"]
print("leak: dur!=0 where b=0:", int(((b==0)&(dur!=0)).sum()), " sil!=0 where b=0:", int(((b==0)&(sil!=0)).sum()),
      " sil_us0!=0 where b=0:", int(((b==0)&(f["sil_us0"]!=0)).sum()))
# rebuild per-unit metadata from segments; compare sil at i with the actual gap before word of unit i+1
tok = stage1.tokenizer(); segs,_ = stage1b.load_split(stage1b.VALID_SETS, tok); keep = stage1.CONTEXT-2
gap_before = []; uchg = []; ws = []; cls_first = []; segi=[]; lastu=[]
for si, seg in enumerate(segs):
    text = " ".join(w[0] for w in seg); enc = tok(text, return_offsets_mapping=True)
    own = timing.unit_owners(text, enc["offset_mapping"], timing.word_spans(text)); n = min(len(own), keep)
    for u in range(n):
        o = own[u]; start = u==0 or own[u-1]!=o
        ws.append(start); gap_before.append(seg[o-1][3] if o>0 else -1.0); uchg.append(o>0 and seg[o-1][5]!=seg[o][5])
        cls_first.append(seg[o][0][0]); segi.append(si); lastu.append(u==n-1)
ws=torch.tensor(ws); gb=torch.tensor(gap_before,dtype=torch.float64); uchg=torch.tensor(uchg); lastu=torch.tensor(lastu)
# feature at i must equal gap before unit i+1 when i+1 starts a word in the same segment
nxt_ws = torch.zeros(U,dtype=torch.bool); nxt_ws[:-1] = ws[1:]; first = torch.zeros(U,dtype=torch.bool); first[uoff[:-1]] = True
nxt_first = torch.zeros(U,dtype=torch.bool); nxt_first[:-1]=first[1:]
m = nxt_ws & ~nxt_first & ~lastu
gbn = torch.zeros(U,dtype=torch.float64); gbn[:-1]=gb[1:]
print("b==1 exactly at units followed by a word start (in-seg):", bool(((b==1)[m]).all()), "b=1 elsewhere (excluding seg-last):", int(((b==1)&~m&~lastu).sum()))
print("sil[i] vs gap before word(i+1): max abs diff", float((sil[m].double()-gbn[m]).abs().max()))
# timing of information: sil[i] never reveals anything about unit i+1 except onset; check sil is 0 at the seg-last unit
print("sil at segment-last unit nonzero:", int((sil[lastu]!=0).sum()))
# per-unit decomposition (seed 0) by previous-gap bins at word-start units
prevb = torch.zeros(U); prevb[1:] = b[:-1]
q1 = A-B; q4 = S-B; q3=None
bins = collections.OrderedDict()
bins["in-word"] = (prevb==0) & ~first
wi = (prevb==1) & ~first
bins["seg-first"] = first
bins["sil=0"] = wi & (gb==0) & (uf!=2)
bins["0<sil<0.1"] = wi & (gb>0)&(gb<0.1)&(uf!=2)
bins["0.1-0.3"] = wi & (gb>=0.1)&(gb<0.3)&(uf!=2)
bins["0.3-1 within utt (uflag1)"] = wi & (uf==1)
bins[">=1s within utt"] = wi & (uf==2) & ~uchg
bins["utterance change"] = wi & uchg
tot=0
for k,mm in bins.items():
    n=int(mm.sum()); tot+=n
    c1=float(q1[mm].sum()/U); c4=float(q4[mm].sum()/U)
    print(f"{k:28s} n={n:7d} ({n/U:.3f}) Q1/u {float(q1[mm].mean()):+.4f} contr {c1:+.4f} ({c1/float(q1.mean()):.0%})  Q4/u {float(q4[mm].mean()):+.4f} contr {c4:+.4f} ({c4/float(q4.mean()):.0%})")
print("covered", tot, U)
print("uflag2 units that are not word-start (rest of word after long sil):", int(((uf==2)&~ws).sum()), "uflag2 word-start:", int(((uf==2)&ws).sum()))
print("uflag2 composition: utt-change units", int(((uf==2)&uchg).sum()), "within>=1s units", int(((uf==2)&~uchg).sum()))
# utterance-change gaps vs within-utterance pauses
ug = gb[ws & uchg]; wp = gb[ws & ~uchg & (gb>=0.3)]
qs=torch.tensor([.1,.25,.5,.75,.9],dtype=torch.float64)
print("utt-change gap quantiles", [round(x,3) for x in ug.quantile(qs).tolist()], "frac<0.3", float((ug<0.3).double().mean()), "frac>=1", float((ug>=1).double().mean()))
print("within pauses>=0.3 quantiles", [round(x,3) for x in wp.quantile(qs).tolist()], "n", len(wp))
# phonetic leak bound: MI between quantised gap (within utterance, word start) and next word's initial letter class
def cls(c):
    return "stop" if c in "pbtdkgc" else "vowel" if c in "aeiou" else "other"
idx = torch.nonzero(ws & ~first & ~uchg).flatten().tolist()
def qg(g): return 0 if g==0 else 1 if g<0.1 else 2 if g<0.3 else 3
J=collections.Counter(); 
for i in idx: J[(qg(float(gb[i])), cls(cls_first[i]))]+=1
N=sum(J.values()); pg=collections.Counter(); pc=collections.Counter()
for (g,c),v in J.items(): pg[g]+=v; pc[c]+=v
mi=sum(v/N*math.log((v/N)/((pg[g]/N)*(pc[c]/N))) for (g,c),v in J.items())
print("MI(gap bin; initial-letter class) nats per word-start", round(mi,5), "-> per unit", round(mi*N/U,5))
for g in range(4): print(" gap bin",g, {c: round(J[(g,c)]/pg[g],3) for c in ["stop","vowel","other"]}, pg[g])
