# SPDX-License-Identifier: MIT
# Stage 4 audit (exploratory, after the runs). Copied from ~/.cache/kairos/stage4/audit/interp2/bins2.py; run with: heavy .venv/bin/python <file>
# Interpretation audit (exploratory, seed 0): where do Q1 and Q4 come from? Valid only.
import sys, torch, collections
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import stage1, stage1b, stage4
P = stage4.CACHE / "audit" / "interp"
A = torch.load(P / "u_bnd_dur_0_sil.pt"); B = torch.load(P / "u_bnd_dur_sil_0_sil.pt"); S = torch.load(P / "u_bnd_dur_sil_uttshuf_0_sil_us0.pt")
print("nan", int(A.isnan().sum()), int(B.isnan().sum()), int(S.isnan().sum()), "means", float(A.mean()), float(B.mean()), float(S.mean()))
f = torch.load(stage4.CACHE / "valid_feat.pt"); d = stage1b.load("valid")
U = len(A); uf = d["uflag"].long(); uoff = d["u_off"]
first = torch.zeros(U, dtype=torch.bool); first[uoff[:-1]] = True
prevb = torch.zeros(U); prevb[1:] = f["b"][:-1]
psil = torch.zeros(U); psil[1:] = f["sil"][:-1]
psh = torch.zeros(U); psh[1:] = f["sil_us0"][:-1]
q1 = A - B; q4 = S - B; sd = A - S; N = U
wi = (prevb == 1) & ~first
bins = collections.OrderedDict()
bins["in-word"] = (prevb == 0) & ~first
bins["seg-first"] = first
bins["sil=0"] = wi & (psil == 0) & (uf != 2)
bins["0<sil<0.3"] = wi & (psil > 0) & (psil < 0.3) & (uf != 2)
bins["0.3-1 (uflag1)"] = wi & (uf == 1)
bins["uflag2"] = wi & (uf == 2)
print(f"{'bin':16s} {'n':>7s} {'share':>6s} | {'Q1/u':>7s} {'%Q1':>5s} | {'Q4/u':>7s} {'%Q4':>5s} | {'shufsil-none/u':>7s} {'%':>5s}")
for k, m in bins.items():
    n = int(m.sum())
    r = []
    for q in (q1, q4, sd):
        c = float(q[m].sum() / N); r += [float(q[m].mean()), c / float(q.mean())]
    print(f"{k:16s} {n:7d} {n/N:6.3f} | {r[0]:7.4f} {r[1]:5.0%} | {r[2]:7.4f} {r[3]:5.0%} | {r[4]:7.4f} {r[5]:5.0%}")
ch = psh != psil
for k in ["sil=0", "0<sil<0.3", "0.3-1 (uflag1)", "uflag2"]:
    m = bins[k]
    print(f"{k}: Q4 shuffle-changed {float(q4[m&ch].mean()) if (m&ch).any() else 0:.4f} n={int((m&ch).sum())} contrib {float(q4[m&ch].sum()/N):.4f} | unchanged {float(q4[m&~ch].mean()):.4f} n={int((m&~ch).sum())} contrib {float(q4[m&~ch].sum()/N):.4f}")
print("Q1 total", float(q1.mean()), "Q4 total", float(q4.mean()), "bnd_dur - uttshuf", float(sd.mean()))
tok = stage1.tokenizer(); ids = d["ids"].long()
for k in ["sil=0", "0.3-1 (uflag1)"]:
    m = bins[k]; acc = collections.defaultdict(lambda: [0.0, 0])
    for i in torch.nonzero(m).flatten().tolist():
        w = tok.decode([int(ids[i])]); acc[w][0] += float(q4[i]); acc[w][1] += 1
    top = sorted(acc.items(), key=lambda kv: -kv[1][0])[:15]
    print(k, "top Q4 contributors (word,n,mean):", [(w, n, round(s / n, 3)) for w, (s, n) in top])
# sanity: valid text has any punctuation / uppercase?
txt = tok.decode(ids[:3000].tolist())
print("uppercase chars", sum(c.isupper() for c in txt), "punct", sum(c in ".,;:!?" for c in txt)); print(repr(txt[:300]))
