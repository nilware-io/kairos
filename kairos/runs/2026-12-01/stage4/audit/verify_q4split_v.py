# SPDX-License-Identifier: MIT
# Stage 4 audit (exploratory, after the runs). Copied from ~/.cache/kairos/stage4/audit/verify_q4split/v.py; run with: heavy .venv/bin/python <file>
import sys, statistics as st, torch
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import stage1b, stage4
P = stage4.CACHE / "audit" / "null"
d = stage1b.load("valid"); uf = d["uflag"].long(); U = len(uf)
f = torch.load(stage4.CACHE / "valid_feat.pt")
L = lambda a, s, k: torch.load(P / f"u_{a}_{s}_{k}.pt")
for nm, m in [("all", torch.ones(U, dtype=torch.bool)), ("no_utt", uf != 2)]:
    R = {k: [] for k in ["B","Sown","Sreal","info","dmg","Q4"]}
    for s in range(3):
        B = L("bnd_dur_sil", s, "sil")[m].mean().item(); So = L("bnd_dur_sil_uttshuf", s, f"sil_us{s}")[m].mean().item(); Sr = L("bnd_dur_sil_uttshuf", s, "sil")[m].mean().item()
        assert not L("bnd_dur_sil", s, "sil").isnan().any()
        for k, v in [("B",B),("Sown",So),("Sreal",Sr),("info",Sr-B),("dmg",So-Sr),("Q4",So-B)]: R[k].append(v)
    print(nm, int(m.sum()))
    for k, v in R.items(): print(f"  {k:5s}", " ".join(f"{x:.5f}" for x in v), f"mean {st.fmean(v):.5f} sd {st.stdev(v):.5f}")
    sig = max(st.stdev(R["Sreal"]), st.stdev(R["B"])); print(f"  info rule: mean {st.fmean(R['info']):.5f} > 2sig {2*sig:.5f}: {st.fmean(R['info'])>2*sig and all(x>0 for x in R['info'])}; share {st.fmean(R['info'])/st.fmean(R['Q4']):.3f}")
# sanity: how different are the shuffled sil from real
for s in range(3): print("frac units sil_us != sil", s, float((f[f'sil_us{s}'] != f['sil']).float().mean()))
