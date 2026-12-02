# SPDX-License-Identifier: MIT
# Stage 4 audit (exploratory, after the runs). Copied from ~/.cache/kairos/stage4/audit/null/analyse.py; run with: heavy .venv/bin/python <file>
import sys, statistics as st, torch
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import stage1b, stage4
P = stage4.CACHE / "audit" / "null"
f = torch.load(stage4.CACHE / "valid_feat.pt"); d = stage1b.load("valid")
uf = d["uflag"].long(); U = len(uf)
L = lambda a, s, k: torch.load(P / f"u_{a}_{s}_{k}.pt")
psil = torch.zeros(U); psil[1:] = f["sil"][:-1]
noutt = uf != 2
rows = {}
for s in range(3):
    us = f"sil_us{s}"
    B = L("bnd_dur_sil", s, "sil"); D = L("bnd_dur", s, "sil")
    Sown = L("bnd_dur_sil_uttshuf", s, us); Sreal = L("bnd_dur_sil_uttshuf", s, "sil"); Szero = L("bnd_dur_sil_uttshuf", s, "zero")
    Bzero = L("bnd_dur_sil", s, "zero"); Bsh = L("bnd_dur_sil", s, us)
    pch = torch.zeros(U, dtype=torch.bool); pch[1:] = (f[us] != f["sil"])[:-1]
    r = {}
    for nm, m in [("all", torch.ones(U, dtype=torch.bool)), ("no_utt", noutt), ("changed", pch), ("unchanged", ~pch)]:
        n = int(m.sum()); w = n / U
        mu = lambda x: float(x[m].mean())
        r[nm] = dict(n=n, Q4=mu(Sown) - mu(B), info=mu(Sreal) - mu(B), damage=mu(Sown) - mu(Sreal),
                     Q1=mu(D) - mu(B), B0_minus_D=mu(Bzero) - mu(D), S0_minus_D=mu(Szero) - mu(D),
                     Bsh_minus_B=mu(Bsh) - mu(B), Sreal_minus_D=mu(Sreal) - mu(D), Sown_minus_D=mu(Sown) - mu(D))
    rows[s] = r
    print(f"seed {s}: B {float(B.mean()):.5f} D {float(D.mean()):.5f} Sown {float(Sown.mean()):.5f} Sreal {float(Sreal.mean()):.5f} Szero {float(Szero.mean()):.5f} Bzero {float(Bzero.mean()):.5f} Bsh {float(Bsh.mean()):.5f}  changed-units {int(pch.sum())}")
for nm in ["all", "no_utt", "changed", "unchanged"]:
    print(f"\n== slice {nm} (n={rows[0][nm]['n']}, per-unit mean over slice)")
    for k in ["Q4", "info", "damage", "Q1", "B0_minus_D", "S0_minus_D", "Bsh_minus_B", "Sreal_minus_D", "Sown_minus_D"]:
        v = [rows[s][nm][k] for s in range(3)]
        print(f"  {k:14s} " + " ".join(f"{x:+.4f}" for x in v) + f"  mean {st.fmean(v):+.4f} sd {st.stdev(v):.4f}")
