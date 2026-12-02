# SPDX-License-Identifier: MIT
# Stage 4 audit (exploratory, after the runs). Copied from ~/.cache/kairos/stage4/audit/null/evalnull.py; run with: heavy .venv/bin/python <file>
# Stage 4 audit (exploratory, no training): per-unit valid nats for checkpoints under chosen silence inputs. CPU only.
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import torch
import stage0, stage1, stage1b, stage4
torch.set_num_threads(int(os.environ.get("NT", "16")))
OUT = stage4.CACHE / "audit" / "null"
tok = stage1.tokenizer(); pre = stage0.prefix(tok)
f = torch.load(stage4.CACHE / "valid_feat.pt")
base = stage1b.load("valid")
JOBS = []
for s in range(3):
    us = f"sil_us{s}"
    JOBS += [("bnd_dur_sil_uttshuf", s, "sil"), ("bnd_dur_sil_uttshuf", s, us), ("bnd_dur_sil_uttshuf", s, "zero"),
             ("bnd_dur_sil", s, "sil"), ("bnd_dur_sil", s, "zero"), ("bnd_dur_sil", s, us), ("bnd_dur", s, "sil")]
for arm, seed, key in JOBS:
    out = OUT / f"u_{arm}_{seed}_{key}.pt"
    if out.exists():
        continue
    d = dict(base)
    sil = torch.zeros_like(f["sil"]) if key == "zero" else f[key]
    d["feat"] = torch.stack([f["b"], f["dur"], sil], 1)
    m = stage4.Feat(stage1.base_model(), stage4.CHANNELS[arm])
    m.load_state_dict(torch.load(stage4.CACHE / f"ckpt_{arm}_seed{seed}.pt", map_location="cpu")); m.eval()
    U = int(d["u_off"][-1]); res = torch.full((U,), float("nan"), dtype=torch.float64)
    t0 = time.time()
    with torch.no_grad():
        for bidx in stage1.token_batches(d, list(range(len(d["u_off"]) - 1)), stage1.EVAL_BUDGET):
            b = stage1.make_batch(d, bidx, "index", pre, "cpu")
            nats, _, sel = stage1.forward(m, b)
            rows, cols = torch.nonzero(sel, as_tuple=True)
            bb = torch.tensor([int(d["u_off"][i]) for i in bidx])
            res[bb[rows] + cols - (len(pre) - 1)] = nats.double()
    torch.save(res, out)
    print(arm, seed, key, "mean", round(float(res.nanmean()), 6), "nan", int(res.isnan().sum()), round(time.time() - t0), "s", flush=True)
    del m
