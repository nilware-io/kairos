# SPDX-License-Identifier: MIT
# Stage 4 audit: writes audit/interp/u_*.pt (per-unit nats, seed 0) used by interp2_bins2.py. Copied from ~/.cache/kairos/stage4/audit/interp/units.py
# Interpretation audit (exploratory): per-unit valid nats on CPU for one checkpoint.
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import torch
import stage0, stage1, stage1b, stage4
torch.set_num_threads(20)
arm, seed, silkey = sys.argv[1], int(sys.argv[2]), sys.argv[3]
out = stage4.CACHE / "audit" / "interp" / f"u_{arm}_{seed}_{silkey}.pt"
tok = stage1.tokenizer(); pre = stage0.prefix(tok)
f = torch.load(stage4.CACHE / "valid_feat.pt")
d = dict(stage1b.load("valid"))
d["feat"] = torch.stack([f["b"], f["dur"], f[silkey]], 1)
m = stage4.Feat(stage1.base_model(), stage4.CHANNELS[arm])
m.load_state_dict(torch.load(stage4.CACHE / f"ckpt_{arm}_seed{seed}.pt", map_location="cpu")); m.eval()
U = int(d["u_off"][-1]); res = torch.full((U,), float("nan"), dtype=torch.float64)
t0 = time.time()
with torch.no_grad():
    for bidx in stage1.token_batches(d, list(range(len(d["u_off"]) - 1)), stage1.EVAL_BUDGET):
        b = stage1.make_batch(d, bidx, "index", pre, "cpu")
        nats, _, sel = stage1.forward(m, b)
        rows, cols = torch.nonzero(sel, as_tuple=True)
        base = torch.tensor([int(d["u_off"][i]) for i in bidx])
        res[base[rows] + cols - (len(pre) - 1)] = nats.double()
torch.save(res, out)
print(arm, seed, silkey, "mean", float(res.nanmean()), "N", int((~res.isnan()).sum()), round(time.time() - t0), "s", flush=True)
