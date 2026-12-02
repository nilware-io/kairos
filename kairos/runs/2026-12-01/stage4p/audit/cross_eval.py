# SPDX-License-Identifier: MIT
# Stage 4Σ audit (exploratory, after the runs, no training): per-unit valid nats of trained
# checkpoints evaluated on the *other* silence input (real <-> own shuffle).
# Run: heavy /home/skmp/projects/kairos/kairos/.venv/bin/python runs/2026-12-01/stage4p/audit/cross_eval.py
# Writes ~/.cache/kairos/stage4p/audit/x_{arm}_seed{s}_on_{data}.pt
import sys, time
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import torch
import stage0, stage1, stage3, stage3_probe, stage4p
OUT = stage4p.CACHE / "audit"; OUT.mkdir(exist_ok=True)
dev = "cuda"
tok = stage1.tokenizer(); pre = stage0.prefix(tok)
JOBS = []
for s in range(3):
    JOBS += [("punct_next", s, "valid_punct"),                       # sanity: must equal nats final
             ("punct_next_strat", s, "valid_punct"),                 # strat model on real silences
             ("punct_next", s, f"valid_punct_strat_s{s}"),           # real model on strat silences
             ("punct_next_shuffled", s, "valid_punct"),
             ("nopunct_next_shuffled", s, "valid_nopunct"),
             ("nopunct_next_strat", s, "valid_nopunct")]
cache = {}
for arm, s, dname in JOBS:
    out = OUT / f"x_{arm}_seed{s}_on_{dname}.pt"
    if out.exists():
        continue
    d = cache.setdefault(dname, stage4p.load(dname))
    m, pa = stage3.build("next")
    m.load_state_dict(torch.load(stage4p.CACHE / f"ckpt_{arm}_seed{s}.pt", map_location="cpu"))
    m = m.to(dev)
    t0 = time.time()
    with torch.no_grad():
        r = stage3_probe.unit_nats(m, d, pa, pre, dev)
    torch.save(r.float(), out)
    print(arm, s, dname, f"mean {float(r.nanmean()):.6f}", f"{time.time()-t0:.0f}s", flush=True)
    del m; torch.cuda.empty_cache()
