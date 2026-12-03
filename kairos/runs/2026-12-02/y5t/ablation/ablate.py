# SPDX-License-Identifier: MIT
"""Υ5Τ exploratory ablation (not pre-registered): validation nats on the first N valid sequences, CPU, with tau=0 / delta=0 in all layers or tau=0 per layer. Values are differences from normal (+ = worse)."""
import sys, json, time, torch
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import stage0, stage1, stage_y5t as y
torch.set_num_threads(8)
tok = stage1.tokenizer(); pre = stage0.prefix(tok); dv = stage1.load("valid")
N = int(sys.argv[1]); runs = sys.argv[2:]
out = {}
for r in runs:
    arm, s, perlayer = r.split(":")[0], int(r.split(":")[1]), r.endswith(":L")
    m = y.build(arm, s); m.load_state_dict(torch.load(y.CACHE/"runs"/f"ckpt_{arm}_seed{s}.pt", map_location="cpu")); m.eval()
    res = {}
    def nats():
        with torch.no_grad(): return y.valid_nats(m, dv, pre, "cpu", n=N)[0]
    t0 = time.time()
    res["normal"] = nats()
    m.tau_hook = lambda l, t: torch.zeros_like(t); res["tau0_all"] = nats(); m.tau_hook = None
    orig = [lt.read for lt in m.time]
    for lt, o in zip(m.time, orig):
        lt.read = (lambda o: lambda h, mk: (o(h, mk)[0], torch.zeros_like(o(h, mk)[1])))(o)
    res["delta0_all"] = nats()
    m.tau_hook = lambda l, t: torch.zeros_like(t); res["tau0_delta0_all"] = nats(); m.tau_hook = None
    for lt, o in zip(m.time, orig): lt.read = o
    if perlayer:
        for L in range(8):
            m.tau_hook = (lambda L: lambda l, t: torch.zeros_like(t) if l == L else t)(L); res[f"tau0_L{L}"] = nats()
        m.tau_hook = None
    res = {k: (v - res["normal"] if k != "normal" else v) for k, v in res.items()}
    out[r] = res
    print(r, round(time.time() - t0), json.dumps({k: round(v, 5) for k, v in res.items()}), flush=True)
json.dump(out, open(f"runs/2026-12-02/y5t/ablation/abl_{N}.json", "w"), indent=1)
