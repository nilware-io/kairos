# SPDX-License-Identifier: MIT
# Stage 3 leak audit (exploratory, not pre-registered). Run from kairos/ after stage3_probe.py.
import os; os.makedirs(str(__import__('stage1b').CACHE / 'audit'), exist_ok=True)
import os, sys, torch, time
os.environ["CUDA_VISIBLE_DEVICES"]=""
import stage0, stage1, stage1b, stage3
torch.set_num_threads(int(os.environ.get("NT","8")))
arm, seed, data, variant = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
out=f"{__import__('stage1b').CACHE}/audit/nats_{arm}_{seed}_{data}_{variant}.pt"
tok=stage1.tokenizer(); pre=stage0.prefix(tok)
d=dict(stage1b.load(data))
tau=d["tau"].clone()
if variant=="round":
    tau=torch.round(tau*100-0.25)/100
elif variant=="half":   # put every onset on the 10ms grid plus nothing; same as round
    pass
d["tau"]=tau
model,pa=stage3.build(arm)
model.load_state_dict(torch.load(stage1b.CACHE/f"ckpt_s3_{arm}_seed{seed}.pt",map_location="cpu"))
model.eval()
U=int(d["u_off"][-1]); res=torch.full((U,),float("nan"),dtype=torch.float64)
t0=time.time()
with torch.no_grad():
    for bidx in stage1.token_batches(d, list(range(len(d["u_off"])-1)), stage1.EVAL_BUDGET):
        b=stage1.make_batch(d,bidx,pa,pre,"cpu")
        nats,_,sel=stage1.forward(model,b)
        rows,cols=torch.nonzero(sel,as_tuple=True)
        base=torch.tensor([int(d["u_off"][i]) for i in bidx])
        uidx=base[rows]+cols-(len(pre)-1)
        res[uidx]=nats.double()
torch.save(res,out); print(arm,seed,data,variant,"mean",float(res.nanmean()),"nan",int(res.isnan().sum()),round(time.time()-t0),"s")
