# SPDX-License-Identifier: MIT
"""Υ7Α Stage 0 (α): the cortex cell (upsilon7alpha_floios) on SHD, target >= 88% test.

SHD (Spiking Heidelberg Digits, Cramer et al. 2020, Zenke lab, CC BY 4.0):
700 input units, 20 classes (spoken digits 0-9, English and German).
Files in ~/.cache/kairos/upsilon7alpha/shd (outside git); sha256 in the track note.

Validation (Στεφ 5/12 15:12, default `--val speakers`): speakers held out of
training. The 10 speakers of the training file are ranked by
sha256("20261205:upsilon7alpha:shd-val-speakers:<speaker id>") and the first
N_VAL_SPEAKERS = 2 are the validation set (all their utterances); the other 8
speakers train. Two, because the test file has two speakers absent from the
training file; ranking by hash, not a numpy Generator, so the split does not
depend on the numpy version. The earlier validation (`--val random`, seed 0 of
the first run) was 10% of the training file stratified by (speaker, label),
RNG string `20261205:upsilon7alpha:shd-val`: same speakers as training. Model selection
(best epoch) uses validation only; `train` scores the test file once, for the
selected checkpoint, after training ends (its per-epoch value is never read).
Grid-transfer comparisons (`plegma`) run on the validation split by default;
`--split test` gives descriptive test numbers that must not drive choices.
History (5/12): the first run scored the test file seven times in all (4 ms,
then 1 ms and the 4/2/1 ms grid in two cell versions) and the two transfer
changes of upsilon7alpha_floios were added after those test scores; the
validation re-run and the account are in the track note shd.md.

Spikes are binned on the cortex grid (dt_ms, default 4 ms = the Υ7Α nerve
grid); bin counts are the input. All time constants are in ms.

Run (GPU, under heavy):
  heavy python upsilon7alpha_shd.py train --out DIR [--epochs 60] [--dt-ms 4] [--seed 0] [--val speakers]
  heavy python upsilon7alpha_shd.py plegma --run DIR [--split val|test]
        # same checkpoint on 4/2/1 ms grids, three cell variants (see VARIANTS)
  python upsilon7alpha_shd.py smoke                     # 2 tiny batches, CPU
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import upsilon7alpha_floios as FL
from upsilon7alpha_koxleias import rng_for

SHD_DIR = Path.home() / ".cache/kairos/upsilon7alpha/shd"
SHA256 = {  # measured on download, 5/12/2026
    "shd_train.h5.gz": "e95bdc00c03c36537ff587d85d14efeee14a01b3846e14a70defc7e8a14e387c",
    "shd_test.h5.gz": "bfd3d30d08a1eab1e9549f1b7f08d36044f38efa260f32241bafdf6e42bd2326",
    "shd_train.h5": "2bddb4bd46732f09982b7d1631b7c29c19853c73d3d240e3eb32bba909bdd6c1",
    "shd_test.h5": "47d8621a092cb483bea9448a93c0a3375a6726d370045090c2f7a77f70f95df3",
}
N_IN, N_CLASSES = 700, 20
# Grid-transfer variants of the cortex cell (upsilon7alpha_floios.set_transfer);
# all three are identical on the 4 ms training grid.
VARIANTS = {"ms_only": dict(event_scale=False, refractory_ms=0.0),
            "event_scaled": dict(event_scale=True, refractory_ms=0.0),
            "event_scaled_refractory_4ms": dict(event_scale=True, refractory_ms=FL.REFRACTORY_MS)}
VAL_SEED = "20261205:upsilon7alpha:shd-val"
VAL_SPEAKERS_SEED = "20261205:upsilon7alpha:shd-val-speakers"
N_VAL_SPEAKERS = 2
MAX_T_S = 1.4


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(split: str, dt_ms: float, check: bool = True):
    """Returns (events, labels, speakers, T): events[i] = (bins int32, units int16)."""
    import h5py
    p = SHD_DIR / f"shd_{split}.h5"
    if not p.exists():
        with gzip.open(SHD_DIR / f"shd_{split}.h5.gz") as fi, open(p, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    if check and sha256_file(p) != SHA256[p.name]:
        raise RuntimeError(f"sha256 mismatch: {p}")
    T = int(math.ceil(MAX_T_S * 1000 / dt_ms))
    with h5py.File(p, "r") as f:
        times, units = f["spikes"]["times"][:], f["spikes"]["units"][:]
        labels = f["labels"][:].astype(np.int64)
        speakers = f["extra"]["speaker"][:].astype(np.int64)
    ev = []
    for t, u in zip(times, units):
        b = np.floor(t * 1000.0 / dt_ms).astype(np.int32)
        keep = b < T
        ev.append((b[keep], u[keep].astype(np.int16)))
    return ev, labels, speakers, T


def val_split(labels: np.ndarray, speakers: np.ndarray, frac: float = 0.1):
    rng = rng_for(VAL_SEED)
    val = []
    for key in sorted(set(zip(speakers.tolist(), labels.tolist()))):
        idx = np.flatnonzero((speakers == key[0]) & (labels == key[1]))
        k = int(round(frac * len(idx)))
        val.extend(rng.permutation(idx)[:k].tolist())
    val = np.array(sorted(val))
    tr = np.setdiff1d(np.arange(len(labels)), val)
    return tr, val


def val_speakers(speakers: np.ndarray, n: int = N_VAL_SPEAKERS, seed: str = VAL_SPEAKERS_SEED) -> list:
    """The n speakers ranked first by sha256(seed:speaker id); independent of order and numpy."""
    spk = sorted(set(int(x) for x in np.asarray(speakers).tolist()))
    return sorted(sorted(spk, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())[:n])


def val_split_speakers(labels: np.ndarray, speakers: np.ndarray, n: int = N_VAL_SPEAKERS):
    """(train idx, val idx, val speakers): every utterance of the held-out speakers is validation."""
    vs = val_speakers(speakers, n)
    m = np.isin(speakers, vs)
    return np.flatnonzero(~m), np.flatnonzero(m), vs


def split_for(kind: str, labels: np.ndarray, speakers: np.ndarray):
    if kind == "speakers":
        return val_split_speakers(labels, speakers)
    if kind == "random":
        return (*val_split(labels, speakers), None)
    raise ValueError(kind)


def densify(ev, idx, T, device):
    x = torch.zeros(len(idx), T, N_IN, device=device)
    bi, ti, ui = [], [], []
    for k, i in enumerate(idx):
        b, u = ev[i]
        bi.append(np.full(len(b), k, np.int64)); ti.append(b); ui.append(u)
    bi = torch.from_numpy(np.concatenate(bi)).to(device)
    ti = torch.from_numpy(np.concatenate(ti).astype(np.int64)).to(device)
    ui = torch.from_numpy(np.concatenate(ui).astype(np.int64)).to(device)
    x.index_put_((bi, ti, ui), torch.ones_like(bi, dtype=x.dtype), accumulate=True)
    return x


def class_logprob(y: torch.Tensor) -> torch.Tensor:
    """log of the time-averaged softmax of the readout (B, T, C) -> (B, C)."""
    return torch.logsumexp(F.log_softmax(y, -1), 1) - math.log(y.shape[1])


@torch.no_grad()
def evaluate(model, ev, labels, idx, T, dt_ms, device, bs=256):
    model.eval()
    correct, loss, n = 0, 0.0, 0
    rates = None
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        x = densify(ev, b, T, device)
        y, spikes = model(x, dt_ms)
        lp = class_logprob(y)
        tgt = torch.from_numpy(labels[b]).to(device)
        loss += F.nll_loss(lp, tgt, reduction="sum").item()
        correct += (lp.argmax(1) == tgt).sum().item()
        r = torch.stack([sp.mean() for sp in spikes]) * (1000.0 / dt_ms)  # mean rate per layer, Hz
        rates = r * len(b) if rates is None else rates + r * len(b)
        n += len(b)
    return correct / n, loss / n, (rates / n).tolist()


def periods_summary(model, dt_ms):
    out = []
    for l in model.layers:
        p = l.neuron_params()
        per = FL.resonance_periods_ms(p["tau_u_ms"], p["tau_w_ms"], p["a"], dt_ms)
        fin = per[np.isfinite(per)]
        viol = sum(FL.nyquist_forbidden(x) is not None for x in fin)
        out.append({"oscillating_frac": float(len(fin) / len(per)),
                    "period_ms_pct_0_50_100": np.percentile(fin, [0, 50, 100]).tolist() if len(fin) else None,
                    "nyquist_violations": int(viol),
                    "tau_u_ms_median": float(np.median(p["tau_u_ms"])),
                    "tau_w_ms_median": float(np.median(p["tau_w_ms"])),
                    "a_median": float(np.median(p["a"])), "b_median": float(np.median(p["b"]))})
    return out


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ev, labels, speakers, T = load("train", args.dt_ms)
    tr, va, vspk = split_for(args.val, labels, speakers)
    model = FL.Floios(N_IN, N_CLASSES, tuple(args.widths), dropout=args.dropout, seed=args.seed).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * (len(tr) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    rng = rng_for(f"20261205:upsilon7alpha:shd-order:{args.seed}")
    record = {"args": vars(args), "device": str(device), "n_params": n_params, "T_steps": T,
              "n_train": len(tr), "n_val": len(va), "val_kind": args.val, "val_speakers": vspk,
              "train_speakers": sorted(set(speakers[tr].tolist())), "init_resampled": [l.n_resampled for l in model.layers],
              "init_periods": periods_summary(model, args.dt_ms), "curve": []}
    fwd = lambda x: model(x, args.dt_ms)[0]
    if device.type == "cuda" and not args.no_graph:
        # CUDA graph of forward+backward (fixed batch size: the last partial
        # batch of each epoch is dropped; the order changes every epoch).
        model.train()
        x0 = densify(ev, tr[:args.bs], T, device)
        fwd = torch.cuda.make_graphed_callables(FL.GraphedForward(model, args.dt_ms), (x0,))
        opt.zero_grad(set_to_none=True)
    best = (-1.0, -1)
    for ep in range(args.epochs):
        model.train()
        te = time.time()
        perm = rng.permutation(tr)
        tl, tc, tn = 0.0, 0, 0
        for s in range(0, len(perm) - args.bs + 1, args.bs):
            b = perm[s:s + args.bs]
            x = densify(ev, b, T, device)
            if args.shift:  # channel-shift augmentation (cochlear place jitter), train only
                k = int(rng.integers(-args.shift, args.shift + 1))
                x = torch.roll(x, k, 2)
            y = fwd(x)
            lp = class_logprob(y)
            tgt = torch.from_numpy(labels[b]).to(device)
            loss = F.nll_loss(lp, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            model.clamp_()
            tl += loss.item() * len(b); tc += (lp.argmax(1) == tgt).sum().item(); tn += len(b)
        va_acc, va_loss, rates = evaluate(model, ev, labels, va, T, args.dt_ms, device)
        row = {"epoch": ep + 1, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": va_loss,
               "val_acc": va_acc, "rates_hz": rates, "epoch_s": time.time() - te}
        record["curve"].append(row)
        if va_acc > best[0]:
            best = (va_acc, ep + 1)
            torch.save(model.state_dict(), out / "best.pt")
        print(json.dumps(row), flush=True)
        (out / "record.json").write_text(json.dumps(record, indent=1))
    # test: once, for the best-validation checkpoint
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    ev_te, lab_te, spk_te, T_te = load("test", args.dt_ms)
    assert T_te == T
    te_idx = np.arange(len(lab_te))
    te_acc, te_loss, te_rates = evaluate(model, ev_te, lab_te, te_idx, T, args.dt_ms, device)
    per_spk = {}
    model.eval()
    for sp in np.unique(spk_te):
        idx = np.flatnonzero(spk_te == sp)
        per_spk[int(sp)] = evaluate(model, ev_te, lab_te, idx, T, args.dt_ms, device)[0]
    record.update({"best_epoch": best[1], "best_val_acc": best[0], "test_acc": te_acc, "test_loss": te_loss,
                   "test_rates_hz": te_rates, "test_acc_per_speaker": per_spk,
                   "test_speakers_unseen_in_train": sorted(set(spk_te.tolist()) - set(speakers[tr].tolist())),
                   "test_acc_unseen_speakers": evaluate(model, ev_te, lab_te, np.flatnonzero(
                       ~np.isin(spk_te, speakers[tr])), T, args.dt_ms, device)[0],
                   "test_acc_seen_speakers": evaluate(model, ev_te, lab_te, np.flatnonzero(
                       np.isin(spk_te, speakers[tr])), T, args.dt_ms, device)[0],
                   "final_periods": periods_summary(model, args.dt_ms),
                   "final_periods_1ms": periods_summary(model, 1.0),
                   "wall_s": time.time() - t0,
                   "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                   "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None})
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: record[k] for k in ("best_epoch", "best_val_acc", "test_acc", "wall_s", "n_params")}))


def plegma(args):
    """The trained checkpoint (4 ms) evaluated on other grids without
    retraining, for each cell variant in args.variants. Validation split by
    default; with --split test the numbers are descriptive only.
    Writes record["plegma_<split>"][variant][dt]."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.run)
    rec = json.loads((run / "record.json").read_text())
    a = rec["args"]
    model = FL.Floios(N_IN, N_CLASSES, tuple(a["widths"]), dropout=a["dropout"], seed=a["seed"]).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    out = {v: {} for v in args.variants}
    for dt in args.dts:
        if args.split == "val":
            ev, lab, spk, T = load("train", dt)
            idx = split_for(a.get("val", "random"), lab, spk)[1]
        else:
            ev, lab, _, T = load("test", dt)
            idx = np.arange(len(lab))
        for v in args.variants:
            model.set_transfer(**VARIANTS[v])
            acc, loss, rates = evaluate(model, ev, lab, idx, T, dt, device, bs=128 if dt >= 2 else 64)
            out[v][f"{dt:g}"] = {"acc": acc, "n": int(len(idx)), "rates_hz": rates}
            print(args.split, v, dt, json.dumps(out[v][f"{dt:g}"]), flush=True)
        del ev
    model.set_transfer()
    rec[f"plegma_{args.split}"] = out
    (run / "record.json").write_text(json.dumps(rec, indent=1))


def smoke(args):
    ev, labels, speakers, T = load("test", 4.0, check=False)
    model = FL.Floios(N_IN, N_CLASSES, (32, 32))
    idx = np.arange(8)
    x = densify(ev, idx, T, "cpu")
    y, sp = model(x, 4.0)
    lp = class_logprob(y)
    loss = F.nll_loss(lp, torch.from_numpy(labels[idx]))
    loss.backward()
    print("smoke ok", tuple(x.shape), tuple(y.shape), loss.item())


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--bs", type=int, default=128)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--dt-ms", type=float, default=4.0)
    t.add_argument("--widths", type=int, nargs="+", default=[512, 512])
    t.add_argument("--dropout", type=float, default=0.15)
    t.add_argument("--shift", type=int, default=0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--val", choices=("speakers", "random"), default="speakers",
                   help="validation = held-out speakers (default, Στεφ 15:12) or 10%% random (first run)")
    t.add_argument("--cpu", action="store_true")
    t.add_argument("--no-graph", action="store_true")
    g = sub.add_parser("plegma")
    g.add_argument("--run", required=True)
    g.add_argument("--dts", type=float, nargs="+", default=[4.0, 2.0, 1.0])
    g.add_argument("--split", choices=("val", "test"), default="val")
    g.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    sub.add_parser("smoke")
    a = ap.parse_args(argv)
    {"train": train, "plegma": plegma, "smoke": smoke}[a.cmd](a)


if __name__ == "__main__":
    main()
