# SPDX-License-Identifier: MIT
"""Stage 0: reference point. The base model, unchanged, no training.

Measures (prototypo.md line 59, T00 eq. 1):
  - surprisal per word on the five test stories, s_w = -sum ln p(u | history)
    over the units (tokens) of the word, in nats;
  - perplexity on TinyStories validation, exp(-(1/N) sum ln p(u_i | u_<i));
  - orthonormality of the reference concepts (baseline).

Run: python stage0.py            (writes runs/<date>/)
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

# No background safetensors conversion (it downloads unpinned files and may post
# to the Hub). transformers still loads a flash-attention kernel from the Hub at
# model load; GPT-Neo's eager attention does not use it (see LICENSES.md).
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import orthonormality
from stories import STORIES, split_words, units_to_words

HERE = Path(__file__).resolve().parent

# Pinned sources (checked on huggingface.co, 2026-12-01).
MODELS = {
    "roneneldan/TinyStories-3M": {
        "revision": "cfaf26ec85ecdfc1bd7c2638104cce55cb67f894",
        "sha256": "0e4f93a86407a3f685520e48481a236c7b5e3a4f8e4fc8d1e58f3a748d97a37c"},
    "roneneldan/TinyStories-1M": {
        "revision": "77f1b168e219585646439073245fe87e56b3023e",
        "sha256": "07f9609ea882b8163ff3b23d40e2b82cb715d409631beb15c84b164f3877dae7"},
}
TOKENIZER = ("EleutherAI/gpt-neo-125M", "21def0189f5705e2521767faed922f1f15e7d7db")
DATASET = {
    "repo": "roneneldan/TinyStories",
    "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
    "file": "TinyStories-valid.txt",
    "sha256": "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"}
SEPARATOR = "<|endoftext|>"
# The training file lays stories out as "<|endoftext|>\nOnce ...". Every text is
# given the same start; the two prefix units are context and are never scored.
# (Directly after <|endoftext|> the first unit costs about 12 nats: a layout artifact.)
PREFIX_TEXT = "\n"


def prefix(tok):
    return [tok.bos_token_id] + tok(PREFIX_TEXT)["input_ids"]

# Frozen for all later stages (C00: same concept list, k and metric).
CONCEPTS = ["ball", "door", "owl", "share", "rain"]

# The 15-field sheet (Καιρός Ο5γ.md 877-878) for this run.
PROTOCOL = {
    "Υπόθεση": "Καμία υπόθεση μηχανισμού. Το στάδιο 0 δίνει τις τιμές με τις οποίες θα συγκριθούν τα επόμενα στάδια.",
    "Πρόβλημα": "Χωρίς σημείο αναφοράς με παγωμένες συμβάσεις (μονάδα, N, λέξεις, έννοιες) καμία μεταγενέστερη διαφορά δεν αποδίδεται σε μηχανισμό.",
    "Ελάχιστη υλοποίηση": "Το μοντέλο βάσης χωρίς αλλαγές και χωρίς εκπαίδευση· μία εκτέλεση του stage0.py.",
    "Σημείο αναφοράς": "Η ίδια η μέτρηση είναι το σημείο αναφοράς.",
    "Δεδομένα/φορτίο": "Τα πέντε παραμύθια ελέγχου χωρίς χρόνο (το [παύση] αφαιρείται και σημειώνεται η επόμενη λέξη) και το TinyStories-valid.txt.",
    "Μεταβλητές": "Καμία. Σταθερά: μοντέλο και αναθεώρηση, κωδικοποιητής λεκτικών μονάδων, συμφραζόμενα, σπόρος.",
    "Μετρήσεις": "Έκπληξη ανά λέξη (nat), perplexity ανά λεκτική μονάδα με το N της, ορθοκανονικότητα των εννοιών αναφοράς στα διανύσματα ενσωμάτωσης. Το σφάλμα χρόνου δεν έχει τιμή.",
    "Αναμενόμενο": "Χωρίς προεγγεγραμμένη πρόβλεψη. Ενδεικτικά: υψηλότερη έκπληξη στο «Grandma!», χαμηλότερη στις επαναλήψεις του The Red Ball.",
    "Επιτυχία": "Η εκτέλεση ολοκληρώνεται, τα αθροίσματα ελέγχου ταιριάζουν και δεύτερη εκτέλεση δίνει τις ίδιες τιμές. Δεν υπάρχει κατώφλι τιμής.",
    "Διάψευση": "Αν δύο εκτελέσεις με ίδιες ρυθμίσεις δώσουν διαφορετικές τιμές πέρα από το αριθμητικό σφάλμα, το σημείο αναφοράς δεν είναι χρήσιμο ως συγκριτής.",
    "Αφαίρεση": "Δεν εφαρμόζεται· δεν υπάρχει μηχανισμός.",
    "Κόστος": "Μετρημένος χρόνος εκτέλεσης στο πεδίο wall_seconds.",
    "Κατάσταση": "Μέτρηση σε ένα μοντέλο, ένα μηχάνημα, μία εκτέλεση.",
    "Παρενέργειες": "Καμία στο μοντέλο. Οι συμβάσεις που παγώνουν εδώ δεσμεύουν τα επόμενα στάδια.",
    "Τι δεν αγγίζει": "Χρόνο ως θέση, κεφαλή χρόνου, ρολόγια, κύκλο ενσωμάτωσης, μετατόπιση εννοιών, φασματική μετατόπιση, τροχιά Ι.",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(repo, name, revision, expected, repo_type="model"):
    path = hf_hub_download(repo, name, revision=revision, repo_type=repo_type)
    got = sha256(path)
    if got != expected:
        sys.exit(f"sha256 mismatch for {repo}/{name}: {got} != {expected}")
    return path


@torch.no_grad()
def unit_surprisals(model, ids, mask):
    """Returns B x (T-1) surprisal of ids[:, 1:] in nats."""
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    return -torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1).double()


def story_rows(model, tok, device):
    rows = []
    for key, title, body in STORIES:
        text, spans, flags = split_words(body)
        enc = tok(text, return_offsets_mapping=True)
        pre = prefix(tok)
        ids = torch.tensor([pre + enc["input_ids"]], device=device)
        s = unit_surprisals(model, ids, torch.ones_like(ids))[0].tolist()[len(pre) - 1:]
        owner = units_to_words(enc["offset_mapping"], spans)
        for w, (a, b) in enumerate(spans):
            mine = [s[i] for i, o in enumerate(owner) if o == w]
            assert mine, (key, w)
            rows.append({"story": key, "word_index": w, "word": text[a:b],
                         "n_units": len(mine), "surprisal_nats": math.fsum(mine),
                         "after_pause": int(flags[w])})
    return rows


def validation(model, tok, device, path, context, batch_size, limit):
    stories = [s.strip() for s in Path(path).read_text(encoding="utf-8").split(SEPARATOR)]
    stories = [s for s in stories[1:] if s]  # segment 0 starts mid-story in the file
    if limit:
        stories = stories[:limit]
    pre = prefix(tok)
    skip = len(pre) - 1  # prefix units after the first are targets we do not score
    encoded = [pre + ids for ids in tok(stories)["input_ids"]]
    truncated = sum(len(e) > context for e in encoded)
    # longest first: every later batch reuses the first allocation (shortest-first
    # made the CUDA allocator cache grow until the driver ran out of memory)
    encoded = sorted((e[:context] for e in encoded), key=len, reverse=True)
    total, n = 0.0, 0
    for i in range(0, len(encoded), batch_size):
        batch = encoded[i:i + batch_size]
        width = len(batch[0])
        ids = torch.tensor([e + [tok.bos_token_id] * (width - len(e)) for e in batch], device=device)
        mask = torch.tensor([[1] * len(e) + [0] * (width - len(e)) for e in batch], device=device)
        s = unit_surprisals(model, ids, mask)
        keep = mask[:, 1:].clone()  # multiply, do not index: padded positions count as zero
        keep[:, :skip] = 0
        total += (s * keep).sum().item()
        n += int(keep.sum())
    return {"stories": len(stories), "stories_truncated": truncated, "N_units": n,
            "nats_per_unit": total / n, "perplexity": math.exp(total / n)}


def concept_matrix(model, tok):
    """Columns: token-embedding vector of " <word>" (lower case, leading space).
    A concept with several units is the mean of its unit vectors."""
    wte = model.get_input_embeddings().weight.detach().double().cpu()
    cols, units = [], {}
    for c in CONCEPTS:
        ids = tok(" " + c)["input_ids"]
        units[c] = {"ids": ids, "units": tok.convert_ids_to_tokens(ids)}
        cols.append(wte[ids].mean(0))
    return torch.stack(cols, 1), units


def environment(device):
    def run(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return None
    return {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "transformers": transformers.__version__, "platform": platform.platform(),
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "nvidia_driver": run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "git_commit": run("git", "-C", str(HERE), "rev-parse", "HEAD"),
        "git_uncommitted": run("git", "-C", str(HERE), "status", "--porcelain", "--", "."),
        "source_sha256": {f.name: sha256(f) for f in sorted(HERE.glob("*.py"))},
        "deviation": "Το Τ ορίζει αφιερωμένο μηχάνημα με Ubuntu Server 26.04 (Linux 7.0)· "
                     "η εκτέλεση έγινε σε WSL2 πάνω σε Windows, με πυρήνα και GPU όπως στα πεδία platform και gpu.",
    }


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="roneneldan/TinyStories-3M", choices=list(MODELS))
    p.add_argument("--date", default=datetime.date.today().isoformat())
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="validation stories; 0 = all")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)  # nothing is sampled; set and recorded all the same
    pin = MODELS[a.model]
    fetch(a.model, "pytorch_model.bin", pin["revision"], pin["sha256"])
    valid_path = fetch(DATASET["repo"], DATASET["file"], DATASET["revision"], DATASET["sha256"], "dataset")
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=pin["revision"], use_safetensors=False).to(a.device).eval()

    words = story_rows(model, tok, a.device)
    val = validation(model, tok, a.device, valid_path, a.context, a.batch_size, a.limit)
    K, concept_units = concept_matrix(model, tok)
    ortho = orthonormality(K, CONCEPTS)

    tag = a.model.split("/")[-1]
    out = HERE / "runs" / a.date
    (out / "stage0").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(exist_ok=True)
    common = {"stage": 0, "control": "none", "model": a.model, "seed": a.seed}
    write_csv(out / "stage0" / f"surprisal_words_{tag}.csv", [{**common, **r} for r in words])

    def mean(rows):
        return math.fsum(r["surprisal_nats"] for r in rows) / len(rows) if rows else ""
    summary = [
        {"metric": "validation_perplexity", "value": val["perplexity"], "unit": "per unit", "n": val["N_units"]},
        {"metric": "validation_nats_per_unit", "value": val["nats_per_unit"], "unit": "nat", "n": val["N_units"]},
        {"metric": "timing_error", "value": "", "unit": "s", "n": 0},  # no time head yet: no value
        {"metric": "word_surprisal_mean:all", "value": mean(words), "unit": "nat", "n": len(words)},
        {"metric": "word_surprisal_mean:after_pause", "value": mean([r for r in words if r["after_pause"]]),
         "unit": "nat", "n": sum(r["after_pause"] for r in words)},
    ]
    for key, _, _ in STORIES:
        rows = [r for r in words if r["story"] == key]
        summary.append({"metric": f"word_surprisal_mean:{key}", "value": mean(rows), "unit": "nat", "n": len(rows)})
    write_csv(out / "stage0" / f"summary_{tag}.csv", [{**common, **r} for r in summary])

    ortho_path = out / "metrics" / "orthonormality.json"
    doc = json.loads(ortho_path.read_text(encoding="utf-8")) if ortho_path.exists() else {}
    doc.setdefault(a.model, {}).setdefault("stage0", {})["token_embedding"] = {
        "column": "row of the input token-embedding matrix (wte, raw scale; tied to the output head) for the unit ' <concept>' (lower case, leading space); mean over units if several",
        "units": concept_units, "vectors": {c: K[:, j].tolist() for j, c in enumerate(CONCEPTS)},
        **ortho}
    ortho_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    params = sum(p.numel() for p in model.parameters())
    emb = model.get_input_embeddings().weight.numel() + model.transformer.wpe.weight.numel()
    record = {
        "id": f"{a.date}/stage0/{tag}", "article": "T00 (v0, στάδιο 0)", "protocol": PROTOCOL,
        "model": {"id": a.model, **pin, "parameters_total": params,
                  "parameters_without_embeddings": params - emb,
                  "nominal": "«περίπου 2,5 εκατ.» στα έγγραφα· οι αριθμοί εδώ είναι μετρημένοι",
                  "position_encoding": "learned absolute (GPT-Neo wpe)"},
        "tokenizer": {"id": TOKENIZER[0], "revision": TOKENIZER[1]},
        "data": DATASET,
        "conventions": {
            "log": "natural (nat)", "prefix": "<|endoftext|> και αλλαγή γραμμής πριν από κάθε κείμενο, όπως στο αρχείο εκπαίδευσης· δεν βαθμολογούνται",
            "word": "ό,τι χωρίζεται με κενό· η στίξη μένει στη λέξη της",
            "word_surprisal": "άθροισμα πάνω στις λεκτικές μονάδες της λέξης",
            "pause": "αφαιρείται από την είσοδο· after_pause=1 στην επόμενη λέξη",
            "story_input": "μόνο το σώμα, χωρίς τίτλο",
            "validation": f"κάθε ιστορία χωριστά, πρόθεμα 2 μονάδων + έως {a.context - 2} μονάδες· το πρώτο τμήμα του "
                          "αρχείου (κομμένη ιστορία) παραλείπεται· το τέλος ιστορίας δεν προβλέπεται",
            "context": a.context, "limit": a.limit, "dtype": "μοντέλο και log-softmax σε float32· αθροίσματα σε float64"},
        "results": {"validation": val, "orthonormality_total_error": ortho["total_error"]},
        "seed": a.seed, "environment": environment(a.device), "wall_seconds": round(time.time() - t0, 1),
    }
    (out / "stage0" / f"record_{tag}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record["results"], indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
