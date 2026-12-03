<!-- SPDX-License-Identifier: MIT -->
# Υ6Φ design v2 (approved 3/12/2026)

Status: APPROVED by Στεφ, 3/12/2026 05:23 («ναι, τόνους στα φωνήματα. Όλα τα άλλα όπως προτείνεις εσύ»): D1–D12 as proposed, D2 = keep stress. Nothing has run yet; the prereg comes after data preparation and probes. It replaces `yphi-2026-12-02.md` where they differ.

How it was made:
- Three research reports (TTS survey, local data inventory, architecture) were merged into a v1 draft.
- Three critics reviewed v1 (leakage and causality; feasibility, cost and licences; scientific design). They found 7 blockers. This v2 applies their fixes. The raw reports are kept in the session scratchpad and are not part of the repo.
- Numbers marked *measured* come from CPU probes on local data. Everything else is an estimate.

Στεφ's decisions it implements (see «ΚΑΙΡΟΣ Ο5δ.md», sections Η and Κ):
- phonemes, one per unit, own vocabulary, trained from scratch;
- 384 × 10 (~18M parameters); hierarchical model later (Υ6Φ(δ));
- τ/δ/γ in every layer, decided by the model; at the output they are the timing of the predicted phoneme;
- first WITH timing, then the same WITHOUT;
- staged output γ → phoneme (given the true γ) → δ, plus a variant V that predicts everything from the past;
- synthetic durations from a high-quality TTS; part of LibriSpeech in training; control sets always held out;
- no punctuation in the model input; punctuation only outside the model (TTS input, strata of the null).

---

## 1. Questions

1. **Time is core.** Does a model that sees and predicts timing (V, past only) predict phonemes better than the same model without timing?
2. **Silence beyond punctuation, on real phonemes.** Does the Υ4Σ result survive with real phoneme units, real durations, and no punctuation in the input?
3. **Which pathway carries time** (stream injection, attention rotation, output heads)?

## 2. Hypotheses, one confirmatory test each

All confirmatory tests are on Control A (real LibriSpeech dev+test, held out; §4.4). House rule, as in Υ4Σ: mean d > 0, mean d > 2σ, d > 0 in every seed.

| # | Hypothesis | Confirmatory test | Falsified if |
|---|---|---|---|
| H1 | Time is core | **V vs WITHOUT**, phone nats per word, with ≥ 2 Phase-1 base seeds per family. Reported also "beyond the last-duration channel" (δ_i replaced by its phone × word-position mean at eval). | F1: house rule fails. F2 (harm): V worse than WITHOUT under the house rule (the Υ5Τ C3 pattern). |
| H2 | Silence carries information beyond punctuation class **and beyond durations** | **P1_info** = strat-trained model scored on real γ − real model (cross-eval, as the Υ4Σ audit), joint-block shuffle (§7), slice "all" | F3: P1_info fails the house rule. Its ratio R_info = P1_info / P0_info is reported against Υ4Σ's 0.058–0.076, no threshold. |
| H4 | Gradual training helps (Στεφ, 3/12 05:38) | **V-curriculum vs V**, phone nats per word on Control A, same seeds, both evaluated with nothing revealed | F5: house rule fails (no gain from the curriculum). Exploratory with 1 base seed; becomes confirmatory only if a 2nd base seed is added before its Phase 2. |
| H5 | A "womb" curriculum (time first, coarse sounds, then fine phonemes) helps (Στεφ, 3/12 05:41) | **V-womb vs V**, phone nats per word on Control A, same seeds, both evaluated as pure V | F6: house rule fails. Exploratory with 1 base seed, like H4. V-womb vs V-curriculum is descriptive. |
| H3 | The attention rotation is used when it has a job | Training-time **rotation-only** arm (no stream injection) vs WITHOUT-timing, plus eval ablations on the full model | F4: rotation-only ≤ WITHOUT (rotation cannot carry time even alone). Eval rotation-off < 2σ in the full model is recorded as "inert when injection exists" (replication of Υ5Τ). |
| — | Descriptive | main vs WITHOUT (leaky: main sees the true γ of the unit it predicts); main − V; γ-NLL vs a punctuation oracle; |Δτ| per layer; probes | — |

Power and validity gates (§8) can void a test; void is not support.

**Expected ranges (estimates).** Υ4Σ info-only: T0s_info ≈ 0.0075 nat/word, P0_info ≈ 0.099. Real durations already announce most pauses (*measured*: last-phone duration predicts "pause at next boundary" with AUC 0.876), so P0 here will be smaller than Υ4Σ's. Expect P1_info ≈ 0.002–0.01 nat/word. H1 for V: the last duration alone gives 0.07–0.08 nat/phone of phone information (*measured*, partly an aligner artefact), so the "beyond the last-duration channel" number is the honest one.

## 3. Lessons from Υ5Τ, built in

| Lesson | Response |
|---|---|
| τ without a target became a reading clock | Per-layer τ̃ is a zero-init residual around real time; the output heads give timing a target. |
| Injection must be zero-neutral | φ(z) = [z/4, sin(ω_k z), cos(ω_k z) − 1], φ(0) = 0, no constant column. **δ is centred** first (z(δ) − μ per phone × position, fitted on training data), because δ is never 0. |
| Rotation stayed inert | Layers ≥ 6 of the main model rotate queries with the true next onset t_{i+1} (causal there), so the rotation has the same information as the stream. Plus a training-time rotation-only arm (H3). |
| Power-check everything | §8. |
| Each pathway measured separately | §9 ablations; both "off" and "mean" versions. |

## 4. Data

### 4.1 Sources (local unless marked)

| Source | Role | Size (*measured* unless marked) |
|---|---|---|
| TinyStories-train | Synthetic timing, Phase 1 | 2.12M stories, 374M words, ≈ 1.17B phones (estimate). 250k-story pool ≈ 140M phones. |
| LibriSpeech phone alignments, Zenodo 2619474 (Lugosch 2019, CC BY 4.0, zip size matches) | Real timings | Train 960.9 h, 33.3M phones; dev+test 21.25 h, 742k phones |
| LibriSpeech-PC | Punctuation for strata and oracle only | as Υ4Σ |
| LibriSpeech CHAPTERS/BOOKS/SPEAKERS.TXT (openslr SLR12, free) | Book-disjointness check | to fetch (`raw-metadata.tar.gz`, 33 MB, if it holds them) |

### 4.2 TTS: Kokoro-82M v1.0, duration predictor only

- Apache-2.0, HF rev `f3ff3571791e39611d31c381e3a41a3af07b4987`. The only high-quality permissive model found that gives deterministic per-token durations without the vocoder. Rejected: StyleTTS2 (weights without a clear licence), Piper (no durations exposed), MeloTTS/FastSpeech2 (lower quality), F5/XTTS/Parler etc. (no per-phone durations; some non-commercial).
- *Measured* on CPU: 25 ms frames; ≈ 1,100 tokens/s per 8-thread worker on short sentences; commas 25–75 ms; pauses are contextual; phrase-final lengthening present.
- **Install:** separate Python 3.12 venv, `pip install kokoro --no-deps` and only the needed packages, `KModel` only. A plain install pulls GPL packages (espeakng-loader, phonemizer-fork); allowed in the PoC but not needed, since we feed phonemes.
- **Chunking (critic blocker):** Kokoro takes ≤ 510 tokens; stories average ≈ 850. A deterministic chunker cuts only at sentence ends, packing whole sentences. The γ at a chunk boundary gets its own rule and its own class ("chunk-final"); it is excluded from synthetic diagnostics. Test T10: moving cut points by ±1 sentence, report the duration drift.
- **G2P:** MFA-derived lexicon covers ≈ 98% of TinyStories tokens; out-of-lexicon types (a few thousand) once through g2p_en (Apache-2.0); frequent nursery words checked by hand.
- **Voices:** all 28 English voices, speed jitter 0.9–1.1 (between-voice variation; durations are deterministic per voice).
- **Calibration of γ (no audio, no MFA):** Kokoro's pauses inside a chunk are 2–5× shorter than LibriSpeech's. (1) Threshold word-boundary spaces so P(γ > 0) matches the LibriSpeech **training pool** rate; sub-threshold time is *dropped*, not added to δ (adding it would write a fake pause cue into δ). (2) Monotone quantile map of positive gaps, per punctuation class, to the **training-pool** distribution. Keeps Kokoro's contextual ranking. Nothing is fitted on Control A.
- **Look-ahead check before prereg:** Kokoro's encoder is bidirectional, so its δ and γ depend on future words. Run the same "δ_i predicts p_{i+1}" measure on Kokoro output and on real speech; if synthetic ≫ real, add noise to synthetic δ and say that Phase 1 learns a channel Phase 2 must unlearn.
- Pipeline B (Kokoro audio + MFA re-alignment) is dropped from the main path; optional ≈ 2 h sanity check only.

### 4.3 LibriSpeech split

| Set | Content | Use |
|---|---|---|
| **Control A** | dev+test, the 10,423 PC-matched utterances of Υ4Σ | Confirmatory tests only. No tuning, no early stopping. Probes fit on dev half, scored on test half. |
| **Control B** | ≈ 100 h of train-other-500, speaker- and book-disjoint | Tuning, PC3 seed noise, real-data liveness, planted signal, PC4 |
| **Training pool** | the rest of train, minus every chapter whose book is in Control A or B | Phase 2 |
| Synthetic held-out | TinyStories-valid | synthetic diagnostics only |

- Book check first (never done in Υ4Σ). Removals only from training, so Control A stays the Υ4Σ set. Secondary: P1 on the book-disjoint part of Control A.
- `spn` (spoken noise / OOV) becomes its own unit with its duration; never counted as silence.
- Inter-utterance γ is constructed (trailing + leading silence); flagged, and excluded from γ-marginal statistics.
- Note: the MFA acoustic model was trained on data including ≈ 21 h of LibriSpeech dev/test; only relevant if the optional MFA check runs.

### 4.4 Storage

numpy memmap shards: phone uint8, δ and γ in frames (uint8 / uint16), offsets int64. ≈ 5 GB for full TinyStories. Built under `heavy`. Disk check before the TTS run.

## 5. Model

- **Units:** ARPAbet phones with stress (69), each in word-initial and word-internal form (138), plus `spn`, `<pad>`, `<bos_syn>`, `<bos_real>`, `<eos>`. No punctuation, space or newline units. (Stress kept: open decision D2.)
- **Timing per unit:** onset t_i, duration d_i, silence before γ_i = t_i − (t_{i−1} + d_{i−1}); "now" e_i = t_i + d_i.
- **Trunk:** 384 × 10, 6 heads × 64. Per layer l: τ̃^l = e_i + 0.1 s · w_τ^l·LN(h), z̃δ^l, z̃γ^l as zero-init residuals; injection h += W_δ φ(z̃δ − μ) + W_γ φ(z̃γ), W zero-init. Attention: 24 pairs per head index-RoPE, 8 pairs time-RoPE (periods 0.05–50 s). SDPA with rotary applied before the call (T5 checks it against eager).
- **Main (staged) outputs:** p(γ_{i+1} | ≤i) · p(p_{i+1} | ≤i, γ_{i+1}) · p(δ_{i+1} | ≤i, γ, p).
  - γ head on layer 5; layers 1–5 never see γ_{i+1}.
  - Layers 6–10 get the true γ_{i+1} by zero-init injection, and use t_{i+1} as query time.
  - Phone head tied to the embedding; δ head gets the teacher-forced p_{i+1}.
  - Zeroed at `<eos>`, pads and packed-document boundaries.
- **V (predict everything):** no late injection; γ, phone and δ heads all read layer 10, past only.
- **V-curriculum** (Στεφ's idea, 3/12 05:36; approved 05:38): the V architecture plus the late-injection path of main, carrying the true next-unit γ_{i+1} AND δ_{i+1} (zero-init U_γ, U_δ, layers 6–10), each revealed per position with a probability that is annealed during training. Schedule (pre-registered): Phase 1 first 30% of steps: γ and δ revealed (p = 1); the model predicts the phone given both. Next 30%: p_δ ramps linearly 1 → 0 while γ stays revealed (the main setting: phone, then δ, knowing only γ). Next 30%: p_γ ramps 1 → 0. Last 10% of Phase 1 and all of Phase 2: nothing revealed (pure V). Heads: γ, phone and δ heads on LN(h^10) as in V; a revealed quantity is not scored at that position (its nats are excluded from the loss, not counted as 0). Smooth ramps, not steps, to limit dependence on the revealed duration (which carries much phone information). Evaluated with nothing revealed for H4; also evaluated with γ revealed and with γ+δ revealed (descriptive: how much each variable tells, on the same weights).
- **V-womb** (approved by Στεφ 3/12 05:41; modelled on hearing in the womb, where low frequencies pass: rhythm, melody, durations, pauses, but not clear phoneme identity; phoneme categories settle at 6–12 months): the V architecture with a **factored phone output** p(phone) = p(class) · p(phone | class), so phone nats = class nats + within-class nats exactly (same total distribution as V's softmax). Classes (12 × 2 word positions + spn): vowel with stress 0/1/2, stop, fricative, affricate, nasal, liquid (L, R), glide (W, Y), HH, ER-vowels kept with vowels by stress. Input embedding of a unit = E_class[class] + g · E_fine[phone], where g ∈ {0,1} per position.
  - Phase 1, first 30% of steps ("womb"): g = 0 everywhere (only coarse class identity, full τ/δ/γ); loss = γ + class + δ nats (within-class phone loss off).
  - Next 30%: g revealed per position with probability ramping 0 → 1; within-class loss on, weighted by the same ramp.
  - Remaining 40% and all of Phase 2: g = 1, full loss: pure V.
  - Nothing about the next unit is ever revealed (no late injection). Evaluated as pure V.
- **WITHOUT:** same trunk, no timing inputs, but **keeps γ/δ heads** (timing predicted from phones), and the 8 time pairs get pseudo-time i · 80 ms, so it does not lose positional resolution.
- **τ at the output:** no separate τ head, because τ_{i+1} = e_i + γ_{i+1} exactly; a τ head would count γ twice (D7).
- **Likelihoods:** γ = P(0) + (1 − P(0)) × discretised mixture of 4 log-normals, support from 30 ms on real data (MFA minimum) and 25 ms on synthetic; δ likewise. Interval-censored on each source's grid. Loss = γ + phone + δ nats, weights 1.

## 6. Training

- **Phase 1** (per family, TinyStories-synthetic only): main, V, WITHOUT, ROTONLY, V-curriculum (1 base seed), V-womb (1 base seed). **2 base seeds** for V and WITHOUT (H1 needs base variance), 1 for main.
- **Phase 2** (per arm × seed): the arm's version of the LibriSpeech training pool (real / shuffled / strat) + 20% synthetic replay, identical across arms, 3 passes. The real-arm Phase-2 model is the "TinyStories + LibriSpeech" model Στεφ asked for.
- AdamW (0.9, 0.95), peak LR 1e-3, 1k warmup, cosine to 1e-4, bf16, 65,536 phones per batch.

## 7. The Υ4Σ test without punctuation input

- **Primary null: joint-block shuffle.** Within each stratum (previous word's punctuation class × utterance change; 16 strata, as Υ4Σ), move the block (γ_w, duration residual of the last phone of word w−1, duration residual of the first phone of w) together. Durations are rebuilt from the phone mean plus the moved residual. Reason: real durations announce pauses, so a γ-only shuffle creates contradictions a model pays for even under the null.
- Secondary: γ-only shuffle (as in Υ4Σ), and a δ-shuffled arm (within phone × word position) to separate silence from lengthening.
- **Measures:** P0 = shuffled − real, P1 = strat − real; each split by cross-eval into info (shuffled-trained model scored on real γ − real) and damage. Phone nats per word only; γ and δ nats excluded (their targets differ between arms).
- Same RNG string rule as Υ4Σ. Re-score Υ4Σ on the common subset, because Υ4Σ used Holger word alignments and GPT-2 segments.

## 8. Tests and gates

**CPU tests (`test_upsilon6phi.py`):**
- T1 identity at init (injections add 0, τ̃ = e).
- T2 causality by autograd Jacobian, with the corrected block spec: γ-head_k does not depend on γ_m for k < m; phone/δ heads_k not on γ_m for k < m − 1; layers ≤ 5 at k not on γ_m for k < m; δ-head_k not on p_m for k < m − 1; nothing at k depends on δ_m for k < m. Run on the training attention path.
- T3 padding and batch invariance; T4 no attention or injection across `<eos>`; T5 SDPA = eager; T6 shuffle invariants (multisets per stratum, WITHOUT nats identical across arms); T7 likelihood sums to 1; T8 shared parameters equal at init; T9 Kokoro merge keeps total time; T10 chunk-cut drift.

**Gates:**

| Gate | When | Pass | On fail |
|---|---|---|---|
| PC6 throughput | before anything big | 200-step training probe, 2,000-story Kokoro probe at real chunk length, CPU worker layout | sets D8 (corpus size). If MFU < 15%: 250k pool. |
| PC1 liveness | after Phase 1 | shuffling γ costs ≥ 0.02 nat/word on **Control B** (real), not only on synthetic | stop |
| PC2 planted signal | Phase 2, real data | signal of size ≈ expected P1_info planted in the training pool, recovered under the house rule with ≥ 2 seeds | test void |
| PC2′ negative control | Phase 2, real data | strat vs strat′ (two independent stratified shuffles): |P1| < 2σ | test void |
| PC3 seed noise | first 2 real-arm seeds | 2σ ≤ 0.002 nat/word (≈ Υ4Σ's) | 5 seeds (pre-registered) |
| PC4 TTS realism | after calibration, on Control B text | P(γ > 0) within ±0.04 of training rate; Spearman(TTS pause, real pause) ≥ 0.4 | smaller story set, more noise on δ |
| Step-0 gate | init | strat − real = 0 | bug |

## 9. Descriptive measures

γ-NLL vs marginal, punctuation oracle and V; δ-NLL vs a per-phone baseline; per-layer probes (future-γ probes only on layers ≤ 5 and on V); pathway ablations global and per layer (injection off/mean, rotation off, pseudo-time, residuals off, head pathway); |Δτ| per layer (descriptive only; no target, so not a hypothesis); all results per source and on the book-disjoint slice.

## 10. Cost (estimates)

The only in-repo throughput is Υ5Τ: ≈ 4.4% MFU (small batches, padding, no compile). At that rate one full-TinyStories epoch is ≈ 11 h per base; at 25% MFU ≈ 2 h. PC6 decides.

| Item | Low | High |
|---|---|---|
| Phase 1: main 1 + V 2 + WITHOUT 2 + rotation-only family 1 = 6 bases | 6 GPU-h (250k pool / good MFU) | 30 GPU-h |
| Phase 2: ≈ 30 runs (3 families × 3 arms × 3 seeds, rotation-only, PC2, PC2′, δ-shuffled) | 5 GPU-h | 30 GPU-h |
| V-curriculum: 1 Phase-1 base + 3 Phase-2 real-arm seeds | 2 GPU-h | 10 GPU-h |
| V-womb: 1 Phase-1 base + 3 Phase-2 real-arm seeds | 2 GPU-h | 10 GPU-h |
| Evals, ablations, probes | 1 | 3 |
| Kokoro | ≈ 12 h CPU (250k pool) | ≈ 100 h CPU (full TinyStories) |
| **GPU total** | **≈ 12 GPU-h** | **≈ 60 GPU-h** |

Nothing is paid. RTX 5070 Ti 16 GB, 72 logical CPUs (36 physical), 27 GB RAM. Every RAM-heavy step under `heavy`; the Kokoro run holds it for its whole duration.

## 11. Main risks

1. Synthetic pauses are unrealistic or carry look-ahead → confirmatory claims are real-data only; PC4 and the look-ahead check.
2. Real durations make silence redundant → joint-block null; δ-shuffled arm; that is itself a finding.
3. Rotation stays inert again → H3 rotation-only arm tells "cannot" from "not needed".
4. Compute larger than hoped → PC6 gate, 250k pool fallback.
5. Base-seed luck in H1 → 2 base seeds; claims conditional on them.

## 12. Licences to add before use

Kokoro-82M (Apache-2.0; training data "a few hundred hours", undisclosed, may include LibriTTS → unknown overlap with Control A speakers, recorded); kokoro pip package and its venv (separate inventory); misaki lexicon data (Apache-2.0); g2p_en (Apache-2.0) and the nltk data it downloads; Zenodo 2619474 (CC BY 4.0); LibriSpeech metadata (CC BY 4.0); TinyStories row extended to the full train set; LibriTTS-R (CC BY 4.0, in cache, not used by Υ6Φ).

## 13. Open decisions for Στεφ

| # | Decision | Proposal |
|---|---|---|
| D1 | Which comparison decides "time is core" | V vs WITHOUT. The staged main model sees the true silence of the unit it predicts, so "main beats WITHOUT" is guaranteed and is only descriptive. The staged model still runs first, as decided. |
| D2 | Stress in the phone set | keep (69 × 2) |
| D3 | TTS | Kokoro-82M, duration predictor only, calibrated to the LibriSpeech training pool, no audio |
| D4 | LibriSpeech in training | Phase 1 TinyStories only; Phase 2 per arm with LibriSpeech + 20% replay |
| D5 | Null for "beyond punctuation" | joint block (γ + boundary durations); γ-only as secondary |
| D6 | δ-shuffled arm | yes, pre-registered |
| D7 | τ at the output | through γ (τ = now + γ), no separate head |
| D8 | Corpus size | after PC6: full TinyStories if cheap, else the 250k pool |
| D9 | Control B | ≈ 100 h of train-other-500 |
| D10 | Seeds | 3 per arm (5 if PC3 fails); 2 base seeds for V and WITHOUT |
| D11 | Rotation-only training arm | yes |
| D12 | Fetch LibriSpeech metadata for the book check | yes, before the prereg (free, ≈ 33 MB) |
| D13 | Gradual training (Στεφ, 3/12 05:36) | **Approved 05:38:** V-curriculum family as above, compared with V (H4); the approved H1 (V vs WITHOUT) is unchanged |
| D14 | "Womb" curriculum (session proposal after Στεφ's question, 3/12 05:39) | **Approved 05:41:** V-womb family as above, compared with V (H5) |

## 14. Order of work (after Στεφ's OK)

1. Licences and metadata; book check; freeze Control A, B and training lists.
2. G2P, Kokoro venv, chunker; PC6 probes; look-ahead check.
3. γ calibration; PC4.
4. TTS run on the corpus chosen in D8; pack.
5. CPU tests T1–T10.
6. Prereg commit (with review).
7. Phase 1, PC1; Phase 2 with PC2, PC2′, PC3; measures; NOTE, review, PR.
