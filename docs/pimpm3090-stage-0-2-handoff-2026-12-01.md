# Handoff to Jeff — PimpMy3090 Stage 0–2 — 2026-12-01

Hi Jeff —

Stage 0–2 are done on fenrir. Here is the baseline receipt, the quality gate design, and the Stage 2 arm receipts. Nothing promoted, no persistent changes.

## Stage 0 — baseline receipt (artifact pinned)

- Alias `inkling2-mini-64k` ← `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf`
- SHA256: `36e99f1f56ca33cb356f19d7e3822938f65af1cde978ad13170238928d4c955f` (Ollama blob byte-identical, 16,525,559,776 bytes)
- Source: `huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF` (AtomicChat abliteration of Thinking Machines Lab Inkling 2 Mini, Apache-2.0)
- **Gap:** conversion chain not documented (local file, no recorded toolchain). Please advise or confirm.
- Baseline run `20261201T161024Z-e4666a10`: median prefill **543.4 t/s**, median decode **46.8 t/s**; post-run GPU 36 °C / 244 W / 22.7 GiB VRAM. Env snapshot: GPU idle 26 °C, RAM 7.4 GiB available, swap ~empty, NVMe 27 °C, no other GPU job.

## Stage 1 — quality gate design (pre-Stage-2 gate)

- Known-answer tasks, verified exact correctness (strict format separate from semantic)
- Rotated problems (seeds/variants) — no memorization of one toy set
- ~30% held-out blind split, never seen by any tuning arm
- Repetition as first-class metric (3/4-gram); any regression = no promotion
- Throughput and quality never merged into one "better"
- Receipt completeness: done_reason=stop, full receipt, server-side knob proof per arm
- Toy dry-run (10/10 stop+semantic) is NOT a quality verdict — gate design needs your review before Stage 2 verdicts count.

## Stage 2 — arm receipts (run_id 20261201T162524Z-211da9ef)

| Arm | Prefill | Decode |
|---|---|---|
| baseline (pos 0) | 510.2 t/s | 44.4 t/s |
| batch128 | 501.7 t/s | 50.5 t/s |
| baseline (pos 2) | 529.2 t/s | 47.2 t/s |
| temp1 (temp 1.0) | 603.6 t/s | 53.4 t/s |

- batch128: prefill ~−2% (noise), decode +3–6% — tradeoff, not a clean win.
- temp1: +7–18% prefill, +11–15% decode — speed-only signal, not a quality promotion.
- **Knob-receipt gap:** `/api/ps` shows the model loaded (ctx 65536, digest bb9ed79b2d5c) but does not echo per-request sampler/batch state. Arms are receipt-complete on timing/tokens; knob-landing is unverified server-side. Needs a harness extension (or your gate tooling) for the server-side proof.

## Stage 4 note

Cold-path numbers stay Stage 4, sequenced after the 32 GB kit lands — current 33.5 s / 287 s figures describe the current ceiling, not the upgraded machine.

## Pending from Jeff

1. Conversion chain / provenance confirmation for the GGUF (or your preferred pinning)
2. Ampere/SM86 receipts from the Basalt side
3. RSI FP-Solve tooling/scripts (Track A)
4. `batch_identity.py` + `inkling2_prompt_parity` (or equivalent gates)
5. RSI-v5/v7 merged weights or equivalent artefact
6. Ampere-vs-Blackwell caveats

Modesty (lEWFkRAD/modesty) is logged as a reference lane — same family as Basalt TIR v2, not fenrir-relevant for now.

Awaiting your review of the gate design and the pending artifacts.

— Nicholas's fenrir / PimpMy3090
