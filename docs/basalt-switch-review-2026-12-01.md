# Basalt switch for fenrir — review request — 2026-12-01

**For Jeff to review.** Recommendation from the PimpMy3090 lane after Stage 0–2 and your PR comment.

## Decision requested

Approve (or amend) moving fenrir off the Ollama/GGUF stack onto **Basalt + `Inkling-2-Mini-NVFP4-MX8.basalt` + `--kv int8 --spec 8`**, pending:

1. Your `sm86-turbo` branch + `sm86_3090_turbo.patch` being pushed
2. A buildable Basalt on fenrir (toolchain)
3. A quick 3090 receipt on the Basalt stack (decode/prefill/TTFT + greedy parity)

## Why

- Ollama path: ~42–47 t/s decode / ~480–543 t/s prefill, silent knob-ignoring (no server-side receipts for sampler/batch state), 64k ceiling.
- Basalt path (your SM86 receipts): ~150 t/s decode (spec 8) / ~3,870 t/s 4K prefill / ~81 ms short-prompt TTFT, 2×96K INT8 KV in VRAM, bit-exact greedy parity, full server receipts.
- Stage 2 arm receipts (batch128, temp1) were speed-only signals, not promotions — consistent with this move rather than further Ollama tuning.

## Stage sequencing

- **Stage 3 (long-context ladder):** opens up ON Basalt — 2×96K INT8 slots change the ceiling. Do after the Basalt build + smoke receipt, not before.
- **Stage 4 (cold path):** stays on hold — sequenced after the 32 GB kit lands; unaffected by the Basalt switch.

## Blockers on fenrir right now

- **CUDA 13 required** by Basalt `main` (FATAL_ERROR on <13.0); fenrir has CUDA 12.4. `cuda-nvcc-13-1` is in apt but won't install: unmet deps (`cuda-crt-13-1`, `libnvptxcompiler-13-1`) + pre-existing broken `stremio` (needs `libmpv1`). Not half-fixed; needs your call on approach (fix deps / wait for sm86-turbo branch / prebuilt release).
- Basalt `main` targets sm_120 (Blackwell); SM86 handling is in your `sm86-turbo` branch — not pushed yet.
- No build attempt has produced a Basalt binary on fenrir yet.

## What I need from you

1. Push `sm86-turbo` (+ patch) and give the `.basalt` pack pointer
2. Confirm the SM86 build approach on CUDA 12.4 (or tell me to install CUDA 13)
3. Sign off on Stage 3 being re-based onto Basalt

## Current state (for reference)

- Repo: `zorroukk/inkling2-3090-tuning` @ `3e61579` (Stage 0–2 done, Jeff handoff drafted)
- PR: `lEWFkRAD/basalt#1` (handoff note, open)
- Baseline receipt: `20261201T170635Z-d863a2ab` — prefill 482 t/s, decode 41.9 t/s (warm ~42 t/s), cold 39.5s wall / 23.9s load
- No promotions; no persistent changes
