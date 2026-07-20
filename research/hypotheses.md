# SQUEEZE hypothesis portfolio — autoresearch/jul19 (RTX 3050, 5-min budget)

Hardware context that shapes everything: the 3050 delivers roughly 20-40x fewer
FLOPs than the H100 this code was tuned on, and eager mode (no torch.compile on
Windows) means Python/kernel-launch overhead is a first-class cost. The baseline
config (depth 8, dim 512, ~50M params) was tuned for ~500M tokens/run; here we
expect ~5-15M tokens/run. The model is therefore likely oversized and the
schedules (muon momentum ramp over 300 steps, warmdown tuned for ~950 steps)
mis-fitted to the actual step count.

## Ranked portfolio (priority = expected gain x P(valid) x info gain / cost)

- H1 [conservative refinement] DEVICE_BATCH_SIZE 32->64, grad_accum 2->1.
  Same TOTAL_BATCH_SIZE=32768, identical optimization semantics, half the
  Python-loop iterations per optimizer step, and eval runs 640 instead of 1280
  chunks. Mechanism: throughput -> more steps in the fixed 300s. Risk: VRAM
  (activations x2) — model is small, should fit in 8GB. Cost: 1 line.
- H2 [architectural] Right-size the model: DEPTH 8->6 (dim 384, 3 heads) or
  8->4. Mechanism: at ~10M tokens, a ~50M-param model is far off the
  compute-optimal frontier; smaller model = faster steps AND more
  tokens/param. High expected gain, cheap.
- H3 [simplification] Remove or shrink value embeddings (4 x 4.2M params of
  Adam-updated embeddings on a 512-dim model). Mechanism: cuts parameter/
  optimizer memory traffic and step time; VE benefit was measured in
  long-horizon H100 runs, may not survive the 20x smaller budget.
- H4 [schedule fit] Muon momentum ramp step/300 -> step/100; possibly
  WARMDOWN_RATIO tune. Mechanism: ramp was tuned for ~950-step runs; if we
  only get ~200-400 steps, momentum spends most of training below its target.
- H5 [optimizer exploration] TOTAL_BATCH_SIZE 32768->16384 (accum 1 at B=32).
  Mechanism: in the short-horizon regime, more optimizer updates at smaller
  batch usually beats fewer updates at larger batch (critical batch size is
  small early in training). May need MATRIX_LR adjustment.
- H6 [high-novelty, later] Depth-dependent LR / per-layer schedule; logit
  softcap tuning; window pattern is dead code under SDPA (SDPA path ignores
  window_size — flops estimate also miscounts; pure-simplification candidate).

Execution order: baseline -> H1 -> H2 (depth sweep) -> H5 -> H3 -> H4, re-ranking
after each result.

## Re-rank after observing baseline throughput (step ~77)

Measured: ~978 ms/step at B=32 accum=2, 33.5K tok/s ≈ 40-45% of 3050 bf16 peak.
We are COMPUTE-bound, not Python-bound. Consequences:
- H1 (B=64) expected throughput gain small; still cheap and halves eval chunks.
- H2 (smaller model) promoted to top: fewer FLOPs/token converts directly into
  more optimizer steps AND more tokens. Run depth sweep early: 6, 4.
- H3 (drop VEs) gains both step time and memory traffic — try soon after H2.
- Projected run shape: ~300 steps, ~10M tokens, momentum ramp (step/300)
  consumes the whole run -> H4 stays relevant.
