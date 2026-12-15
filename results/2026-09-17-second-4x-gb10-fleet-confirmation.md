# A second 4×GB10 fleet confirms the recipe: patch re-derived at `e47aa780b`, pool 1,992,707 at gmu 0.83, needle PASS at 993,435 with graphs (2026-09-17)

> Reported by **@koldfrontier** in [issue #1](https://github.com/ZackO2o/DeepSeek-V4.1-Flash-4x-GB10-1M-Full-Recipe/issues/1), 2026-09-17.
> Everything below is **their fleet's measurement, transcribed from the issue as published** — we did not re-run it. It is recorded here because it is (a) an independent whole-file patch audit against a pinned tree, exactly the record `patches/README.md` asks for, (b) a second fleet's point on the KV-pool curve, and (c) a needle PASS at 993,435 prompt tokens **with graphs on** — in @ZackO2o's words in the same thread, "the highest verified 1M-adjacent datapoint anyone has published for this model, as far as I know."

## The fleet and the launch

| | |
|---|---|
| Nodes | **4 × GB10 (GX10)** — a second fleet, independent of the one in the main README |
| Stack | tonyd2wild `boot-10` patch set, vLLM `dsv41-feat @ e47aa780b`, `sparkring` switchless NCCL |
| Launch delta | `--long-prefill-token-threshold 2048`, carried over from their own serving profile |
| Config | `gmu 0.83`, `--max-model-len 1048576`, `--max-num-batched-tokens 8192`, DSpark k=5, `FULL_AND_PIECEWISE` with exact capture sizes, vision + tools on, thinking off, node-local Engram rows |

Their own comparability disclosure, quoted: the carried-over `--long-prefill-token-threshold 2048` "makes our TTFTs slower by design and not comparable to yours — pass/fail, pool and step time are." Read every TTFT below with that caveat.

## The patch audit (the part `patches/README.md` asks for)

`patches/README.md` says whole-file patches belong to a tree and must be re-derived on a different pin. @koldfrontier did exactly that: `gpu_worker_cachefix.py` (1,543 lines) diffed against `vllm/v1/worker/gpu_worker.py` at **`e47aa780b`** (1,517 lines) is **exactly the four hunks and nothing else** —

1. the `DSV41_SKIP_GRAPH_MEMORY_PROFILE` gate,
2. `warmup_kernels` moved before capture (unconditional, not env-gated),
3. the matching removal of the post-capture V2 warmup,
4. the `DSV41_CLEAR_STATE_AFTER_CAPTURE` block.

Their conclusion: "Anyone on that pin can mount it as-is."

## Boot gates

| Gate | Their reading |
|---|---|
| Model load per rank | **81.58 GiB** |
| Graph capture | one capture pass, **1.78 GiB** |
| Cleanup log | `DSV41 startup cache cleanup complete: 54 KV tensors; graph buffers retained` — on all four ranks |
| KV pool (1M, gmu 0.83) | **1,992,707 tokens = 1.90× a 1M request** (the main README's own range at 0.83–0.84 is 1,484,371 … 1,870,320) |
| KV pool (300K / 0.80 boots) | **1.11–1.35 M** where the main README's boot at the same setting was 648,717 |

Their reading of the offset: "the whole curve sits higher on this fleet — host state at init, as you say." A second fleet, consistently offset rather than noisy — further evidence for the main README's claim that the pool is not a pure function of the flag.

## Needle, exact match, depth 0.5, graphs ON

| prompt tokens | TTFT (s) | prefill tok/s | result |
|---|---:|---:|---|
| 298,172 | 222.6 | 1,340 | PASS |
| 596,196 | 522.4 | 1,141 | PASS |
| 993,435 | 1,032.7 | 962 | PASS |

Their 600K-with-graphs row (1,141 tok/s) matches the main README's 600K graphs measurement (1,125.9). The main README's 993,435 row was **eager** (799.1 tok/s); this one passed **with graphs** — a configuration the main table did not publish at that depth. TTFTs carry the threshold caveat from above.

## Decode unchanged at 1M

| Measurement | Their reading |
|---|---|
| `idletest.py`, counting | **62.4–63.6 ms/step** (5.85 tok/step, 93.0 tok/s) |
| `idletest.py`, code | **67–70 ms** |
| bench C1 per stream | **55.2** (coding 76.4, math 69.8, counting ceiling 87.6) |
| bench C6 aggregate | **143.8** |
| same fleet, two 300K boots: C1 | 55.2 / 57.2 |
| same fleet, two 300K boots: C6 aggregate | 146.9 / 151.9 |

Their conclusion: "Six-stream aggregate is inside the run-to-run band, so on this fleet 1M costs nothing in decode, only pool headroom (1.9× vs 3.7–4.5× at 300K)."

## `MemAvailable` on the head after a full 1M request

**10.3 GiB** (12.0 GiB right after boot; 14.5 GiB under the 300K profile). In the issue thread @ZackO2o records that this "matches ours closely enough that I now treat that number as a property of the 1M profile rather than of a fleet" — note the contrast with the 2-node lane ([`2026-09-17-two-node-exl3-lane.md`](2026-09-17-two-node-exl3-lane.md)), where the same quantity reads ~0: a watchdog threshold is fleet-specific, but a 4-node fleet landing on 10.3 GiB is itself a useful calibration point.

## What this note does not claim

* It does not re-verify anything on our hardware — the numbers are @koldfrontier's, transcribed verbatim from issue #1.
* It does not claim their TTFTs are comparable to the main README's — the launch carried `--long-prefill-token-threshold 2048`, stated by the reporter.
* It does not claim pool numbers transfer as values: two fleets sit consistently offset, which supports "host state at init decides it," not a portable pool target.
