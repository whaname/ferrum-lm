# Benchmarks

The benchmark is intentionally small and self-contained. It is meant to answer one
question: did the decode-loop changes actually make this engine faster on a normal CPU?

It is not a leaderboard, and it is not a substitute for measuring a real model on your own
machine.

## Workload

`examples/bench.rs` builds deterministic pseudo-random weights and runs 32 greedy decode
steps, twice, with a fresh KV cache for each round. The configuration is:

| Parameter | Value |
| :--- | ---: |
| `vocab_size` | 1024 |
| `dim` | 512 |
| `hidden_dim` | 2048 |
| `n_layers` | 6 |
| `n_heads` | 8 |
| `n_kv_heads` | 4 |
| `head_dim` | 64 |
| `max_seq_len` | 128 |

The weights are generated from a fixed seed, so the same command produces the same tokens
on every run. The benchmark prints the last token sequence so a regression in the math is
visible even if the timing looks fine.

## How to run it

```bash
cargo run --release --example bench
```

For a before/after comparison, check out the original revision in a separate worktree and
run the same command there. Do not compare numbers from different machines or different
build profiles.

## Results

Measured on an Intel Core i5-7200U (2 cores / 4 threads, AVX2 and FMA available), single
threaded, with the workload above.

The first set of runs, with the laptop relatively cool:

| Version | Time per token | Observed range |
| :--- | ---: | ---: |
| Original scalar implementation | ~28.3 ms | 25.0–36.9 ms |
| This fork | ~6.1 ms | 5.9–6.4 ms |

That is roughly a **4.6× improvement** in the cleanest comparison.

Repeating the same command later, after the CPU had warmed up, gave a wider spread:
roughly 30–53 ms/token for the original implementation and 6.6–9.3 ms/token for this fork.
The ratio in those runs was closer to **3.4–4×**. This is a laptop with two cores and no
special cooling, so thermal throttling is expected; it is also why the benchmark should
be run before and after a change on the same machine, rather than compared against numbers
from a different day.

The exact numbers will vary with CPU generation, memory speed, and thermal state. The
important part is the relative change on the same machine and the same workload.

## Why the speedup is not larger

The benchmark model has about 18.3 million `f32` weights, or roughly 70 MiB. A single
token reads all of them, and the model is much larger than the CPU cache. At ~6 ms per
token the loop is already streaming around 12 GB/s, which is close to what this laptop's
single-threaded memory path can sustain.

In other words, the SIMD kernel removed the compute bottleneck and exposed the memory
bandwidth limit. Further gains would need one of:

- fewer bytes per weight (quantisation),
- more memory-level parallelism (a persistent thread pool),
- or a different execution model (batched prefill, GPU, NPU).

Those are listed as future work in the main README.

## Interpreting `forward_token` vs `forward_token_with_scratch`

The benchmark prints both. On this workload they are nearly identical because the forward
pass is memory-bound and the per-token allocations are small compared with the weight
streaming. The explicit `Scratch` API still matters for smaller models, long decode loops,
and latency-sensitive callers, where allocator overhead and jitter are a larger fraction
of the total time.
