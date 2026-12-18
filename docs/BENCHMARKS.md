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
- or a different execution model (batched prefill, better GPU utilization, NPU).

Those are listed as future work in the main README. The optional `gpu` feature added in
0.2.0 provides a portable GPU backend, but on this small synthetic model it is not faster
than the CPU; see the GPU results below for why.

## Interpreting `forward_token` vs `forward_token_with_scratch`

The benchmark prints both. On this workload they are nearly identical because the forward
pass is memory-bound and the per-token allocations are small compared with the weight
streaming. The explicit `Scratch` API still matters for smaller models, long decode loops,
and latency-sensitive callers, where allocator overhead and jitter are a larger fraction
of the total time.

## GPU backend (0.2.0, optional `gpu` feature)

The GPU benchmark is opt-in; without `--gpu` the example runs exactly the CPU benchmark
described above.

```bash
cargo run --release --features gpu --example bench -- --gpu
# compare explicit settings, for example:
cargo run --release --features gpu --example bench -- --gpu --tune off
cargo run --release --features gpu --example bench -- --gpu --adapter llvmpipe --tune off
```

`--gpu` uses the same deterministic weights and 32-token decode loop, prints the selected
backend and autotune report, times one token at a time (each `forward_token` includes the
synchronous logits readback), and asserts that the GPU token sequence equals the CPU
reference sequence. Timing excludes the CPU benchmark itself.

### Development laptop results

Hardware: Intel Core i5-7200U (AVX2+FMA), Intel HD Graphics 620 (Kaby Lake GT2) with
Mesa 25.0.7 Vulkan and OpenGL/GLES, llvmpipe LLVM 19.1.7 software Vulkan. Build: release.
Commands used 32 steps and 2 rounds (llvmpipe used 4 steps because it is very slow), with
the existing `.nanochat-tune` path or an explicit temporary cache.

| Backend / autotune mode | Init + upload + tune | Time per token | Notes |
| :--- | ---: | ---: | :--- |
| CPU `forward_token_with_scratch` | — | 6.6–7.1 ms | fresh scratch reference was 6.6–6.9 ms in the same runs |
| GPU Vulkan, `cached` (cold cache) | 776 ms | 21.4 ms | benchmarks missing shapes and writes cache |
| GPU Vulkan, `cached` (warm cache) | 133 ms | 16.5 ms | all shapes loaded from cache |
| GPU Vulkan, `auto` | 852 ms | 16.1 ms | benchmarks every launch, no cache I/O |
| GPU Vulkan, `off` | 131 ms | 16.5 ms | fixed vec4/128 default, no tuning |
| GPU Vulkan llvmpipe (software), `off` | 220 ms | 170.6 ms | software rasteriser |

All GPU runs produced the same token sequence as the CPU reference. Workgroup choice
varied between runs on the integrated GPU (typically `vec4` workgroup 64 for the larger
shapes, sometimes `scalar` 64 for `512x512`/`512x2048`); this is exactly why autotuning
exists and why results are cached per adapter.

### Interpretation

On this machine the GPU backend is roughly 2.3–3.2× slower than the single-threaded CPU
backend for this synthetic model. The reasons are specific and worth stating plainly:

- The model has roughly 18.3 million `f32` weights (~70 MiB). Decode is memory-bound, and
  the integrated Intel GPU has no dedicated VRAM; it shares the same system-memory
  bandwidth with the CPU.
- Each token is encoded as a separate command buffer and waits for a logits readback
  before the next token. For a whole model this means many small dispatches and one host
  synchronization per token; the CPU loop avoids both.
- The kernels are intentionally simple per-operation shaders. There is no fused MLP or
  attention kernel, no batching/prefill, and no async pipeline overlap yet.
- `AutotuneMode::Cached` with a warm cache avoids the ~0.7 s benchmarking startup; shader
  compilation and weight upload still take ~0.13 s on this laptop.

This is not evidence that GPU inference cannot help. It is evidence that for a small
memory-bound model on an integrated GPU, moving each op to a separate compute dispatch
with a synchronous readback does not pay off. Larger models, discrete GPUs with more
compute/bandwidth, fused kernels, and batched prefill are the cases where the same
backend foundation can be expected to win. No discrete GPU or Apple/Windows hardware was
available for measurement in this release; see [BACKENDS.md](BACKENDS.md) for the tested
vs untested matrix.
