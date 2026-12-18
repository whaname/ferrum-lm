# Decode-loop optimizations

This fork keeps the original goal of the project: a small, readable implementation of
the nanochat architecture whose default build is still dependency-free. The changes here
are concentrated in the token-by-token decode path, where a few obvious costs dominated
the profile.

The short version:

- the default CPU matrix-vector multiply is SIMD-accelerated on x86_64, using only `std`;
- the forward pass can reuse its scratch buffers instead of allocating every token;
- attention no longer allocates a score vector for every head;
- RoPE no longer recomputes the same sine and cosine values for every head;
- the optional `gpu` feature (off by default) runs the same math on GPU compute shaders
  through `wgpu`, with runtime kernel autotuning;
- the existing public API still works.

The rest of this document explains what changed and why. GPU details have their own
document in [BACKENDS.md](BACKENDS.md).

## Where the time goes

For a decoder-only transformer, almost all of the work in a single-token forward pass is
matrix-vector multiplication. In the benchmark configuration
(`dim=512`, `hidden_dim=2048`, `n_layers=6`) one token touches roughly 18 million weights,
or about 70 MiB of `f32` data. At that size the weights do not fit in the CPU cache, so
the loop is ultimately limited by how quickly the machine can stream them from memory.

That matters when interpreting the benchmark: the original scalar kernel was leaving a
lot of memory bandwidth unused, but no amount of arithmetic tuning can make the loop
faster than the memory system allows. The changes below try to get close to that limit
without making the code difficult to follow.

## 1. AVX2/FMA matrix-vector multiply

`matmul` still has the same signature:

```rust
pub fn matmul(out: &mut [f32], x: &[f32], w: &[f32], rows: usize, cols: usize)
```

On x86_64 it checks for AVX2 and FMA at runtime and dispatches to a hand-written kernel
when both are available. Other targets, and x86_64 machines without those features, use a
portable scalar loop that the compiler can auto-vectorise.

The SIMD kernel processes four output rows at a time. Each loaded chunk of `x` is reused
for all four rows, which reduces load-port pressure and gives the CPU eight independent
FMA chains to schedule. The last few rows, and any columns that do not divide evenly into
16, fall back to a scalar tail.

There is one safety detail worth calling out: `matmul` validates the output, input, and
weight buffer lengths before entering the unsafe kernel. The scalar implementation would
have panicked on a short buffer; the SIMD path must not read past the end of one.

## 2. Reusable scratch buffers

`forward_token` used to allocate several small vectors on every call: the embedding
output, the normalized input, queries, attention output, the MLP hidden state, and the
logits. Those allocations are not huge, but they add up in a decode loop and they make
the hot path noisier than it needs to be.

The new `Scratch` type owns all of those buffers, and `forward_token_with_scratch` takes a
mutable reference to it:

```rust
let mut scratch = Scratch::new(&cfg);
for pos in 0..max_new_tokens {
    token = forward_token_with_scratch(token, pos, &cfg, &weights, &mut cache, &mut scratch);
}
```

`forward_token` is still available as a convenience wrapper. It creates a `Scratch` for
you, so existing callers do not need to change. For a real decode loop, prefer the
explicit version.

## 3. Reusing the GQA score buffer

The original `gqa_attention` allocated `vec![0.0; pos + 1]` inside the head loop. That is
one allocation per head per layer per token, and the buffers are all the same size.

`gqa_attention_with_scores` accepts a caller-provided buffer and reuses it across heads
and layers. `gqa_attention` keeps its original signature and allocates a buffer once per
call, so the public API remains compatible.

## 4. Hoisting RoPE trigonometry

For a given position and feature pair, the rotation angle is the same for every head. The
original implementation computed `powf`, `sin`, and `cos` inside the head loop, which
repeated the same work `n_heads` times.

The loop order is now reversed: the code computes the angle once per feature pair and
applies it to every head. The arithmetic for each individual element is unchanged.

## 5. In-place RMSNorm for embeddings

The embedding lookup used to copy the token vector into `x`, normalize into a second
buffer, and then replace `x`. `rms_norm_in_place` lets the embedding vector be normalized
directly. The out-of-place `rms_norm` function is still there for callers that need it.

## Compatibility and numerical notes

- All existing public function signatures are unchanged.
- The generated token sequence is identical to the original implementation on the
  benchmark workload and on the end-to-end synthetic model check.
- FMA changes the rounding of individual floating-point operations. Unit tests that
  compare against naive reference implementations therefore use a small tolerance; tests
  that check end-to-end decoding compare token IDs exactly.
- The SIMD path is selected at runtime, so a binary built on one x86_64 machine still
  runs on another without AVX2/FMA.

## Deliberately out of scope (CPU pass)

- **Multithreading.** Spawning threads for every small matrix-vector multiply would cost
  more than it saves. A persistent worker pool would be the right way to do it, and that
  is a larger change than this pass.
- **Quantisation.** It would reduce the memory traffic substantially, but it changes the
  weight format and the numerical behaviour. It deserves its own design and tests.
- **Batched prefill.** The engine still processes one token at a time. A tiled GEMM for
  prompt prefill is a separate optimisation with a different access pattern.

## 6. Optional GPU backend and runtime autotuning (0.2.0)

The default build still has zero dependencies. Enabling the `gpu` Cargo feature adds
`wgpu`, `pollster`, and `bytemuck`, and switches the decode loop onto a second
implementation of the `InferenceBackend` trait. The design choices are deliberately
modest:

- **One WGSL shader set for every GPU.** `wgpu` lowers the shaders to Vulkan, Metal,
  DirectX 12, OpenGL/GLES, and WebGPU. The backend keeps the KV cache, activations, and
  packed weights resident in GPU buffers and records a single compute pass per token.
- **Explicit buffers instead of bindless tricks.** Every operation has a fixed bind group
  of four slots: a dynamic-offset uniform block, two read-only storage buffers, and one
  read-write storage buffer. Unused slots bind a dummy buffer. This avoids read/write
  aliasing validation and works on the widest range of adapters, including software ones.
- **Two matvec load widths.** The scalar kernel is always compiled; the `vec4` kernel is
  compiled and eligible only when `dim`, `hidden_dim`, and `head_dim` are multiples of
  four. Both are compiled at workgroup sizes 64, 128, and 256.
- **Autotune per matrix shape.** On a given adapter, the fastest workgroup size and load
  width can differ between a `512x512` projection and a `1024x512` LM head. `GpuBackend`
  benchmarks the six candidates once per unique shape (`Off`, `Auto`, or `Cached`) and can
  store the winner in a plain-text `.nanochat-tune` cache keyed by adapter identity.
- **CPU fallback stays the default for `auto`.** `open(DeviceChoice::Auto, ...)` and the
  CLI only pick a hardware GPU automatically; software rasterisers are skipped in auto
  mode. If no hardware adapter is present the CPU backend runs, preserving the original
  experience on GPU-less machines.

### What it does and does not buy you

On the 0.2.0 development laptop (Intel Core i5-7200U with Intel HD Graphics 620, Mesa
Vulkan), the synthetic 70 MiB benchmark is **slower on the GPU** (~16–21 ms/token versus
~6.6–7.1 ms/token on the CPU). The workload is small and memory-bound, the integrated GPU
shares memory bandwidth with the CPU, and greedy decoding performs a synchronous logits
readback after every token. Autotuning also adds roughly 0.7 s to the first startup when
the cache is cold or `Auto` mode is used.

That result is expected for this setup and is reported honestly in
[BENCHMARKS.md](BENCHMARKS.md). The GPU backend is useful infrastructure for larger models,
discrete GPUs, and future GPU work (fused kernels, batched prefill, async readback), not
a claimed speedup on every machine. Correctness is held to the same bar as the CPU path:
`tests/gpu_parity.rs` compares generated token sequences exactly against `CpuBackend` for
vec4 shapes, scalar-only shapes, forced-scalar mode, and both tuning modes.
