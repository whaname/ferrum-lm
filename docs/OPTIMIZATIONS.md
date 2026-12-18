# Decode-loop optimizations

This fork keeps the original goal of the project: a small, readable, dependency-free
implementation of the nanochat architecture. The changes here are concentrated in the
token-by-token decode path, where a few obvious costs dominated the profile.

The short version:

- the matrix-vector multiply is now SIMD-accelerated on x86_64;
- the forward pass can reuse its scratch buffers instead of allocating every token;
- attention no longer allocates a score vector for every head;
- RoPE no longer recomputes the same sine and cosine values for every head;
- the existing public API still works.

The rest of this document explains what changed and why.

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

## Deliberately out of scope

- **Multithreading.** Spawning threads for every small matrix-vector multiply would cost
  more than it saves. A persistent worker pool would be the right way to do it, and that
  is a larger change than this pass.
- **Quantisation.** It would reduce the memory traffic substantially, but it changes the
  weight format and the numerical behaviour. It deserves its own design and tests.
- **Batched prefill.** The engine still processes one token at a time. A tiled GEMM for
  prompt prefill is a separate optimisation with a different access pattern.
