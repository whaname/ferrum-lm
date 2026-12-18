# Changelog

All notable changes to this fork are recorded here. The format is loosely based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows semantic
versioning once it starts publishing releases.

## [Unreleased]

### Added

- `Scratch`, a reusable set of activation, logit, and attention-score buffers.
- `forward_token_with_scratch` for allocation-free decode loops.
- `gqa_attention_with_scores` for reusing the attention score buffer across heads.
- `rms_norm_in_place` for normalizing the embedding vector without a temporary buffer.
- `examples/bench.rs`, a deterministic benchmark for the decode loop.
- Parity tests for SIMD matmul shapes, RoPE, QK-norm, GQA, and the scratch-buffer forward
  pass.

### Changed

- `matmul` dispatches to an AVX2+FMA kernel on x86_64 and keeps a portable scalar
  fallback for other targets.
- `apply_rope` computes the rotation angle once per feature pair instead of once per head.
- `forward_token` now uses the shared scratch-buffer path internally while keeping its
  original signature.

### Fixed

- `matmul` validates all buffer lengths before entering the unsafe SIMD kernel, so a short
  buffer panics instead of reading out of bounds.

## [0.1.0]

- Initial upstream revision (`233fd88`): zero-dependency nanochat inference engine with
  RMSNorm, split-half RoPE, QK-norm, GQA, KV cache, ReLU² MLP, and greedy decoding.
