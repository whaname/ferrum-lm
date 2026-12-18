# nanochat.rs

A minimal, zero-dependency Rust inference engine for [Andrej Karpathy's nanochat](https://github.com/karpathy/nanochat/) Transformer architecture.

Built from scratch using only the Rust standard library (`std` only, no external crates or tensor frameworks), this repository serves as a readable, academic reference implementation for low-level LLM inference, manual tensor stride indexing and cache-friendly memory layouts.

> **Fork note:** this repository follows the upstream layout. The changes here are focused
> on the CPU decode loop; see [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) for the
> reasoning and [CHANGELOG.md](CHANGELOG.md) for the list of changes.

---

## Architectural Overview

Rather than relying on high-level tensor abstractions (such as PyTorch, Candle or Burn), all model weights, activations and key-value caches are stored as contiguous, flat 1D vectors (`Vec<f32>`) and indexed via explicit stride arithmetic.

The forward pass implements the exact architectural specifications of `nanochat`:

* **Parameterless RMSNorm:** Functional root-mean-square normalisation without learnable affine parameters, applied post-embedding, pre-attention, pre-MLP, and pre-unembedding.
* **Split-Half RoPE:** Rotary Position Embeddings computed in-place by pairing feature index $i$ with $i + d_{\text{head}} / 2$.
* **QK-Norm:** Per-head RMS normalisation applied to queries and keys immediately following rotary embeddings.
* **Grouped-Query Attention (GQA):** Zero-copy head sharing mapping query head $h$ to shared key/value head $h_{\text{kv}} = \lfloor h / (n_{\text{heads}} / n_{\text{kv}}) \rfloor$.
* **Pre-Allocated KV Cache:** Contiguous tensor buffers of shape $L \times T_{\max} \times n_{\text{kv}} \times d_{\text{head}}$ written in-place at each decoding step without dynamic heap reallocation.
* **$\mathbf{ReLU}^2$ MLP & Logit Softcapping:** Feed-forward network utilising squared ReLU activations ($\max(0, x)^2$) and final vocabulary logits scaled via $15 \cdot \tanh(x / 15)$.

---

## Performance Optimizations

This fork keeps the zero-dependency, `std`-only design while removing the main CPU bottlenecks in the decode loop:

* **SIMD matvec kernel:** `matmul` dispatches at runtime to an AVX2+FMA kernel on x86_64 (processing four output rows at a time to reuse loaded input vectors), with a portable scalar fallback for other targets.
* **Reusable scratch buffers:** `Scratch` + `forward_token_with_scratch` reuse all activation, logit, and attention-score buffers across decode steps instead of allocating per token/head. The original `forward_token` API remains available.
* **Faster RoPE:** rotation frequencies and `sin_cos` are computed once per feature pair and shared across heads, rather than recomputed for every head.
* **In-place RMSNorm and GQA score reuse:** embedding normalization writes in place, and `gqa_attention_with_scores` reuses a single score buffer across heads and layers.
* **No API breakage:** existing public functions (`rms_norm`, `matmul`, `softmax`, `apply_rope`, `qk_norm`, `gqa_attention`, `forward_token`) keep their original signatures.

### Benchmark

`cargo run --release --example bench` runs a deterministic synthetic workload: `dim=512`, `hidden_dim=2048`, `n_layers=6`, `n_heads=8`, `n_kv_heads=4`, `head_dim=64`, `vocab_size=1024`, 32-token greedy decode.

Measured single-threaded on an Intel Core i5-7200U (AVX2+FMA). In the cleanest runs:

| Version | Time per token |
| :--- | ---: |
| Original scalar kernel | ~28.3 ms |
| Optimized | ~6.1 ms |

That is roughly **4.6× faster** with identical generated tokens; warm/thermal-throttled reruns landed around 3.4–4×. The workload streams about 70 MiB of `f32` weights per token, so it is primarily memory-bandwidth bound; the SIMD kernel closes the gap between scalar compute and available bandwidth. The benchmark is intentionally synthetic and machine-specific — see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the methodology and caveats.

## Documentation

- [Optimization notes](docs/OPTIMIZATIONS.md) — what changed in the decode loop and why.
- [Benchmark methodology](docs/BENCHMARKS.md) — workload, hardware, and how to reproduce it.
- [Contributing](CONTRIBUTING.md) — build, test, benchmark, and review expectations.
- [Changelog](CHANGELOG.md) — notable changes in this fork.

---

## File Structure

```text
nanochat_rs/
├── .github/workflows/ci.yml # Format, clippy, test, and benchmark smoke test
├── Cargo.toml               # Rust package manifest (zero external dependencies)
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── docs/
│   ├── BENCHMARKS.md        # Benchmark workload, results, and caveats
│   └── OPTIMIZATIONS.md     # Decode-loop optimization notes
├── examples/
│   └── bench.rs             # Deterministic synthetic benchmark for decode speed
├── scripts/
│   └── export_test.py       # PyTorch reference trainer and binary weight exporter
├── src/
│   ├── lib.rs               # Library root exporting core modules
│   ├── math.rs              # rms_norm, matmul, softmax, apply_rope, qk_norm
│   ├── model.rs             # Config, Weights, and little-endian binary deserialisation
│   ├── engine.rs            # KVCache, Scratch, zero-copy GQA, and autoregressive forward pass
│   └── main.rs              # CLI entrypoint for text generation
└── tests/
    └── parity_test.rs       # Numerical verification tests for core tensor primitives
```

---

## Quick Start

### 1. Prerequisites
* **Rust 1.88 or newer** (`rustc` and `cargo`) — install via [rustup.rs](https://rustup.rs)
* **Python 3** with `torch` and `numpy` (required only to train and export weights)

### 2. Export Reference Weights & Vocabulary
Run the included PyTorch script to train a small verification model on CPU, output the reference PyTorch sequence and serialise `model.bin` and `vocab.txt`:

```bash
python scripts/export_test.py
```

Example output:
```text
PyTorch output: the quick brown fox jumps over the lazy dog
Exported! Set vocab_size = 14 in Rust main.rs and start with token = 13
```

### 3. Run Tests & Inference in Rust
Verify the core math primitives with Cargo's test runner, then compile and execute the release binary:

```bash
cargo test
cargo run --release
```

Output:
```text
Generated text: the quick brown fox jumps over the lazy dog
```


---

## Usage


After generating `model.bin` and `vocab.txt`, run the compiled binary directly:

```bash
cargo run --release
```

### Library API (`nanochat_rs`)
Because the simple core inference components are exposed via `src/lib.rs`, the engine can also be embedded directly into other Rust applications:

```rust
use nanochat_rs::engine::{forward_token_with_scratch, KVCache, Scratch};
use nanochat_rs::model::{load_vocab, Config, Weights};

fn main() {
    let cfg = Config {
        vocab_size: 14,
        dim: 64,
        hidden_dim: 256,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 16,
        max_seq_len: 64,
    };

    let vocab = load_vocab("vocab.txt");
    let weights = Weights::load("model.bin", &cfg);
    let mut cache = KVCache::new(&cfg);
    let mut scratch = Scratch::new(&cfg);

    let mut token = 13; // starting token ID
    for pos in 0..8 {
        token = forward_token_with_scratch(
            token, pos, &cfg, &weights, &mut cache, &mut scratch,
        );
        print!("{} ", vocab[token]);
    }
}
```

---


## Verification and Results

### 1. PyTorch vs. Rust Token Parity
Running the same prompt (`"the"`) for 8 autoregressive decoding steps produces identical token sequences between the PyTorch reference model and the Rust engine:

| Runtime | Generated Sequence |
| :--- | :--- |
| **PyTorch (`scripts/export_test.py`)** | `the quick brown fox jumps over the lazy dog` |
| **Rust (`cargo run --release`)** | `the quick brown fox jumps over the lazy dog` |

### 2. Unit & Integration Test Suite
Core tensor operations (`rms_norm`, `matmul`, `softmax`, split-half `apply_rope`, `qk_norm`, and zero-copy `gqa_attention`) are verified against analytical/naive references via `cargo test`, including varied non-multiple-of-vector-width shapes, reusable GQA score buffers, and scratch-buffer forward-pass parity:

```text
running 10 tests
test test_apply_rope_matches_per_head_reference ... ok
test test_forward_token_scratch_matches_stateless_wrapper ... ok
test test_gqa_attention_matches_reference_and_reuses_scores ... ok
test test_gqa_single_token_attention ... ok
test test_matmul_matches_naive_for_varied_shapes ... ok
test test_matmul_strides ... ok
test test_qk_norm_matches_rms_norm ... ok
test test_rms_norm_unit_scale ... ok
test test_rope_pos_zero_identity ... ok
test test_softmax_sums_to_one ... ok

test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

---

## Binary Weight Format (`model.bin`)

`model.bin` is a headerless, flat binary stream of IEEE 754 32-bit little-endian floating-point numbers (`f32`) serialised in row-major order:

1. `token_emb`: `[vocab_size, dim]`
2. `w_q`: `[n_layers, dim, dim]`
3. `w_k`: `[n_layers, n_kv_heads * head_dim, dim]`
4. `w_v`: `[n_layers, n_kv_heads * head_dim, dim]`
5. `w_o`: `[n_layers, dim, dim]`
6. `w_up`: `[n_layers, hidden_dim, dim]`
7. `w_down`: `[n_layers, dim, hidden_dim]`
8. `lm_head`: `[vocab_size, dim]`

Any `nanochat` checkpoint exported in this tensor order can be executed directly by updating the `Config` parameters in `src/main.rs`.

---

## Limitations

To prioritise clarity, zero external dependencies and direct visibility into tensor memory layouts, this implementation makes several deliberate simplifications:

* **Single-Threaded CPU Execution:** Matrix-vector multiplications run sequentially on a single CPU thread. The hot path uses an AVX2+FMA kernel on x86_64 with a portable scalar fallback, but there is no multithreading or GPU kernel acceleration yet.
* **No Embedded BPE Tokenizer:** Inference relies on a pre-tokenized, line-delimited `vocab.txt` lookup rather than a native Byte Pair Encoding (BPE) tokenizer (such as `tiktoken` or `rustbpe`) to encode arbitrary raw strings at runtime.
* **Greedy Decoding & Full-Precision (`f32`) Weights:** Token selection is restricted to deterministic greedy argmax sampling (no temperature, top-$k$ or top-$p$ sampling), and all weights are stored in uncompressed 32-bit floating-point format without quantisation (`int8`/`int4`).


---

## Future Work and Extensions

Several natural extensions build directly on this minimal baseline while preserving its emphasis on explicit memory control:

* **Post-Training Weight Quantisation (`int8` / `int4`):** Extending the binary serialisation format and `matmul` kernel to support symmetric row-wise `i8` quantisation with `f32` scaling factors, enabling empirical evaluation of memory footprint reduction (~75%) against numerical drift and token parity.
* **Zero-Dependency Multi-Threading (`std::thread::scope`):** Partitioning output rows in `matmul` and attention heads in `gqa_attention` across a persistent worker pool using only the standard library, to measure CPU scaling on top of the existing SIMD kernel without external crates.
* **Batched Matrix-Matrix Prefill (GEMM):** Processing multi-token prompt sequences simultaneously via tiled matrix-matrix multiplication rather than sequential token-by-token decoding.

---

## Citation

This implementation is based on the model architecture defined in Andrej Karpathy's `nanochat`. If you reference the upstream architecture, please cite:

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that $100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```


## License

MIT
