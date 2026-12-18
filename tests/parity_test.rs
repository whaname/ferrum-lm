use nanochat_rs::engine::{
    KVCache, Scratch, forward_token, forward_token_with_scratch, gqa_attention,
    gqa_attention_with_scores,
};
use nanochat_rs::math::{apply_rope, matmul, qk_norm, rms_norm, rms_norm_in_place, softmax};
use nanochat_rs::model::{Config, Weights};

fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push(v - 0.5);
    }
    out
}

fn naive_matmul(out: &mut [f32], x: &[f32], w: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let mut sum = 0.0;
        for c in 0..cols {
            sum += w[r * cols + c] * x[c];
        }
        out[r] = sum;
    }
}

#[allow(clippy::too_many_arguments)]
fn naive_gqa_attention(
    out: &mut [f32],
    q: &[f32],
    key_cache: &[f32],
    val_cache: &[f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) {
    let kv_dim = n_kv_heads * head_dim;
    let kv_mul = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    out.fill(0.0);

    for h in 0..n_heads {
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let kv_h = h / kv_mul;
        let mut scores = vec![0.0; pos + 1];
        for (t, score) in scores.iter_mut().enumerate() {
            let k_offset = t * kv_dim + kv_h * head_dim;
            let k_head = &key_cache[k_offset..k_offset + head_dim];
            let mut dot = 0.0;
            for d in 0..head_dim {
                dot += q_head[d] * k_head[d];
            }
            *score = dot * scale;
        }
        softmax(&mut scores);
        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &weight) in scores.iter().enumerate() {
            let v_offset = t * kv_dim + kv_h * head_dim;
            let v_head = &val_cache[v_offset..v_offset + head_dim];
            for d in 0..head_dim {
                out_head[d] += weight * v_head[d];
            }
        }
    }
}

#[test]
fn test_rms_norm_unit_scale() {
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let mut out = vec![0.0; 4];
    rms_norm(&mut out, &x);

    // RMS of [1, 2, 3, 4] is sqrt((1 + 4 + 9 + 16)/4) = sqrt(7.5) ≈ 2.7386128
    assert!((out[0] - 0.365148).abs() < 1e-4);
    assert!((out[3] - 1.460593).abs() < 1e-4);

    let mut in_place = x.clone();
    rms_norm_in_place(&mut in_place);
    assert_eq!(out, in_place);
}

#[test]
fn test_matmul_strides() {
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let w = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    let mut out = vec![0.0; 2];
    matmul(&mut out, &x, &w, 2, 4);
    assert_eq!(out, vec![1.0, 5.0]);
}

#[test]
fn test_matmul_matches_naive_for_varied_shapes() {
    let shapes = [
        (1, 1),
        (1, 9),
        (3, 17),
        (4, 16),
        (5, 33),
        (7, 64),
        (13, 130),
        (64, 512),
    ];
    for (idx, &(rows, cols)) in shapes.iter().enumerate() {
        let x = pseudo_random(cols, 100 + idx as u64);
        let w = pseudo_random(rows * cols, 200 + idx as u64);
        let mut got = vec![0.0; rows];
        let mut expected = vec![0.0; rows];
        matmul(&mut got, &x, &w, rows, cols);
        naive_matmul(&mut expected, &x, &w, rows, cols);
        for (r, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            let tol = 1e-4 * (1.0 + e.abs());
            assert!(
                (g - e).abs() <= tol,
                "mismatch at shape ({rows}, {cols}), row {r}: got {g}, expected {e}"
            );
        }
    }
}

#[test]
fn test_softmax_sums_to_one() {
    let mut scores = vec![1.0, 2.0, 3.0];
    softmax(&mut scores);
    let sum: f32 = scores.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
}

#[test]
fn test_rope_pos_zero_identity() {
    let orig = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut q = orig.clone();
    apply_rope(&mut q, 0, 2, 4);
    assert_eq!(q, orig);
}

#[test]
fn test_apply_rope_matches_per_head_reference() {
    let n_heads = 3;
    let head_dim = 10;
    let pos = 7;
    let orig = pseudo_random(n_heads * head_dim, 42);
    let mut got = orig.clone();
    apply_rope(&mut got, pos, n_heads, head_dim);

    let half_dim = head_dim / 2;
    let mut expected = orig.clone();
    for h in 0..n_heads {
        let head_offset = h * head_dim;
        for i in 0..half_dim {
            let freq = 1.0 / 10000.0_f32.powf((2 * i) as f32 / (head_dim as f32));
            let theta = (pos as f32) * freq;
            let (sin, cos) = theta.sin_cos();
            let x0 = orig[head_offset + i];
            let x1 = orig[head_offset + i + half_dim];
            expected[head_offset + i] = x0 * cos - x1 * sin;
            expected[head_offset + i + half_dim] = x0 * sin + x1 * cos;
        }
    }

    for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        assert!(
            (g - e).abs() < 1e-6,
            "RoPE mismatch at {i}: got {g}, expected {e}"
        );
    }
}

#[test]
fn test_qk_norm_matches_rms_norm() {
    let n_heads = 3;
    let head_dim = 10;
    let x = pseudo_random(n_heads * head_dim, 77);
    let mut got = x.clone();
    qk_norm(&mut got, n_heads, head_dim);
    for h in 0..n_heads {
        let slice = &x[h * head_dim..(h + 1) * head_dim];
        let mut expected = vec![0.0; head_dim];
        rms_norm(&mut expected, slice);
        let got_slice = &got[h * head_dim..(h + 1) * head_dim];
        for (&g, &e) in got_slice.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-6);
        }
    }
}

#[test]
fn test_gqa_single_token_attention() {
    let mut out = vec![0.0; 16];
    let q = vec![1.0; 16];
    let k_cache = vec![0.5; 8];
    let v_cache = vec![3.0; 8];

    gqa_attention(&mut out, &q, &k_cache, &v_cache, 0, 4, 2, 4);
    for val in out {
        assert!((val - 3.0).abs() < 1e-5);
    }
}

#[test]
fn test_gqa_attention_matches_reference_and_reuses_scores() {
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 12;
    let kv_dim = n_kv_heads * head_dim;
    let pos = 5;
    let seq = pos + 1;
    let q = pseudo_random(n_heads * head_dim, 501);
    let keys = pseudo_random(seq * kv_dim, 502);
    let vals = pseudo_random(seq * kv_dim, 503);

    let mut expected = vec![0.0; n_heads * head_dim];
    naive_gqa_attention(
        &mut expected,
        &q,
        &keys,
        &vals,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
    );

    let mut got = vec![0.0; n_heads * head_dim];
    gqa_attention(
        &mut got, &q, &keys, &vals, pos, n_heads, n_kv_heads, head_dim,
    );
    for (&g, &e) in got.iter().zip(&expected) {
        assert!((g - e).abs() < 1e-4, "gqa mismatch: got {g}, expected {e}");
    }

    let mut scratch_scores = vec![123.0; 16];
    let mut got_scratch = vec![0.0; n_heads * head_dim];
    gqa_attention_with_scores(
        &mut got_scratch,
        &q,
        &keys,
        &vals,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        &mut scratch_scores,
    );
    assert_eq!(got, got_scratch);
}

fn test_weights(cfg: &Config) -> Weights {
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let mut seed = 900u64;
    let mut next = |len: usize| {
        seed += 1;
        pseudo_random(len, seed)
    };
    Weights {
        token_emb: next(cfg.vocab_size * cfg.dim),
        w_q: next(cfg.n_layers * cfg.dim * cfg.dim),
        w_k: next(cfg.n_layers * kv_dim * cfg.dim),
        w_v: next(cfg.n_layers * kv_dim * cfg.dim),
        w_o: next(cfg.n_layers * cfg.dim * cfg.dim),
        w_up: next(cfg.n_layers * cfg.hidden_dim * cfg.dim),
        w_down: next(cfg.n_layers * cfg.dim * cfg.hidden_dim),
        lm_head: next(cfg.vocab_size * cfg.dim),
    }
}

#[test]
fn test_forward_token_scratch_matches_stateless_wrapper() {
    let cfg = Config {
        vocab_size: 32,
        dim: 16,
        hidden_dim: 40,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 8,
        max_seq_len: 12,
    };
    let weights = test_weights(&cfg);
    let mut cache_a = KVCache::new(&cfg);
    let mut cache_b = KVCache::new(&cfg);
    let mut scratch = Scratch::new(&cfg);

    let mut token_a = 5usize;
    let mut token_b = 5usize;
    for pos in 0..8 {
        token_a = forward_token(token_a, pos, &cfg, &weights, &mut cache_a);
        token_b =
            forward_token_with_scratch(token_b, pos, &cfg, &weights, &mut cache_b, &mut scratch);
        assert_eq!(token_a, token_b, "token mismatch at position {pos}");
    }
    assert_eq!(cache_a.keys, cache_b.keys);
    assert_eq!(cache_a.vals, cache_b.vals);
}
