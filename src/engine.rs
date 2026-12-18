use crate::math::{apply_rope, dot, matmul, qk_norm, rms_norm, rms_norm_in_place, softmax};
use crate::model::{Config, Weights};

/// Pre-allocated key/value cache shared by all layers and decode steps.
pub struct KVCache {
    /// Keys: `[n_layers * max_seq_len * kv_dim]`.
    pub keys: Vec<f32>,
    /// Values: `[n_layers * max_seq_len * kv_dim]`.
    pub vals: Vec<f32>,
}

impl KVCache {
    /// Allocates a zeroed cache sized for `cfg.max_seq_len` positions.
    pub fn new(cfg: &Config) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let total = cfg.n_layers * cfg.max_seq_len * kv_dim;
        Self {
            keys: vec![0.0; total],
            vals: vec![0.0; total],
        }
    }
}

/// Reusable scratch buffers for the forward pass.
///
/// Allocating these once and passing them to [`forward_token_with_scratch`] avoids
/// per-token heap allocations in the decode loop.
pub struct Scratch {
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    att_out: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
}

impl Scratch {
    /// Allocates the buffers needed by one decode step.
    pub fn new(cfg: &Config) -> Self {
        Self {
            x: vec![0.0; cfg.dim],
            xb: vec![0.0; cfg.dim],
            q: vec![0.0; cfg.dim],
            att_out: vec![0.0; cfg.dim],
            hidden: vec![0.0; cfg.hidden_dim],
            logits: vec![0.0; cfg.vocab_size],
            scores: vec![0.0; cfg.max_seq_len],
        }
    }
}

/// zero-copy Grouped-Query Attention reading directly from flat KV cache slices
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention(
    out: &mut [f32],
    q: &[f32],
    key_cache: &[f32],
    val_cache: &[f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) {
    let mut scores = vec![0.0; pos + 1];
    gqa_attention_with_scores(
        out,
        q,
        key_cache,
        val_cache,
        pos,
        n_heads,
        n_kv_heads,
        head_dim,
        &mut scores,
    );
}

/// Same as [`gqa_attention`], but reuses a caller-provided score buffer across heads
/// and decode steps instead of allocating one per head.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_with_scores(
    out: &mut [f32],
    q: &[f32],
    key_cache: &[f32],
    val_cache: &[f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scores: &mut [f32],
) {
    let kv_dim = n_kv_heads * head_dim;
    let kv_mul = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    assert!(scores.len() > pos, "score scratch buffer is too small");
    let scores = &mut scores[..=pos];

    out.fill(0.0);

    for h in 0..n_heads {
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let kv_h = h / kv_mul;

        for (t, score) in scores.iter_mut().enumerate() {
            let k_offset = t * kv_dim + kv_h * head_dim;
            let k_head = &key_cache[k_offset..k_offset + head_dim];
            *score = dot(q_head, k_head) * scale;
        }

        softmax(scores);

        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &weight) in scores.iter().enumerate() {
            let v_offset = t * kv_dim + kv_h * head_dim;
            let v_head = &val_cache[v_offset..v_offset + head_dim];
            for (o, &v) in out_head.iter_mut().zip(v_head) {
                *o += weight * v;
            }
        }
    }
}

/// runs a single autoregressive forward step for 'token' at 'pos'
///
/// Convenience wrapper that allocates a fresh [`Scratch`] per call. For decode loops,
/// allocate a [`Scratch`] once and use [`forward_token_with_scratch`].
pub fn forward_token(
    token: usize,
    pos: usize,
    cfg: &Config,
    w: &Weights,
    cache: &mut KVCache,
) -> usize {
    let mut scratch = Scratch::new(cfg);
    forward_token_with_scratch(token, pos, cfg, w, cache, &mut scratch)
}

/// runs a single autoregressive forward step using reusable scratch buffers
pub fn forward_token_with_scratch(
    token: usize,
    pos: usize,
    cfg: &Config,
    w: &Weights,
    cache: &mut KVCache,
    s: &mut Scratch,
) -> usize {
    debug_assert!(pos < cfg.max_seq_len);
    let dim = cfg.dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let layer_cache_size = cfg.max_seq_len * kv_dim;

    // 1. embedding lookup + post-embedding RMSNorm (in-place, no temporary buffer)
    let emb_offset = token * dim;
    s.x.copy_from_slice(&w.token_emb[emb_offset..emb_offset + dim]);
    rms_norm_in_place(&mut s.x);

    // 2. transformer layers
    for l in 0..cfg.n_layers {
        let wq = &w.w_q[l * dim * dim..(l + 1) * dim * dim];
        let wk = &w.w_k[l * kv_dim * dim..(l + 1) * kv_dim * dim];
        let wv = &w.w_v[l * kv_dim * dim..(l + 1) * kv_dim * dim];
        let wo = &w.w_o[l * dim * dim..(l + 1) * dim * dim];

        let k_layer = &mut cache.keys[l * layer_cache_size..(l + 1) * layer_cache_size];
        let v_layer = &mut cache.vals[l * layer_cache_size..(l + 1) * layer_cache_size];

        rms_norm(&mut s.xb, &s.x);
        matmul(&mut s.q, &s.xb, wq, dim, dim);

        let pos_offset = pos * kv_dim;
        let k_slot = &mut k_layer[pos_offset..pos_offset + kv_dim];
        let v_slot = &mut v_layer[pos_offset..pos_offset + kv_dim];
        matmul(k_slot, &s.xb, wk, kv_dim, dim);
        matmul(v_slot, &s.xb, wv, kv_dim, dim);

        apply_rope(&mut s.q, pos, cfg.n_heads, cfg.head_dim);
        apply_rope(k_slot, pos, cfg.n_kv_heads, cfg.head_dim);
        qk_norm(&mut s.q, cfg.n_heads, cfg.head_dim);
        qk_norm(k_slot, cfg.n_kv_heads, cfg.head_dim);

        gqa_attention_with_scores(
            &mut s.att_out,
            &s.q,
            k_layer,
            v_layer,
            pos,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            &mut s.scores,
        );
        matmul(&mut s.xb, &s.att_out, wo, dim, dim);
        for (x, &d) in s.x.iter_mut().zip(&s.xb) {
            *x += d;
        }

        // ReLU^2 MLP
        let wup = &w.w_up[l * cfg.hidden_dim * dim..(l + 1) * cfg.hidden_dim * dim];
        let wdown = &w.w_down[l * dim * cfg.hidden_dim..(l + 1) * dim * cfg.hidden_dim];

        rms_norm(&mut s.xb, &s.x);
        matmul(&mut s.hidden, &s.xb, wup, cfg.hidden_dim, dim);
        for v in s.hidden.iter_mut() {
            let relu = v.max(0.0);
            *v = relu * relu;
        }
        matmul(&mut s.xb, &s.hidden, wdown, dim, cfg.hidden_dim);
        for (x, &d) in s.x.iter_mut().zip(&s.xb) {
            *x += d;
        }
    }

    // 3. final norm + LM head + softcapping
    rms_norm(&mut s.xb, &s.x);
    matmul(&mut s.logits, &s.xb, &w.lm_head, cfg.vocab_size, dim);
    for v in s.logits.iter_mut() {
        *v = 15.0 * (*v / 15.0).tanh();
    }

    let mut best_token = 0;
    let mut best_score = s.logits[0];
    for (i, &score) in s.logits.iter().enumerate().skip(1) {
        if score > best_score {
            best_score = score;
            best_token = i;
        }
    }
    best_token
}
