use nanochat_rs::engine::{KVCache, Scratch, forward_token, forward_token_with_scratch};
use nanochat_rs::model::{Config, Weights};
use std::time::Instant;

fn pseudo_random_weights(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push(v - 0.5);
    }
    out
}

fn make_weights(cfg: &Config) -> Weights {
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        pseudo_random_weights(n, seed)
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

fn bench_wrapper(
    cfg: &Config,
    weights: &Weights,
    steps: usize,
    rounds: usize,
) -> (f64, Vec<usize>) {
    let mut total = std::time::Duration::ZERO;
    let mut last_tokens = Vec::new();
    for _ in 0..rounds {
        let mut cache = KVCache::new(cfg);
        let mut token = 13 % cfg.vocab_size;
        let start = Instant::now();
        let mut tokens = Vec::with_capacity(steps);
        for pos in 0..steps {
            token = forward_token(token, pos, cfg, weights, &mut cache);
            tokens.push(token);
        }
        total += start.elapsed();
        last_tokens = tokens;
    }
    let ms_per_token = total.as_secs_f64() * 1000.0 / (rounds * steps) as f64;
    (ms_per_token, last_tokens)
}

fn bench_scratch(
    cfg: &Config,
    weights: &Weights,
    steps: usize,
    rounds: usize,
) -> (f64, Vec<usize>) {
    let mut total = std::time::Duration::ZERO;
    let mut last_tokens = Vec::new();
    for _ in 0..rounds {
        let mut cache = KVCache::new(cfg);
        let mut scratch = Scratch::new(cfg);
        let mut token = 13 % cfg.vocab_size;
        let start = Instant::now();
        let mut tokens = Vec::with_capacity(steps);
        for pos in 0..steps {
            token = forward_token_with_scratch(token, pos, cfg, weights, &mut cache, &mut scratch);
            tokens.push(token);
        }
        total += start.elapsed();
        last_tokens = tokens;
    }
    let ms_per_token = total.as_secs_f64() * 1000.0 / (rounds * steps) as f64;
    (ms_per_token, last_tokens)
}

fn main() {
    let cfg = Config {
        vocab_size: 1024,
        dim: 512,
        hidden_dim: 2048,
        n_layers: 6,
        n_heads: 8,
        n_kv_heads: 4,
        head_dim: 64,
        max_seq_len: 128,
    };
    let weights = make_weights(&cfg);

    let (ms_wrapper, tokens_wrapper) = bench_wrapper(&cfg, &weights, 32, 2);
    let (ms_scratch, tokens_scratch) = bench_scratch(&cfg, &weights, 32, 2);

    println!(
        "config: dim={} hidden={} layers={} heads={} kv_heads={} vocab={}",
        cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size
    );
    println!(
        "forward_token (fresh scratch per call): {:.3} ms/token",
        ms_wrapper
    );
    println!(
        "forward_token_with_scratch (reused):    {:.3} ms/token",
        ms_scratch
    );
    assert_eq!(tokens_wrapper, tokens_scratch);
    println!("last tokens: {:?}", tokens_scratch);
    std::hint::black_box(tokens_scratch);
}
