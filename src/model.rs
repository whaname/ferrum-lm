use std::fs::File;
use std::io::{BufRead, BufReader, Read};

/// Model dimensions and the maximum sequence length supported by the KV cache.
pub struct Config {
    /// Number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// Residual stream width.
    pub dim: usize,
    /// Feed-forward hidden width.
    pub hidden_dim: usize,
    /// Number of transformer blocks.
    pub n_layers: usize,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of shared key/value heads (GQA).
    pub n_kv_heads: usize,
    /// Width of a single attention head. `dim` must equal `n_heads * head_dim`.
    pub head_dim: usize,
    /// Number of positions the KV cache can hold.
    pub max_seq_len: usize,
}

impl Config {
    /// Checks that the dimensions describe a valid single-head-group transformer.
    ///
    /// Returns a short explanation on the first inconsistency found. The engine
    /// functions assume these invariants; calling this at startup turns a confusing
    /// out-of-bounds panic into a readable error.
    pub fn validate(&self) -> Result<(), String> {
        let fields = [
            ("vocab_size", self.vocab_size),
            ("dim", self.dim),
            ("hidden_dim", self.hidden_dim),
            ("n_layers", self.n_layers),
            ("n_heads", self.n_heads),
            ("n_kv_heads", self.n_kv_heads),
            ("head_dim", self.head_dim),
            ("max_seq_len", self.max_seq_len),
        ];
        for (name, value) in fields {
            if value == 0 {
                return Err(format!("{name} must be greater than zero"));
            }
        }
        if self.dim != self.n_heads * self.head_dim {
            return Err(format!(
                "dim ({}) must equal n_heads * head_dim ({} * {})",
                self.dim, self.n_heads, self.head_dim
            ));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            ));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(format!(
                "head_dim ({}) must be even for split-half RoPE",
                self.head_dim
            ));
        }
        Ok(())
    }
}

/// All model parameters, stored as flat row-major `f32` vectors.
pub struct Weights {
    /// Token embedding table: `[vocab_size * dim]`.
    pub token_emb: Vec<f32>,
    /// Query projection per layer: `[n_layers * dim * dim]`.
    pub w_q: Vec<f32>,
    /// Key projection per layer: `[n_layers * kv_dim * dim]`.
    pub w_k: Vec<f32>,
    /// Value projection per layer: `[n_layers * kv_dim * dim]`.
    pub w_v: Vec<f32>,
    /// Output projection per layer: `[n_layers * dim * dim]`.
    pub w_o: Vec<f32>,
    /// Up projection per layer: `[n_layers * hidden_dim * dim]`.
    pub w_up: Vec<f32>,
    /// Down projection per layer: `[n_layers * dim * hidden_dim]`.
    pub w_down: Vec<f32>,
    /// Unembedding / language-model head: `[vocab_size * dim]`.
    pub lm_head: Vec<f32>,
}

fn read_floats(file: &mut File, count: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; count * 4];
    file.read_exact(&mut bytes)
        .expect("Failed to read weights from binary file");

    let mut floats = vec![0.0f32; count];
    for i in 0..count {
        let chunk = [
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ];
        floats[i] = f32::from_le_bytes(chunk);
    }
    floats
}

impl Weights {
    /// Loads the headerless little-endian `f32` stream described in the README.
    ///
    /// The tensor order is token embeddings, then Q/K/V/O and up/down projections
    /// for every layer, followed by the LM head.
    pub fn load(path: &str, cfg: &Config) -> Self {
        let mut file = File::open(path).expect("Could not open model binary file");
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;

        Self {
            token_emb: read_floats(&mut file, cfg.vocab_size * cfg.dim),
            w_q: read_floats(&mut file, cfg.n_layers * cfg.dim * cfg.dim),
            w_k: read_floats(&mut file, cfg.n_layers * kv_dim * cfg.dim),
            w_v: read_floats(&mut file, cfg.n_layers * kv_dim * cfg.dim),
            w_o: read_floats(&mut file, cfg.n_layers * cfg.dim * cfg.dim),
            w_up: read_floats(&mut file, cfg.n_layers * cfg.hidden_dim * cfg.dim),
            w_down: read_floats(&mut file, cfg.n_layers * cfg.dim * cfg.hidden_dim),
            lm_head: read_floats(&mut file, cfg.vocab_size * cfg.dim),
        }
    }
}

/// Loads a newline-delimited vocabulary, one token per line.
pub fn load_vocab(path: &str) -> Vec<String> {
    let file = File::open(path).expect("Could not open vocabulary file");
    let reader = BufReader::new(file);
    reader
        .lines()
        .map(|line| line.expect("Failed to read vocabulary line"))
        .collect()
}
