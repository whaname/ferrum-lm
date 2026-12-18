use std::fs::File;
use std::io::{BufRead, BufReader, Read};

pub struct Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
}

pub struct Weights {
    pub token_emb: Vec<f32>, // [vocab_size * dim]
    pub w_q: Vec<f32>,       // [n_layers * dim * dim]
    pub w_k: Vec<f32>,       // [n_layers * kv_dim * dim]
    pub w_v: Vec<f32>,       // [n_layers * kv_dim * dim]
    pub w_o: Vec<f32>,       // [n_layers * dim * dim]
    pub w_up: Vec<f32>,      // [n_layers * hidden_dim * dim]
    pub w_down: Vec<f32>,    // [n_layers * dim * hidden_dim]
    pub lm_head: Vec<f32>,   // [vocab_size * dim]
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

pub fn load_vocab(path: &str) -> Vec<String> {
    let file = File::open(path).expect("Could not open vocabulary file");
    let reader = BufReader::new(file);
    reader
        .lines()
        .map(|line| line.expect("Failed to read vocabulary line"))
        .collect()
}
