use nanochat_rs::engine::{KVCache, Scratch, forward_token_with_scratch};
use nanochat_rs::model::{Config, Weights, load_vocab};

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

    let mut token = 13; // "the"
    print!("Generated text: {} ", vocab[token]);
    for pos in 0..8 {
        let next_token =
            forward_token_with_scratch(token, pos, &cfg, &weights, &mut cache, &mut scratch);
        print!("{} ", vocab[next_token]);
        token = next_token;
    }
    println!();
}
