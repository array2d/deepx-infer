use crate::{kernels::Matrix, shared_memory::Store};
use anyhow::{Context, Result, ensure};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    path::Path,
};

#[derive(Serialize, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: usize,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub hidden_act: String,
    pub use_sliding_window: bool,
}

impl Config {
    pub fn head_width(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
    pub fn cache_width(&self) -> usize {
        self.num_key_value_heads * self.head_width()
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == "qwen2" && self.hidden_act == "silu" && !self.use_sliding_window,
            "expected Qwen2 with dense attention and SiLU"
        );
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self.num_hidden_layers > 0
                && self.hidden_size > 0
                && self.intermediate_size > 0
                && self.vocab_size > 0,
            "empty model dimension"
        );
        ensure!(
            self.hidden_size.is_multiple_of(self.num_attention_heads)
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
                && matches!(self.head_width(), 64 | 128 | 256),
            "invalid grouped attention dimensions"
        );
        ensure!(
            self.rope_theta > 0.0 && self.rms_norm_eps > 0.0,
            "invalid normalization or rotation parameters"
        );
        Ok(())
    }
}

pub fn publish(store: &mut Store, directory: &Path) -> Result<()> {
    let _guard = store.lock("catalog")?;
    ensure!(
        !store.contains("/model/published")?,
        "store already contains immutable weights"
    );
    let config: Config = serde_json::from_slice(&fs::read(directory.join("config.json"))?)?;
    config.validate()?;
    let tokenizer = fs::read(directory.join("tokenizer.json"))?;
    tokenizers::Tokenizer::from_bytes(&tokenizer).map_err(anyhow::Error::from_boxed)?;
    let file = File::open(directory.join("model.safetensors"))?;
    let mapping = unsafe { Mmap::map(&file)? };
    let archive = SafeTensors::deserialize(&mapping)?;
    let mut put = |name: &str, shape: &[usize]| -> Result<()> {
        let tensor = archive.tensor(name).with_context(|| name.to_string())?;
        ensure!(
            tensor.shape() == shape && tensor.dtype() == Dtype::BF16,
            "{name} expected bfloat16 {shape:?}, got {:?} {:?}",
            tensor.dtype(),
            tensor.shape()
        );
        store.write(&format!("/weights/{name}"), tensor.data())
    };
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let cache = config.cache_width();
    put("model.embed_tokens.weight", &[config.vocab_size, hidden])?;
    if !config.tie_word_embeddings {
        put("lm_head.weight", &[config.vocab_size, hidden])?;
    }
    put("model.norm.weight", &[hidden])?;
    for index in 0..config.num_hidden_layers {
        let prefix = format!("model.layers.{index}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            put(&format!("{prefix}.{norm}.weight"), &[hidden])?;
        }
        for (projection, rows) in [("q", hidden), ("k", cache), ("v", cache)] {
            put(
                &format!("{prefix}.self_attn.{projection}_proj.weight"),
                &[rows, hidden],
            )?;
            put(
                &format!("{prefix}.self_attn.{projection}_proj.bias"),
                &[rows],
            )?;
        }
        put(
            &format!("{prefix}.self_attn.o_proj.weight"),
            &[hidden, hidden],
        )?;
        for projection in ["gate", "up"] {
            put(
                &format!("{prefix}.mlp.{projection}_proj.weight"),
                &[intermediate, hidden],
            )?;
        }
        put(
            &format!("{prefix}.mlp.down_proj.weight"),
            &[hidden, intermediate],
        )?;
    }
    store.write("/model/tokenizer", &tokenizer)?;
    store.write("/model/config", &serde_json::to_vec(&config)?)?;
    store.write("/model/published", &[])
}

pub fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
        .collect()
}

pub fn vector(store: &mut Store, name: &str) -> Result<Vec<f32>> {
    Ok(decode(store.read(&format!("/weights/{name}"))?))
}

pub fn matrix(store: &mut Store, name: &str, columns: usize) -> Result<Matrix> {
    Matrix::new(&vector(store, &format!("{name}.weight"))?, columns)
}
