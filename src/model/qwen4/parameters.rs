use super::{EXPERT_COUNT, HIDDEN, VOCABULARY};
use crate::weight::Source;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Parameters {
    pub(super) recurrent: Vec<bool>,
    pub(super) multipliers: [i64; 3],
    pub(super) sizes: [i64; 16],
    pub(super) offsets: [i64; 16],
    pub(super) end: u32,
}

impl Parameters {
    pub(crate) fn parse(
        metadata: &BTreeMap<String, Vec<i64>>,
        source: &Source<'_>,
    ) -> Result<Self> {
        let field = |name: &str| {
            metadata
                .get(&format!("qwen4exp.{name}"))
                .map(Vec::as_slice)
                .with_context(|| format!("missing {name}"))
        };
        for (key, value) in [
            ("embedding_length", 2048),
            ("expert_count", EXPERT_COUNT as i64),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("ssm.state_size", 128),
            ("expert_used_count", 8),
        ] {
            ensure!(field(key)? == [value], "expected Qwen4-35B-A3B {key}");
        }

        let layers = field("attention.recurrent_layers")?
            .get(..40)
            .context("expected 40 layers")?;
        ensure!(
            layers.iter().filter(|&&value| value == 0).count() == 10,
            "expected 10 attention layers"
        );
        let parameters = Self {
            recurrent: layers.iter().map(|&value| value != 0).collect(),
            multipliers: field("ple.layer_multipliers")?.try_into()?,
            sizes: field("ple.head_vocab_sizes")?.try_into()?,
            offsets: field("ple.head_offsets")?.try_into()?,
            end: field("ple.eos_token_id")?
                .first()
                .context("missing end token")?
                .to_owned()
                .try_into()?,
        };
        source.require("per_layer_token_embd.weight", 128, 160003584)?;
        for (&size, &offset) in parameters.sizes.iter().zip(&parameters.offsets) {
            ensure!(
                size > 0 && offset >= 0 && size <= 160003584 - offset,
                "invalid token embedding range"
            );
        }
        for (name, columns, rows) in [
            ("token_embd", HIDDEN, VOCABULARY),
            ("output", HIDDEN, VOCABULARY),
            ("output_hc_down", 8192, 256),
            ("output_hc_up", 256, 8192),
            ("output_hc_norm", 8192, 1),
            ("blk.1.ple_key", HIDDEN, 8192),
            ("blk.1.ple_value", HIDDEN, HIDDEN),
            ("blk.1.ple_conv1d", 4, 8192),
            ("blk.1.ple_norm_conv", 8192, 1),
            ("blk.1.ple_norm_key", 8192, 1),
            ("blk.1.ple_norm_query", 8192, 1),
        ] {
            source.require(&format!("{name}.weight"), columns, rows)?;
        }
        for (layer, &recurrent) in parameters.recurrent.iter().enumerate() {
            let require = |name: &str, columns, rows| {
                source.require(&format!("blk.{layer}.{name}.weight"), columns, rows)
            };
            for kind in ["attn", "ffn"] {
                require(&format!("hc_{kind}_down_inject"), 8192, 260)?;
                require(&format!("hc_{kind}_up"), 256, 8192)?;
                require(&format!("hc_{kind}_norm"), 8192, 1)?;
            }
            require("ffn_gate_inp", HIDDEN, EXPERT_COUNT)?;
            require("ffn_gate_inp_shexp", HIDDEN, 1)?;
            for (suffix, count) in [("exps", EXPERT_COUNT), ("shexp", 1)] {
                require(&format!("ffn_gate_{suffix}"), HIDDEN, 512 * count)?;
                require(&format!("ffn_up_{suffix}"), HIDDEN, 512 * count)?;
                require(&format!("ffn_down_{suffix}"), 512, HIDDEN * count)?;
            }
            if recurrent {
                source.require(&format!("blk.{layer}.ssm_a"), 32, 1)?;
                source.require(&format!("blk.{layer}.ssm_dt.bias"), 32, 1)?;
                require("ssm_norm", 128, 1)?;
                require("ssm_beta_alpha", HIDDEN, 64)?;
                require("ssm_conv1d", 4, 8192)?;
                require("ssm_out", 4096, HIDDEN)?;
                require("attn_qkv_gate", HIDDEN, 12288)?;
            } else {
                require("attn_q", HIDDEN, 8192)?;
                require("attn_k", HIDDEN, 512)?;
                require("attn_v", HIDDEN, 512)?;
                require("attn_output", 4096, HIDDEN)?;
                for kind in ["q", "k"] {
                    require(&format!("attn_{kind}_norm"), 256, 1)?;
                    require(&format!("indexer.{kind}_norm"), 128, 1)?;
                }
                require("indexer.k_proj", HIDDEN, 128)?;
                require("indexer.q_proj", HIDDEN, 512)?;
            }
        }
        Ok(parameters)
    }
}
