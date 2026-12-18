use super::{EXPERT_COUNT, HIDDEN, VOCABULARY};
use crate::weight::Source;
use anyhow::{Result, ensure};

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Parameters {
    pub(super) recurrent: Vec<bool>,
    pub(super) multipliers: [i64; 3],
    pub(super) sizes: [i64; 16],
    pub(super) offsets: [i64; 16],
    pub(super) end: u32,
}

impl Parameters {
    pub(crate) fn validate(&self, source: &Source<'_>) -> Result<()> {
        ensure!(
            self.recurrent.len() == 40
                && self.recurrent.iter().filter(|&&value| !value).count() == 10,
            "expected 10 attention layers in 40 layers"
        );
        source.require("per_layer_token_embd.weight", 128, 160003584)?;
        for (&size, &offset) in self.sizes.iter().zip(&self.offsets) {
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
        for (layer, &recurrent) in self.recurrent.iter().enumerate() {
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
        Ok(())
    }
}
