use crate::{
    cache::Session,
    kernels::{Matrix, Workspace},
    shared_memory::Store,
    weights::{self, Config, matrix, vector},
};
use crate::{gguf::Archive, qwen4::Step, sampling::Sampler};
use anyhow::{Context, Result, ensure};
use tokenizers::Tokenizer;

pub fn normalize(input: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
    assert_eq!(input.len(), weight.len());
    let scale = (input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32
        + epsilon)
        .sqrt()
        .recip();
    input
        .iter()
        .zip(weight)
        .map(|(value, gain)| value * scale * gain)
        .collect()
}

pub fn rotate(values: &mut [f32], width: usize, rotary: usize, position: usize, theta: f32) {
    for index in 0..rotary / 2 {
        let angle = position as f64 / (theta as f64).powf((index * 2) as f64 / rotary as f64);
        let (sine, cosine) = angle.sin_cos();
        for head in values.chunks_exact_mut(width) {
            let left = head[index];
            let right = head[index + rotary / 2];
            head[index] = left * cosine as f32 - right * sine as f32;
            head[index + rotary / 2] = right * cosine as f32 + left * sine as f32;
        }
    }
}

pub fn add(destination: &mut [f32], other: &[f32]) {
    assert_eq!(destination.len(), other.len());
    for (value, delta) in destination.iter_mut().zip(other) {
        *value += delta;
    }
}

pub fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

pub fn gated(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&value, factor)| value * sigmoid(value) * factor)
        .collect()
}

struct Projection {
    weight: Matrix,
    bias: Vec<f32>,
}

impl Projection {
    fn apply(&self, input: &[f32], work: &mut Workspace) -> Result<Vec<f32>> {
        let mut output = self.weight.apply(input, work)?;
        add(&mut output, &self.bias);
        Ok(output)
    }
}

struct Layer {
    input_norm: Vec<f32>,
    query: Projection,
    key: Projection,
    value: Projection,
    output: Matrix,
    feed_forward_norm: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Layer {
    fn load(store: &mut Store, config: &Config, index: usize) -> Result<Self> {
        let prefix = format!("model.layers.{index}");
        let hidden = config.hidden_size;
        let mut projection = |name: &str| -> Result<Projection> {
            let path = format!("{prefix}.self_attn.{name}_proj");
            Ok(Projection {
                weight: matrix(store, &path, hidden)?,
                bias: vector(store, &format!("{path}.bias"))?,
            })
        };
        Ok(Self {
            query: projection("q")?,
            key: projection("k")?,
            value: projection("v")?,
            input_norm: vector(store, &format!("{prefix}.input_layernorm.weight"))?,
            output: matrix(store, &format!("{prefix}.self_attn.o_proj"), hidden)?,
            feed_forward_norm: vector(store, &format!("{prefix}.post_attention_layernorm.weight"))?,
            gate: matrix(store, &format!("{prefix}.mlp.gate_proj"), hidden)?,
            up: matrix(store, &format!("{prefix}.mlp.up_proj"), hidden)?,
            down: matrix(
                store,
                &format!("{prefix}.mlp.down_proj"),
                config.intermediate_size,
            )?,
        })
    }
}

struct Dense {
    config: Config,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    output: Matrix,
}

impl Dense {
    fn load(store: &mut Store, config: Config) -> Result<Self> {
        config.validate()?;
        let layers = (0..config.num_hidden_layers)
            .map(|index| Layer::load(store, &config, index))
            .collect::<Result<_>>()?;
        let norm = vector(store, "model.norm.weight")?;
        let name = if config.tie_word_embeddings {
            "model.embed_tokens"
        } else {
            "lm_head"
        };
        let output = matrix(store, name, config.hidden_size)?;
        Ok(Self {
            config,
            layers,
            norm,
            output,
        })
    }

    fn forward(
        &self,
        store: &mut Store,
        work: &mut Workspace,
        session: &mut Session,
        token: u32,
    ) -> Result<Vec<f32>> {
        let config = &self.config;
        let width = config.head_width();
        let stride = config.hidden_size * 2;
        let start = token as usize * stride;
        let mut hidden = weights::decode(
            &store.read("/weights/model.embed_tokens.weight")?[start..start + stride],
        );

        for (index, layer) in self.layers.iter().enumerate() {
            let input = normalize(&hidden, &layer.input_norm, config.rms_norm_eps);
            let mut query = layer.query.apply(&input, work)?;
            let mut row = layer.key.apply(&input, work)?;
            for values in [&mut query, &mut row] {
                rotate(values, width, width, session.position, config.rope_theta);
            }
            row.extend(layer.value.apply(&input, work)?);
            session.append(store, index, &row)?;
            let attention = work.attention(
                &query,
                &session.history[index],
                session.position + 1,
                config.num_key_value_heads,
                width,
            )?;
            add(&mut hidden, &layer.output.apply(&attention, work)?);
            let input = normalize(&hidden, &layer.feed_forward_norm, config.rms_norm_eps);
            let middle = gated(
                &layer.gate.apply(&input, work)?,
                &layer.up.apply(&input, work)?,
            );
            add(&mut hidden, &layer.down.apply(&middle, work)?);
        }
        Ok(hidden)
    }
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Description {
    Dense(Config),
    Hybrid(Archive),
}

enum Decoder {
    Dense(Box<Dense>),
    Hybrid(Archive),
}

pub struct Model {
    decoder: Decoder,
    tokenizer: std::sync::Arc<Tokenizer>,
    store: Store,
    work: Workspace,
}

impl Model {
    pub fn load(mut store: Store) -> Result<Self> {
        let guard = store.lock("catalog")?;
        ensure!(store.contains("/model/published")?, "no published model");
        let description: Description = serde_json::from_slice(store.read("/model/config")?)?;
        let tokenizer = Tokenizer::from_bytes(store.read("/model/tokenizer")?)
            .map_err(anyhow::Error::from_boxed)?;
        drop(guard);
        let (decoder, maximum) = match description {
            Description::Dense(config) => {
                let maximum = config
                    .vocab_size
                    .max(config.hidden_size)
                    .max(config.intermediate_size);
                (
                    Decoder::Dense(Box::new(Dense::load(&mut store, config)?)),
                    maximum,
                )
            }
            Description::Hybrid(archive) => (Decoder::Hybrid(archive), 16384),
        };
        Ok(Self {
            decoder,
            store,
            tokenizer: std::sync::Arc::new(tokenizer),
            work: Workspace::new(maximum)?,
        })
    }

    fn step(&mut self, session: &mut Session, token: u32, predict: bool) -> Result<Vec<f32>> {
        let output = match &self.decoder {
            Decoder::Dense(model) => {
                let hidden = model.forward(&mut self.store, &mut self.work, session, token)?;
                if predict {
                    let normalized = normalize(&hidden, &model.norm, model.config.rms_norm_eps);
                    model.output.apply(&normalized, &mut self.work)?
                } else {
                    hidden
                }
            }
            Decoder::Hybrid(archive) => {
                let mut step = Step {
                    archive,
                    store: &mut self.store,
                    work: &mut self.work,
                    session,
                };
                let hidden = step.forward(token)?;
                if predict {
                    step.logits(&hidden)?
                } else {
                    hidden
                }
            }
        };
        session.advance(token);
        Ok(output)
    }

    pub fn hybrid(&self) -> bool {
        matches!(self.decoder, Decoder::Hybrid(_))
    }

    pub fn generate(
        &mut self,
        name: &str,
        prompt: &str,
        count: usize,
        mut sampler: Sampler,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Generation> {
        let encoded = self
            .tokenizer
            .encode(prompt, false)
            .map_err(anyhow::Error::from_boxed)?;
        let input = encoded.get_ids();
        let (context, vocabulary, layers, stride, stops) = match &self.decoder {
            Decoder::Dense(model) => {
                let config = &model.config;
                (
                    config.max_position_embeddings,
                    config.vocab_size,
                    config.num_hidden_layers,
                    config.cache_width() * 2,
                    [config.eos_token_id, config.bos_token_id],
                )
            }
            Decoder::Hybrid(_) => (1_048_576, 248320, 10, 1024, [248044, 248046]),
        };
        let capacity = input.len().checked_add(count).context("context overflow")?;
        ensure!(
            !input.is_empty()
                && count > 0
                && capacity <= context
                && input.iter().all(|&token| (token as usize) < vocabulary),
            "invalid prompt or context length"
        );
        let mut session = Session::start(
            &mut self.store,
            name,
            input,
            capacity,
            layers,
            stride,
            matches!(self.decoder, Decoder::Hybrid(_)),
        )?;
        let cached = session.position;
        emit("")?;
        for &token in &input[cached..input.len() - 1] {
            self.step(&mut session, token, false)?;
        }
        let mut token = input[input.len() - 1];
        let mut tokens = Vec::new();
        let tokenizer = self.tokenizer.clone();
        let mut stream = tokenizer.decode_stream(true);
        let mut text = String::new();
        let mut stopped = false;
        for _ in 0..count {
            let logits = self.step(&mut session, token, true)?;
            token = sampler.draw(&logits)?;
            tokens.push(token);
            if stops.contains(&token) {
                stopped = true;
                break;
            }
            if let Some(piece) = stream.step(token).map_err(anyhow::Error::from_boxed)? {
                emit(&piece)?;
                text.push_str(&piece);
            }
        }
        session.commit(&mut self.store)?;
        Ok(Generation {
            tokens,
            text,
            prompt_tokens: input.len(),
            cached,
            stopped,
        })
    }
}

#[derive(serde::Serialize)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
    pub cached: usize,
    pub stopped: bool,
}
