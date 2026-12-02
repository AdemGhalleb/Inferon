use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::env;
use std::fs;
use std::io::{self, BufRead, IsTerminal};
use std::process;
use std::vec;

/// One table of numbers from a safetensors file.
#[derive(Debug)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

#[derive(Default)]
struct LayerKvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ModelConfig {
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    n_positions: usize,
    n_inner: usize,
    vocab_size: usize,
}

struct GenerationContext {
    config: ModelConfig,
    caches: Vec<LayerKvCache>,
    sequence_length: usize,
    generated_tokens: usize,
}

struct PrefillOutput {
    logits: Vec<f32>,
    caches: Vec<LayerKvCache>,
}

impl GenerationContext {
    fn new(config: ModelConfig) -> anyhow::Result<Self> {
        if config.n_embd == 0
            || config.n_head == 0
            || !config.n_embd.is_multiple_of(config.n_head)
            || config.n_positions == 0
            || config.n_inner == 0
            || config.vocab_size == 0
        {
            anyhow::bail!("invalid model configuration for generation context");
        }
        Ok(Self {
            config,
            caches: (0..config.n_layer)
                .map(|_| LayerKvCache::default())
                .collect(),
            sequence_length: 0,
            generated_tokens: 0,
        })
    }

    fn initialize(
        &mut self,
        prompt_length: usize,
        output: PrefillOutput,
    ) -> anyhow::Result<Vec<f32>> {
        if self.sequence_length != 0 || self.generated_tokens != 0 {
            anyhow::bail!("generation context is already initialized");
        }
        if prompt_length == 0 || prompt_length > self.config.n_positions {
            anyhow::bail!("prompt length is outside the model context");
        }
        if output.logits.len() != self.config.vocab_size
            || output.caches.len() != self.config.n_layer
            || output.caches.iter().any(|cache| {
                cache.keys.len() != prompt_length
                    || cache.values.len() != prompt_length
                    || cache
                        .keys
                        .iter()
                        .chain(cache.values.iter())
                        .any(|row| row.len() != self.config.n_embd)
            })
        {
            anyhow::bail!("prefill output cache does not match the model configuration");
        }

        self.caches = output.caches;
        self.sequence_length = prompt_length;
        Ok(output.logits)
    }

    fn record_decoded_token(&mut self) -> anyhow::Result<()> {
        let next_length = self
            .sequence_length
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("sequence length overflow"))?;
        if self.sequence_length == 0 || next_length > self.config.n_positions {
            anyhow::bail!("decoded token exceeds the model context");
        }
        if self.caches.iter().any(|cache| {
            cache.keys.len() != next_length
                || cache.values.len() != next_length
                || cache
                    .keys
                    .iter()
                    .chain(cache.values.iter())
                    .any(|row| row.len() != self.config.n_embd)
        }) {
            anyhow::bail!("decoded token cache does not match the next sequence position");
        }
        self.sequence_length = next_length;
        Ok(())
    }

    fn record_generated_token(&mut self) -> anyhow::Result<()> {
        if self.sequence_length == 0 {
            anyhow::bail!("generation context has not been initialized");
        }
        self.generated_tokens = self
            .generated_tokens
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("generated token count overflow"))?;
        Ok(())
    }
}

struct GenerationOptions<'a> {
    max_new_tokens: usize,
    eos_token_id: Option<usize>,
    sampling: Option<(f64, f64)>,
    repetition_penalty: f64,
    random_values: &'a [f64],
}

struct InferenceRuntime<'a> {
    tensors: &'a HashMap<String, Tensor>,
    config: ModelConfig,
}

impl<'a> InferenceRuntime<'a> {
    fn new(tensors: &'a HashMap<String, Tensor>, config: ModelConfig) -> Self {
        Self { tensors, config }
    }

    fn validate_context(&self, context: &GenerationContext) -> anyhow::Result<()> {
        if context.config != self.config {
            anyhow::bail!("generation context does not match the runtime model configuration");
        }
        Ok(())
    }

    fn prefill(
        &self,
        context: &mut GenerationContext,
        tokens: &[usize],
    ) -> anyhow::Result<Vec<f32>> {
        self.validate_context(context)?;
        context.initialize(tokens.len(), prefill(tokens, self.tensors, self.config)?)
    }

    fn decode(&self, context: &mut GenerationContext, token: usize) -> anyhow::Result<Vec<f32>> {
        self.validate_context(context)?;
        if context.sequence_length == 0 {
            anyhow::bail!("generation context has not been initialized");
        }
        let logits = decode_token(
            token,
            context.sequence_length,
            self.tensors,
            self.config,
            &mut context.caches,
        )?;
        context.record_decoded_token()?;
        Ok(logits)
    }

    fn generate(
        &self,
        context: &mut GenerationContext,
        prompt: &[usize],
        options: GenerationOptions<'_>,
    ) -> anyhow::Result<Vec<usize>> {
        self.validate_context(context)?;
        if !options.repetition_penalty.is_finite() || options.repetition_penalty < 1.0 {
            anyhow::bail!("repetition_penalty must be a finite number greater than or equal to 1");
        }
        let total_length = prompt
            .len()
            .checked_add(options.max_new_tokens)
            .ok_or_else(|| anyhow::anyhow!("sequence length overflow"))?;
        if total_length > self.config.n_positions {
            anyhow::bail!(
                "prompt and generated tokens need {total_length} positions, exceeding n_positions={}",
                self.config.n_positions
            );
        }
        if options.max_new_tokens > 0 && prompt.is_empty() {
            anyhow::bail!("input IDs must not be empty when generating tokens");
        }
        if options.sampling.is_some() && options.random_values.len() < options.max_new_tokens {
            anyhow::bail!(
                "sampling requires {} random values, received {}",
                options.max_new_tokens,
                options.random_values.len()
            );
        }
        if options
            .eos_token_id
            .is_some_and(|token_id| token_id >= self.config.vocab_size)
        {
            anyhow::bail!(
                "eos_token_id is outside vocab_size={}",
                self.config.vocab_size
            );
        }
        if options.max_new_tokens == 0 {
            return Ok(Vec::new());
        }

        let mut scores = self.prefill(context, prompt)?;
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        for step in 0..options.max_new_tokens {
            let next_id = if let Some((temperature, top_p)) = options.sampling {
                let mut previous_ids = prompt.to_vec();
                previous_ids.extend_from_slice(&generated);
                sample_next_token_with_repetition_penalty(
                    &scores,
                    temperature,
                    top_p,
                    options.repetition_penalty,
                    &previous_ids,
                    options.random_values[step],
                )?
            } else {
                if scores.is_empty() || scores.iter().any(|score| !score.is_finite()) {
                    anyhow::bail!("model produced empty or non-finite logits");
                }
                let mut penalized_scores = scores.clone();
                let mut previous_ids = prompt.to_vec();
                previous_ids.extend_from_slice(&generated);
                apply_repetition_penalty(
                    &mut penalized_scores,
                    options.repetition_penalty,
                    &previous_ids,
                );
                let mut best_id = 0;
                for token_id in 1..penalized_scores.len() {
                    if penalized_scores[token_id] > penalized_scores[best_id] {
                        best_id = token_id;
                    }
                }
                best_id
            };
            generated.push(next_id);
            context.record_generated_token()?;
            if options.eos_token_id == Some(next_id) {
                break;
            }
            if step + 1 < options.max_new_tokens {
                scores = self.decode(context, next_id)?;
            }
        }
        Ok(generated)
    }
}

/// Reads every tensor in a safetensors file, with all of its numbers.
fn load_tensors(path: &str) -> anyhow::Result<HashMap<String, Tensor>> {
    let file = fs::read(path).map_err(|error| anyhow::anyhow!("failed to read {path}: {error}"))?;
    if file.len() < 8 {
        anyhow::bail!("invalid safetensors file {path}: missing header length");
    }
    let header_len = u64::from_le_bytes(file[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| anyhow::anyhow!("invalid safetensors header length"))?;
    if header_end > file.len() {
        anyhow::bail!("invalid safetensors file {path}: truncated header");
    }
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&file[8..header_end])
            .map_err(|error| anyhow::anyhow!("invalid safetensors header in {path}: {error}"))?;
    let data = &file[header_end..];

    let mut tensors = HashMap::new();
    for (name, info) in &header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("tensor {name} has no dtype"))?
            .to_string();
        let shape: Vec<u64> = info["shape"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("tensor {name} has no shape"))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .ok_or_else(|| anyhow::anyhow!("tensor {name} has invalid shape"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let offsets = info["data_offsets"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("tensor {name} has no data_offsets"))?;
        if offsets.len() != 2 {
            anyhow::bail!("tensor {name} has invalid data_offsets");
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("tensor {name} has invalid data_offsets"))?
            as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("tensor {name} has invalid data_offsets"))?
            as usize;
        let byte_values = data
            .get(start..end)
            .ok_or_else(|| anyhow::anyhow!("tensor {name} data offsets are out of bounds"))?;
        if byte_values.len() % 4 != 0 {
            anyhow::bail!("tensor {name} byte length is not aligned to 4 bytes");
        }
        let values: Vec<f32> = byte_values
            .chunks_exact(4)
            .map(|chunk| -> anyhow::Result<f32> {
                let bits = u32::from_le_bytes(chunk.try_into().unwrap());
                Ok(match dtype.as_str() {
                    "F32" => f32::from_bits(bits),
                    "I32" => bits as i32 as f32,
                    _ => anyhow::bail!("tensor {name} in {path} has unsupported dtype {dtype}"),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let element_count: u64 = shape.iter().product();
        if values.len() != element_count as usize {
            anyhow::bail!(
                "tensor {name} shape expects {element_count} values, found {}",
                values.len()
            );
        }
        tensors.insert(
            name.clone(),
            Tensor {
                dtype,
                shape,
                values,
            },
        );
    }
    Ok(tensors)
}

fn embed(ids: &[usize], wte: &Tensor, wpe: &Tensor) -> Vec<Vec<f32>> {
    let mut res = Vec::new();
    let embed_dim = wte.shape[1] as usize;

    for (i, &id) in ids.iter().enumerate() {
        let token_start = id * embed_dim;
        let position_start = i * embed_dim;

        let mut embedding = vec![0.0; embed_dim];

        for j in 0..embed_dim {
            let token_value = wte.values[token_start + j];
            let position_value = wpe.values[position_start + j];

            embedding[j] = token_value + position_value;
        }

        res.push(embedding);
    }

    res
}

fn tensor_2d<'a>(
    tensors: &'a HashMap<String, Tensor>,
    name: &str,
    rows: usize,
    cols: usize,
) -> anyhow::Result<&'a Tensor> {
    let tensor = tensors
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
    if tensor.dtype != "F32" {
        anyhow::bail!("tensor {name} must have dtype F32");
    }
    if tensor.shape != vec![rows as u64, cols as u64] {
        anyhow::bail!(
            "tensor {name} has shape {:?}, expected [{rows}, {cols}]",
            tensor.shape
        );
    }
    Ok(tensor)
}

fn tensor_1d<'a>(
    tensors: &'a HashMap<String, Tensor>,
    name: &str,
    len: usize,
) -> anyhow::Result<&'a Tensor> {
    let tensor = tensors
        .get(name)
        .ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
    if tensor.dtype != "F32" {
        anyhow::bail!("tensor {name} must have dtype F32");
    }
    if tensor.shape != vec![len as u64] {
        anyhow::bail!(
            "tensor {name} has shape {:?}, expected [{len}]",
            tensor.shape
        );
    }
    Ok(tensor)
}

fn linear(input: &[Vec<f32>], weight: &Tensor, bias: &Tensor) -> anyhow::Result<Vec<Vec<f32>>> {
    if weight.shape.len() != 2 {
        anyhow::bail!("weight must be a 2D tensor");
    }
    if weight.dtype != "F32" || bias.dtype != "F32" {
        anyhow::bail!("weight and bias must have dtype F32");
    }
    let input_dim = weight.shape[0] as usize;
    let output_dim = weight.shape[1] as usize;
    if weight.values.len() != input_dim * output_dim {
        anyhow::bail!("weight tensor has inconsistent dimensions");
    }
    if bias.shape.len() != 1 {
        anyhow::bail!("bias must be a 1D tensor");
    }
    if bias.shape != vec![output_dim as u64] {
        anyhow::bail!("bias has shape {:?}, expected [{output_dim}]", bias.shape);
    }
    if bias.values.len() != output_dim {
        anyhow::bail!("bias tensor has inconsistent dimensions");
    }
    let mut output = Vec::with_capacity(input.len());
    for row in input {
        if row.len() != input_dim {
            anyhow::bail!(
                "input embedding dimension is {}, expected {input_dim}",
                row.len()
            );
        }
        let mut projected = Vec::with_capacity(output_dim);
        for col in 0..output_dim {
            let mut value = bias.values[col];
            for (row_idx, &input_value) in row.iter().enumerate() {
                value += input_value * weight.values[row_idx * output_dim + col];
            }
            projected.push(value);
        }
        output.push(projected);
    }
    Ok(output)
}

fn softmax(scores: &mut [f32]) {
    if scores.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &score in scores.iter() {
        if score.is_finite() && score > max {
            max = score;
        }
    }
    if !max.is_finite() {
        for score in scores.iter_mut() {
            *score = 0.0;
        }
        return;
    }
    let mut sum = 0.0_f32;
    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        sum += *score;
    }
    if sum.is_finite() && sum > 0.0 {
        for score in scores.iter_mut() {
            *score /= sum;
        }
    }
}

fn attention(
    input: &[Vec<f32>],
    n_embd: usize,
    n_head: usize,
    c_attn_weight: &Tensor,
    c_attn_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
) -> anyhow::Result<Vec<Vec<f32>>> {
    attention_with_cache(
        input,
        n_embd,
        n_head,
        c_attn_weight,
        c_attn_bias,
        c_proj_weight,
        c_proj_bias,
        &mut LayerKvCache::default(),
    )
}

fn attention_with_cache(
    input: &[Vec<f32>],
    n_embd: usize,
    n_head: usize,
    c_attn_weight: &Tensor,
    c_attn_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
    cache: &mut LayerKvCache,
) -> anyhow::Result<Vec<Vec<f32>>> {
    if n_head == 0 {
        anyhow::bail!("n_head must be positive");
    }
    if n_embd % n_head != 0 {
        anyhow::bail!("n_embd ({n_embd}) must be divisible by n_head ({n_head})");
    }

    let qkv = linear(input, c_attn_weight, c_attn_bias)?;
    if cache.keys.len() != cache.values.len()
        || cache
            .keys
            .iter()
            .chain(cache.values.iter())
            .any(|row| row.len() != n_embd)
    {
        anyhow::bail!("key/value cache has inconsistent dimensions");
    }

    let cached_len = cache.keys.len();
    for row in &qkv {
        cache.keys.push(row[n_embd..2 * n_embd].to_vec());
        cache.values.push(row[2 * n_embd..3 * n_embd].to_vec());
    }

    let head_dim = n_embd / n_head;
    let mut context = vec![vec![0.0_f32; n_embd]; input.len()];

    for head in 0..n_head {
        let head_start = head * head_dim;
        let scale = (head_dim as f32).sqrt();
        for query_pos in 0..input.len() {
            let last_key_pos = cached_len + query_pos;
            let mut scores = vec![f32::NEG_INFINITY; last_key_pos + 1];
            for key_pos in 0..=last_key_pos {
                let mut score = 0.0_f32;
                for dim in 0..head_dim {
                    let q = qkv[query_pos][head_start + dim];
                    let k = cache.keys[key_pos][head_start + dim];
                    score += q * k;
                }
                scores[key_pos] = score / scale;
            }

            softmax(&mut scores);
            for dim in 0..head_dim {
                let mut value = 0.0_f32;
                for key_pos in 0..=last_key_pos {
                    let v = cache.values[key_pos][head_start + dim];
                    value += scores[key_pos] * v;
                }
                context[query_pos][head_start + dim] = value;
            }
        }
    }

    linear(&context, c_proj_weight, c_proj_bias)
}

fn gelu(value: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    0.5 * value * (1.0 + (SQRT_2_OVER_PI * (value + 0.044715 * value * value * value)).tanh())
}

fn mlp(
    input: &[Vec<f32>],
    n_embd: usize,
    c_fc_weight: &Tensor,
    c_fc_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
) -> anyhow::Result<Vec<Vec<f32>>> {
    if n_embd == 0 {
        anyhow::bail!("embedding dimension must be positive");
    }

    let hidden = linear(input, c_fc_weight, c_fc_bias)?;
    let n_inner = c_fc_weight.shape[1] as usize;
    let mut activated = Vec::with_capacity(hidden.len());
    for row in hidden {
        if row.len() != n_inner {
            anyhow::bail!("MLP hidden dimension does not match c_fc.weight");
        }
        activated.push(row.into_iter().map(gelu).collect());
    }

    linear(&activated, c_proj_weight, c_proj_bias)
}

fn logits(
    input: &[Vec<f32>],
    n_embd: usize,
    wte: &Tensor,
    ln_f_weight: &Tensor,
    ln_f_bias: &Tensor,
) -> anyhow::Result<Vec<Vec<f32>>> {
    if n_embd == 0 {
        anyhow::bail!("embedding dimension must be positive");
    }
    if wte.dtype != "F32" || wte.shape.len() != 2 || wte.shape[1] != n_embd as u64 {
        anyhow::bail!("wte.weight must be an F32 tensor with shape [vocab_size, {n_embd}]");
    }
    let vocab_size = usize::try_from(wte.shape[0])
        .map_err(|_| anyhow::anyhow!("vocabulary size is too large"))?;
    let expected_wte_values = vocab_size
        .checked_mul(n_embd)
        .ok_or_else(|| anyhow::anyhow!("wte.weight dimensions overflow"))?;
    if wte.values.len() != expected_wte_values {
        anyhow::bail!("wte.weight has inconsistent dimensions");
    }
    if ln_f_weight.dtype != "F32"
        || ln_f_weight.shape != vec![n_embd as u64]
        || ln_f_weight.values.len() != n_embd
    {
        anyhow::bail!("ln_f.weight must be an F32 tensor with shape [{n_embd}]");
    }
    if ln_f_bias.dtype != "F32"
        || ln_f_bias.shape != vec![n_embd as u64]
        || ln_f_bias.values.len() != n_embd
    {
        anyhow::bail!("ln_f.bias must be an F32 tensor with shape [{n_embd}]");
    }

    let mut output = Vec::with_capacity(input.len());
    for row in input {
        if row.len() != n_embd {
            anyhow::bail!(
                "input embedding dimension is {}, expected {n_embd}",
                row.len()
            );
        }
        let normalized = layer_norm(row, ln_f_weight, ln_f_bias);
        let mut row_logits = Vec::with_capacity(vocab_size);
        for token_id in 0..vocab_size {
            let token_start = token_id * n_embd;
            let mut value = 0.0_f32;
            for dim in 0..n_embd {
                value += normalized[dim] * wte.values[token_start + dim];
            }
            row_logits.push(value);
        }
        output.push(row_logits);
    }
    Ok(output)
}

fn read_config(path: &str) -> anyhow::Result<(usize, usize, usize, usize)> {
    let config: serde_json::Value = serde_json::from_slice(
        &fs::read(path)
            .map_err(|error| anyhow::anyhow!("failed to read config {path}: {error}"))?,
    )
    .map_err(|error| anyhow::anyhow!("invalid config JSON in {path}: {error}"))?;
    let field = |name: &str| {
        config[name]
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| {
                anyhow::anyhow!("config {path} field {name} must be a nonnegative integer")
            })
    };
    Ok((
        field("n_embd")?,
        field("n_head")?,
        field("n_layer")?,
        field("n_positions")?,
    ))
}

fn require_attention_tensors(
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    n_embd: usize,
) -> anyhow::Result<(&Tensor, &Tensor, &Tensor, &Tensor)> {
    let prefix = format!("h.{layer}.attn.");
    let c_attn_weight = tensor_2d(
        tensors,
        &format!("{prefix}c_attn.weight"),
        n_embd,
        3 * n_embd,
    )?;
    let c_attn_bias = tensor_1d(tensors, &format!("{prefix}c_attn.bias"), 3 * n_embd)?;
    let c_proj_weight = tensor_2d(tensors, &format!("{prefix}c_proj.weight"), n_embd, n_embd)?;
    let c_proj_bias = tensor_1d(tensors, &format!("{prefix}c_proj.bias"), n_embd)?;
    Ok((c_attn_weight, c_attn_bias, c_proj_weight, c_proj_bias))
}

fn read_n_inner(config_path: &str, n_embd: usize) -> anyhow::Result<usize> {
    let config: serde_json::Value = serde_json::from_slice(
        &fs::read(config_path)
            .map_err(|error| anyhow::anyhow!("failed to read config {config_path}: {error}"))?,
    )
    .map_err(|error| anyhow::anyhow!("invalid config JSON in {config_path}: {error}"))?;
    match config.get("n_inner") {
        Some(value) if !value.is_null() => {
            value.as_u64().map(|inner| inner as usize).ok_or_else(|| {
                anyhow::anyhow!("config {config_path} field n_inner must be a nonnegative integer")
            })
        }
        _ => n_embd
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("n_inner overflow")),
    }
}

fn read_vocab_size(config_path: &str) -> anyhow::Result<usize> {
    let config: serde_json::Value = serde_json::from_slice(
        &fs::read(config_path)
            .map_err(|error| anyhow::anyhow!("failed to read config {config_path}: {error}"))?,
    )
    .map_err(|error| anyhow::anyhow!("invalid config JSON in {config_path}: {error}"))?;
    let vocab_size = config["vocab_size"]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            anyhow::anyhow!("config {config_path} field vocab_size must be a nonnegative integer")
        })?;
    if vocab_size == 0 {
        anyhow::bail!("config {config_path} field vocab_size must be positive");
    }
    Ok(vocab_size)
}

fn require_logits_tensors(
    tensors: &HashMap<String, Tensor>,
    n_embd: usize,
    vocab_size: usize,
) -> anyhow::Result<(&Tensor, &Tensor, &Tensor)> {
    let wte = tensor_2d(tensors, "wte.weight", vocab_size, n_embd)?;
    let ln_f_weight = tensor_1d(tensors, "ln_f.weight", n_embd)?;
    let ln_f_bias = tensor_1d(tensors, "ln_f.bias", n_embd)?;
    Ok((wte, ln_f_weight, ln_f_bias))
}

fn require_mlp_tensors(
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    n_embd: usize,
    n_inner: usize,
) -> anyhow::Result<(&Tensor, &Tensor, &Tensor, &Tensor)> {
    let prefix = format!("h.{layer}.mlp.");
    let c_fc_weight = tensor_2d(tensors, &format!("{prefix}c_fc.weight"), n_embd, n_inner)?;
    let c_fc_bias = tensor_1d(tensors, &format!("{prefix}c_fc.bias"), n_inner)?;
    let c_proj_weight = tensor_2d(tensors, &format!("{prefix}c_proj.weight"), n_inner, n_embd)?;
    let c_proj_bias = tensor_1d(tensors, &format!("{prefix}c_proj.bias"), n_embd)?;
    Ok((c_fc_weight, c_fc_bias, c_proj_weight, c_proj_bias))
}

#[cfg(test)]
fn transformer_block(
    input: &Tensor,
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    n_embd: usize,
    n_head: usize,
    n_inner: usize,
) -> anyhow::Result<Tensor> {
    transformer_block_internal(input, tensors, layer, n_embd, n_head, n_inner, None)
}

fn transformer_block_with_cache(
    input: &Tensor,
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    n_embd: usize,
    n_head: usize,
    n_inner: usize,
    cache: &mut LayerKvCache,
) -> anyhow::Result<Tensor> {
    transformer_block_internal(input, tensors, layer, n_embd, n_head, n_inner, Some(cache))
}

fn transformer_block_internal(
    input: &Tensor,
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    n_embd: usize,
    n_head: usize,
    n_inner: usize,
    mut cache: Option<&mut LayerKvCache>,
) -> anyhow::Result<Tensor> {
    let (c_attn_weight, c_attn_bias, c_proj_weight, c_proj_bias) =
        require_attention_tensors(tensors, layer, n_embd)?;
    let ln_1_weight = tensor_1d(tensors, &format!("h.{layer}.ln_1.weight"), n_embd)?;
    let ln_1_bias = tensor_1d(tensors, &format!("h.{layer}.ln_1.bias"), n_embd)?;
    let mut output = block_internal(
        input,
        n_embd,
        n_head,
        c_attn_weight,
        c_attn_bias,
        c_proj_weight,
        c_proj_bias,
        ln_1_weight,
        ln_1_bias,
        cache.as_deref_mut(),
    )?;

    let (c_fc_weight, c_fc_bias, c_mlp_proj_weight, c_mlp_proj_bias) =
        require_mlp_tensors(tensors, layer, n_embd, n_inner)?;
    let ln_2_weight = tensor_1d(tensors, &format!("h.{layer}.ln_2.weight"), n_embd)?;
    let ln_2_bias = tensor_1d(tensors, &format!("h.{layer}.ln_2.bias"), n_embd)?;
    let normalized: Vec<Vec<f32>> = output
        .values
        .chunks_exact(n_embd)
        .map(|row| layer_norm(row, ln_2_weight, ln_2_bias))
        .collect();
    let mlp_output = mlp(
        &normalized,
        n_embd,
        c_fc_weight,
        c_fc_bias,
        c_mlp_proj_weight,
        c_mlp_proj_bias,
    )?;
    if mlp_output.len() != normalized.len() || mlp_output.iter().any(|row| row.len() != n_embd) {
        anyhow::bail!("MLP output shape does not match block input shape");
    }
    for (value, residual) in output
        .values
        .iter_mut()
        .zip(mlp_output.into_iter().flatten())
    {
        *value += residual;
    }
    Ok(output)
}

#[cfg(test)]
fn sequence_logits(
    ids: &[usize],
    tensors: &HashMap<String, Tensor>,
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    n_positions: usize,
    n_inner: usize,
    vocab_size: usize,
) -> anyhow::Result<Vec<f32>> {
    if ids.is_empty() {
        anyhow::bail!("input IDs must not be empty");
    }
    if ids.len() > n_positions {
        anyhow::bail!(
            "input has {} positions, exceeding n_positions={n_positions}",
            ids.len()
        );
    }
    if n_embd == 0 {
        anyhow::bail!("embedding dimension must be positive");
    }
    if n_inner == 0 {
        anyhow::bail!("n_inner must be positive");
    }

    let wte = tensor_2d(tensors, "wte.weight", vocab_size, n_embd)?;
    let wpe = tensor_2d(tensors, "wpe.weight", n_positions, n_embd)?;
    for (position, &id) in ids.iter().enumerate() {
        if id >= vocab_size {
            anyhow::bail!(
                "token ID {id} at position {position} is outside vocab_size={vocab_size}"
            );
        }
    }

    let mut rows = embed(ids, wte, wpe);
    for layer in 0..n_layer {
        let input = Tensor {
            dtype: "F32".to_string(),
            shape: vec![rows.len() as u64, n_embd as u64],
            values: rows.into_iter().flatten().collect(),
        };
        let output = transformer_block(&input, tensors, layer, n_embd, n_head, n_inner)?;
        rows = output
            .values
            .chunks_exact(n_embd)
            .map(|row| row.to_vec())
            .collect();
    }

    let (wte, ln_f_weight, ln_f_bias) = require_logits_tensors(tensors, n_embd, vocab_size)?;
    let all_logits = logits(&rows, n_embd, wte, ln_f_weight, ln_f_bias)?;
    all_logits
        .into_iter()
        .last()
        .ok_or_else(|| anyhow::anyhow!("model produced no logits"))
}

fn sequence_logits_with_cache(
    ids: &[usize],
    position_offset: usize,
    tensors: &HashMap<String, Tensor>,
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    n_positions: usize,
    n_inner: usize,
    vocab_size: usize,
    caches: &mut [LayerKvCache],
) -> anyhow::Result<Vec<f32>> {
    if ids.is_empty() {
        anyhow::bail!("input IDs must not be empty");
    }
    let end_position = position_offset
        .checked_add(ids.len())
        .ok_or_else(|| anyhow::anyhow!("sequence length overflow"))?;
    if end_position > n_positions {
        anyhow::bail!("input has {end_position} positions, exceeding n_positions={n_positions}");
    }
    if caches.len() != n_layer {
        anyhow::bail!(
            "key/value cache has {} layers, expected {n_layer}",
            caches.len()
        );
    }
    if caches
        .iter()
        .any(|cache| cache.keys.len() != position_offset || cache.values.len() != position_offset)
    {
        anyhow::bail!("key/value cache length does not match position offset");
    }
    if n_embd == 0 {
        anyhow::bail!("embedding dimension must be positive");
    }
    if n_inner == 0 {
        anyhow::bail!("n_inner must be positive");
    }

    let wte = tensor_2d(tensors, "wte.weight", vocab_size, n_embd)?;
    let wpe = tensor_2d(tensors, "wpe.weight", n_positions, n_embd)?;
    let mut rows = Vec::with_capacity(ids.len());
    for (offset, &id) in ids.iter().enumerate() {
        if id >= vocab_size {
            anyhow::bail!(
                "token ID {id} at position {} is outside vocab_size={vocab_size}",
                position_offset + offset
            );
        }
        let token_start = id * n_embd;
        let position_start = (position_offset + offset) * n_embd;
        rows.push(
            (0..n_embd)
                .map(|dim| wte.values[token_start + dim] + wpe.values[position_start + dim])
                .collect::<Vec<_>>(),
        );
    }

    for (layer, cache) in caches.iter_mut().enumerate() {
        let input = Tensor {
            dtype: "F32".to_string(),
            shape: vec![rows.len() as u64, n_embd as u64],
            values: rows.into_iter().flatten().collect(),
        };
        let output =
            transformer_block_with_cache(&input, tensors, layer, n_embd, n_head, n_inner, cache)?;
        rows = output
            .values
            .chunks_exact(n_embd)
            .map(|row| row.to_vec())
            .collect();
    }

    let (wte, ln_f_weight, ln_f_bias) = require_logits_tensors(tensors, n_embd, vocab_size)?;
    logits(&rows, n_embd, wte, ln_f_weight, ln_f_bias)?
        .into_iter()
        .last()
        .ok_or_else(|| anyhow::anyhow!("model produced no logits"))
}

fn prefill(
    ids: &[usize],
    tensors: &HashMap<String, Tensor>,
    config: ModelConfig,
) -> anyhow::Result<PrefillOutput> {
    let mut caches: Vec<LayerKvCache> = (0..config.n_layer)
        .map(|_| LayerKvCache::default())
        .collect();
    let logits = sequence_logits_with_cache(
        ids,
        0,
        tensors,
        config.n_embd,
        config.n_head,
        config.n_layer,
        config.n_positions,
        config.n_inner,
        config.vocab_size,
        &mut caches,
    )?;
    Ok(PrefillOutput { logits, caches })
}

fn decode_token(
    token: usize,
    position: usize,
    tensors: &HashMap<String, Tensor>,
    config: ModelConfig,
    caches: &mut [LayerKvCache],
) -> anyhow::Result<Vec<f32>> {
    sequence_logits_with_cache(
        std::slice::from_ref(&token),
        position,
        tensors,
        config.n_embd,
        config.n_head,
        config.n_layer,
        config.n_positions,
        config.n_inner,
        config.vocab_size,
        caches,
    )
}

#[cfg(test)]
fn sample_next_token(
    scores: &[f32],
    temperature: f64,
    top_p: f64,
    random_value: f64,
) -> anyhow::Result<usize> {
    sample_next_token_with_repetition_penalty(scores, temperature, top_p, 1.0, &[], random_value)
}

fn apply_repetition_penalty(scores: &mut [f32], repetition_penalty: f64, previous_ids: &[usize]) {
    if repetition_penalty == 1.0 {
        return;
    }

    let mut penalized = HashSet::new();
    for &token_id in previous_ids {
        if !penalized.insert(token_id) {
            continue;
        }
        let Some(score) = scores.get_mut(token_id) else {
            continue;
        };
        if *score > 0.0 {
            *score /= repetition_penalty as f32;
        } else if *score < 0.0 {
            *score *= repetition_penalty as f32;
        }
    }
}

fn generate_sampling_values(count: usize) -> Vec<f64> {
    let mut state = 0x4d595df4d0f33173u64;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        })
        .collect()
}

fn sample_next_token_with_repetition_penalty(
    scores: &[f32],
    temperature: f64,
    top_p: f64,
    repetition_penalty: f64,
    previous_ids: &[usize],
    random_value: f64,
) -> anyhow::Result<usize> {
    if scores.is_empty() || scores.iter().any(|score| !score.is_finite()) {
        anyhow::bail!("model produced empty or non-finite logits");
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        anyhow::bail!("temperature must be finite and greater than zero");
    }
    if !top_p.is_finite() || !(0.0 < top_p && top_p <= 1.0) {
        anyhow::bail!("top_p must be in the range (0, 1]");
    }
    if !repetition_penalty.is_finite() || repetition_penalty < 1.0 {
        anyhow::bail!("repetition_penalty must be a finite number greater than or equal to 1");
    }
    if !random_value.is_finite() || !(0.0..=1.0).contains(&random_value) {
        anyhow::bail!("sampling input must be a number between 0 and 1");
    }

    let mut penalized_scores = scores.to_vec();
    apply_repetition_penalty(&mut penalized_scores, repetition_penalty, previous_ids);

    let maximum = penalized_scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probabilities: Vec<f64> = penalized_scores
        .iter()
        .map(|&score| ((score as f64 - maximum) / temperature).exp())
        .collect();
    let denominator: f64 = probabilities.iter().sum();
    if !denominator.is_finite() || denominator <= 0.0 {
        anyhow::bail!("could not normalize model logits");
    }
    for probability in &mut probabilities {
        *probability /= denominator;
    }

    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&left, &right| {
        probabilities[right]
            .total_cmp(&probabilities[left])
            .then_with(|| left.cmp(&right))
    });

    let mut kept = Vec::new();
    let mut cumulative_probability = 0.0;
    for token_id in order {
        kept.push((token_id, probabilities[token_id]));
        cumulative_probability += probabilities[token_id];
        if cumulative_probability >= top_p {
            break;
        }
    }

    let kept_total: f64 = kept.iter().map(|(_, probability)| probability).sum();
    if !kept_total.is_finite() || kept_total <= 0.0 {
        anyhow::bail!("top_p filtering removed all probability mass");
    }
    let last_token = kept
        .last()
        .map(|(token_id, _)| *token_id)
        .ok_or_else(|| anyhow::anyhow!("top_p filtering removed all tokens"))?;
    let mut cumulative_probability = 0.0;
    for (token_id, probability) in kept {
        cumulative_probability += probability / kept_total;
        if cumulative_probability > random_value {
            return Ok(token_id);
        }
    }

    // The final bucket handles a random value of exactly 1 and rounding at the boundary.
    Ok(last_token)
}

#[cfg(test)]
fn decode(
    ids: &[usize],
    count: usize,
    tensors: &HashMap<String, Tensor>,
    config: ModelConfig,
    sampling: Option<(f64, f64)>,
    random_values: &[f64],
) -> anyhow::Result<Vec<usize>> {
    let mut context = GenerationContext::new(config)?;
    InferenceRuntime::new(tensors, config).generate(
        &mut context,
        ids,
        GenerationOptions {
            max_new_tokens: count,
            eos_token_id: None,
            sampling,
            repetition_penalty: 1.0,
            random_values,
        },
    )
}

fn layer_norm(input: &[f32], weight: &Tensor, bias: &Tensor) -> Vec<f32> {
    let epsilon = 1e-5;
    let mean: f32 = input.iter().sum::<f32>() / input.len() as f32;
    let variance: f32 = input.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / input.len() as f32;
    let std_dev = (variance + epsilon).sqrt();

    input
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let normalized = (x - mean) / std_dev;
            normalized * weight.values[i] + bias.values[i]
        })
        .collect()
}
#[cfg(test)]
fn block(
    input: &Tensor,
    n_embd: usize,
    n_head: usize,
    c_attn_weight: &Tensor,
    c_attn_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
    ln_1_weight: &Tensor,
    ln_1_bias: &Tensor,
) -> anyhow::Result<Tensor> {
    block_internal(
        input,
        n_embd,
        n_head,
        c_attn_weight,
        c_attn_bias,
        c_proj_weight,
        c_proj_bias,
        ln_1_weight,
        ln_1_bias,
        None,
    )
}

fn block_internal(
    input: &Tensor,
    n_embd: usize,
    n_head: usize,
    c_attn_weight: &Tensor,
    c_attn_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
    ln_1_weight: &Tensor,
    ln_1_bias: &Tensor,
    cache: Option<&mut LayerKvCache>,
) -> anyhow::Result<Tensor> {
    // 1. Validate the input tensor.
    if input.shape.len() != 2 {
        anyhow::bail!("input must be a 2D tensor");
    }

    if n_embd == 0 {
        anyhow::bail!("embedding dimension must be positive");
    }
    if input.shape[1] != n_embd as u64 {
        anyhow::bail!("invalid embedding dimension");
    }

    let n_tokens = usize::try_from(input.shape[0])
        .map_err(|_| anyhow::anyhow!("input sequence dimension is too large"))?;
    if n_tokens == 0 {
        anyhow::bail!("input sequence must not be empty");
    }

    let expected_values = n_tokens
        .checked_mul(n_embd)
        .ok_or_else(|| anyhow::anyhow!("input dimensions overflow"))?;
    if input.values.len() != expected_values {
        anyhow::bail!("input tensor has inconsistent dimensions");
    }
    if n_head == 0 {
        anyhow::bail!("n_head must be positive");
    }
    if n_embd % n_head != 0 {
        anyhow::bail!("n_embd ({n_embd}) must be divisible by n_head ({n_head})");
    }
    if ln_1_weight.shape != vec![n_embd as u64]
        || ln_1_weight.values.len() != n_embd
        || ln_1_weight.dtype != "F32"
    {
        anyhow::bail!("ln_1_weight must be a F32 tensor with shape [{n_embd}]");
    }
    if ln_1_bias.shape != vec![n_embd as u64]
        || ln_1_bias.values.len() != n_embd
        || ln_1_bias.dtype != "F32"
    {
        anyhow::bail!("ln_1_bias must be a F32 tensor with shape [{n_embd}]");
    }

    // 2. Apply LayerNorm independently to each token.
    let mut normalized_input = Tensor {
        dtype: input.dtype.clone(),
        shape: input.shape.clone(),
        values: vec![0.0; input.values.len()],
    };

    for i in 0..n_tokens {
        let start = i * n_embd;
        let end = start + n_embd;

        let row = &input.values[start..end];

        let normalized = layer_norm(row, ln_1_weight, ln_1_bias);

        normalized_input.values[start..end].copy_from_slice(&normalized);
    }

    // 3. Convert the normalized tensor into rows for attention.
    let normalized_rows: Vec<Vec<f32>> = normalized_input
        .values
        .chunks_exact(n_embd)
        .map(|row| row.to_vec())
        .collect();

    // 4. Apply causal multi-head attention to the entire sequence.
    let attention_output = match cache {
        Some(cache) => attention_with_cache(
            &normalized_rows,
            n_embd,
            n_head,
            c_attn_weight,
            c_attn_bias,
            c_proj_weight,
            c_proj_bias,
            cache,
        )?,
        None => attention(
            &normalized_rows,
            n_embd,
            n_head,
            c_attn_weight,
            c_attn_bias,
            c_proj_weight,
            c_proj_bias,
        )?,
    };

    // 5. Validate attention output dimensions.
    if attention_output.len() != n_tokens || attention_output.iter().any(|row| row.len() != n_embd)
    {
        anyhow::bail!("attention output shape does not match input shape");
    }

    // 6. Flatten attention output.
    let attention_values: Vec<f32> = attention_output.into_iter().flatten().collect();

    // 7. Residual connection: original input + attention output.
    let output_values: Vec<f32> = input
        .values
        .iter()
        .zip(attention_values.iter())
        .map(|(&original, &attended)| original + attended)
        .collect();

    // 8. Return the resulting tensor.
    Ok(Tensor {
        dtype: input.dtype.clone(),
        shape: input.shape.clone(),
        values: output_values,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(command) = args.get(1) else {
        eprintln!("Missing command");
        process::exit(1);
    };

    if command == "inspect" {
        let Some(path) = args.get(2) else {
            eprintln!("Missing model file");
            process::exit(1);
        };

        let tensors = match load_tensors(path) {
            Ok(tensors) => tensors,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let mut names: Vec<&String> = tensors.keys().collect();
        names.sort();
        let summaries: Vec<serde_json::Value> = names
            .iter()
            .map(|name| {
                let tensor = &tensors[*name];
                let first = &tensor.values[..tensor.values.len().min(4)];
                serde_json::json!({
                    "name": name,
                    "dtype": tensor.dtype,
                    "shape": tensor.shape,
                    "first": first,
                })
            })
            .collect();
        println!("{}", serde_json::to_string(&summaries).unwrap());
    } else if command == "embed" {
        // 1. Get file paths from CLI arguments
        let Some(model_path) = args.get(2) else {
            eprintln!("Missing model file");
            process::exit(1);
        };

        let Some(ids_path) = args.get(3) else {
            eprintln!("Missing IDs file");
            process::exit(1);
        };

        // 2. Read token IDs
        let ids_file = fs::read(ids_path).unwrap();
        let ids: Vec<usize> = serde_json::from_slice(&ids_file).unwrap();

        // 3. Load model tensors
        let tensors = match load_tensors(model_path) {
            Ok(tensors) => tensors,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };

        let wte = tensors.get("wte.weight").unwrap();
        let wpe = tensors.get("wpe.weight").unwrap();

        // 4. Calculate embeddings
        let result = embed(&ids, wte, wpe);

        // 5. Print JSON output
        println!("{}", serde_json::to_string_pretty(&result).unwrap());
    } else if command == "attn" {
        let Some(model_path) = args.get(2) else {
            eprintln!("Missing model file");
            process::exit(1);
        };
        let Some(config_path) = args.get(3) else {
            eprintln!("Missing config file");
            process::exit(1);
        };
        let Some(layer_text) = args.get(4) else {
            eprintln!("Missing layer index");
            process::exit(1);
        };
        let Some(input_path) = args.get(5) else {
            eprintln!("Missing input file");
            process::exit(1);
        };
        let layer: usize = match layer_text.parse() {
            Ok(layer) => layer,
            Err(error) => {
                eprintln!("invalid layer index: {error}");
                process::exit(1);
            }
        };
        let (n_embd, n_head, n_layer, n_positions) = match read_config(config_path) {
            Ok(config) => config,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        if layer >= n_layer {
            eprintln!("layer {layer} is outside n_layer={n_layer}");
            process::exit(1);
        }
        let tensors = match load_tensors(model_path) {
            Ok(tensors) => tensors,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let input: Vec<Vec<f32>> = match fs::read(input_path)
            .map_err(|error| anyhow::anyhow!("failed to read input {input_path}: {error}"))
            .and_then(|bytes| {
                serde_json::from_slice(&bytes)
                    .map_err(|error| anyhow::anyhow!("invalid input JSON: {error}"))
            }) {
            Ok(input) => input,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        if input.len() > n_positions {
            eprintln!(
                "input has {} positions, exceeding n_positions={n_positions}",
                input.len()
            );
            process::exit(1);
        }
        let (c_attn_weight, c_attn_bias, c_proj_weight, c_proj_bias) =
            match require_attention_tensors(&tensors, layer, n_embd) {
                Ok(tensors) => tensors,
                Err(error) => {
                    eprintln!("{error}");
                    process::exit(1);
                }
            };
        let result = match attention(
            &input,
            n_embd,
            n_head,
            c_attn_weight,
            c_attn_bias,
            c_proj_weight,
            c_proj_bias,
        ) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        println!("{}", serde_json::to_string(&result).unwrap());
    } else if command == "mlp" {
        let Some(model_path) = args.get(2) else {
            eprintln!("Missing model file");
            process::exit(1);
        };
        let Some(config_path) = args.get(3) else {
            eprintln!("Missing config file");
            process::exit(1);
        };
        let Some(layer_text) = args.get(4) else {
            eprintln!("Missing layer index");
            process::exit(1);
        };
        let Some(input_path) = args.get(5) else {
            eprintln!("Missing input file");
            process::exit(1);
        };
        let layer: usize = match layer_text.parse() {
            Ok(layer) => layer,
            Err(error) => {
                eprintln!("invalid layer index: {error}");
                process::exit(1);
            }
        };
        let (n_embd, _n_head, n_layer, n_positions) = match read_config(config_path) {
            Ok(config) => config,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        if layer >= n_layer {
            eprintln!("layer {layer} is outside n_layer={n_layer}");
            process::exit(1);
        }
        let n_inner = match read_n_inner(config_path, n_embd) {
            Ok(n_inner) => n_inner,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        if n_inner == 0 {
            eprintln!("n_inner must be positive");
            process::exit(1);
        }
        let tensors = match load_tensors(model_path) {
            Ok(tensors) => tensors,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let input: Vec<Vec<f32>> = match fs::read(input_path)
            .map_err(|error| anyhow::anyhow!("failed to read input {input_path}: {error}"))
            .and_then(|bytes| {
                serde_json::from_slice(&bytes)
                    .map_err(|error| anyhow::anyhow!("invalid input JSON: {error}"))
            }) {
            Ok(input) => input,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        if input.len() > n_positions {
            eprintln!(
                "input has {} positions, exceeding n_positions={n_positions}",
                input.len()
            );
            process::exit(1);
        }
        for (row_index, row) in input.iter().enumerate() {
            if row.len() != n_embd {
                eprintln!(
                    "input row {row_index} has embedding dimension {}, expected {n_embd}",
                    row.len()
                );
                process::exit(1);
            }
        }
        let (c_fc_weight, c_fc_bias, c_proj_weight, c_proj_bias) =
            match require_mlp_tensors(&tensors, layer, n_embd, n_inner) {
                Ok(tensors) => tensors,
                Err(error) => {
                    eprintln!("{error}");
                    process::exit(1);
                }
            };
        let result = match mlp(
            &input,
            n_embd,
            c_fc_weight,
            c_fc_bias,
            c_proj_weight,
            c_proj_bias,
        ) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        println!("{}", serde_json::to_string(&result).unwrap());
    } else if command == "logits" {
        let Some(model_path) = args.get(2) else {
            eprintln!("Missing model file");
            process::exit(1);
        };
        let Some(config_path) = args.get(3) else {
            eprintln!("Missing config file");
            process::exit(1);
        };
        let Some(input_path) = args.get(4) else {
            eprintln!("Missing input file");
            process::exit(1);
        };
        let (n_embd, _n_head, _n_layer, n_positions) = match read_config(config_path) {
            Ok(config) => config,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let vocab_size = match read_vocab_size(config_path) {
            Ok(vocab_size) => vocab_size,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let tensors = match load_tensors(model_path) {
            Ok(tensors) => tensors,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let input: Vec<Vec<f32>> = match fs::read(input_path)
            .map_err(|error| anyhow::anyhow!("failed to read input {input_path}: {error}"))
            .and_then(|bytes| {
                serde_json::from_slice(&bytes)
                    .map_err(|error| anyhow::anyhow!("invalid input JSON: {error}"))
            }) {
            Ok(input) => input,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        if input.len() > n_positions {
            eprintln!(
                "input has {} positions, exceeding n_positions={n_positions}",
                input.len()
            );
            process::exit(1);
        }
        let (wte, ln_f_weight, ln_f_bias) =
            match require_logits_tensors(&tensors, n_embd, vocab_size) {
                Ok(tensors) => tensors,
                Err(error) => {
                    eprintln!("{error}");
                    process::exit(1);
                }
            };
        let result = match logits(&input, n_embd, wte, ln_f_weight, ln_f_bias) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        println!("{}", serde_json::to_string(&result).unwrap());
    } else if command == "generate" {
        let Some(model_path) = args.get(2) else {
            eprintln!("Missing model file");
            process::exit(1);
        };
        let Some(config_path) = args.get(3) else {
            eprintln!("Missing config file");
            process::exit(1);
        };
        let Some(ids_path) = args.get(4) else {
            eprintln!("Missing IDs file");
            process::exit(1);
        };
        let Some(tokens_path) = args.get(5) else {
            eprintln!("Missing tokens file");
            process::exit(1);
        };
        let (n_embd, n_head, n_layer, n_positions) = match read_config(config_path) {
            Ok(config) => config,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let vocab_size = match read_vocab_size(config_path) {
            Ok(vocab_size) => vocab_size,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let n_inner = match read_n_inner(config_path, n_embd) {
            Ok(n_inner) => n_inner,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let ids: Vec<usize> = match fs::read(ids_path)
            .map_err(|error| anyhow::anyhow!("failed to read IDs file {ids_path}: {error}"))
            .and_then(|bytes| {
                serde_json::from_slice(&bytes)
                    .map_err(|error| anyhow::anyhow!("invalid IDs JSON in {ids_path}: {error}"))
            }) {
            Ok(ids) => ids,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let (count, temperature, top_p, repetition_penalty, eos_token_id) =
            match fs::read(tokens_path)
                .map_err(|error| {
                    anyhow::anyhow!("failed to read tokens file {tokens_path}: {error}")
                })
                .and_then(|bytes| {
                    let tokens: serde_json::Value =
                        serde_json::from_slice(&bytes).map_err(|error| {
                            anyhow::anyhow!("invalid tokens JSON in {tokens_path}: {error}")
                        })?;
                    let count = tokens["count"]
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .ok_or_else(|| {
                            anyhow::anyhow!("tokens field count must be a nonnegative integer")
                        })?;
                    let eos_token_id = match tokens.get("eos_token_id") {
                        Some(value) if !value.is_null() => Some(
                            value
                                .as_u64()
                                .and_then(|value| usize::try_from(value).ok())
                                .ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "tokens field eos_token_id must be a nonnegative integer"
                                    )
                                })?,
                        ),
                        _ => None,
                    };
                    let temperature = tokens
                        .get("temperature")
                        .map(|value| {
                            value.as_f64().ok_or_else(|| {
                                anyhow::anyhow!("tokens field temperature must be a number")
                            })
                        })
                        .transpose()?;
                    let top_p = if temperature.is_some() {
                        tokens
                            .get("top_p")
                            .map(|value| {
                                value.as_f64().ok_or_else(|| {
                                    anyhow::anyhow!("tokens field top_p must be a number")
                                })
                            })
                            .transpose()?
                            .unwrap_or(1.0)
                    } else {
                        1.0
                    };
                    let repetition_penalty = tokens
                        .get("repetition_penalty")
                        .map(|value| {
                            value.as_f64().ok_or_else(|| {
                                anyhow::anyhow!("tokens field repetition_penalty must be a number")
                            })
                        })
                        .transpose()?
                        .unwrap_or(1.0);
                    if let Some(temperature) = temperature {
                        if !temperature.is_finite() || temperature <= 0.0 {
                            anyhow::bail!("temperature must be finite and greater than zero");
                        }
                        if !top_p.is_finite() || !(0.0 < top_p && top_p <= 1.0) {
                            anyhow::bail!("top_p must be in the range (0, 1]");
                        }
                    }
                    if !repetition_penalty.is_finite() || repetition_penalty < 1.0 {
                        anyhow::bail!(
                            "repetition_penalty must be a finite number greater than or equal to 1"
                        );
                    }
                    Ok((count, temperature, top_p, repetition_penalty, eos_token_id))
                }) {
                Ok(options) => options,
                Err(error) => {
                    eprintln!("{error}");
                    process::exit(1);
                }
            };
        let tensors = match load_tensors(model_path) {
            Ok(tensors) => tensors,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let random_values = if temperature.is_some() && count > 0 {
            let stdin = io::stdin();
            if stdin.is_terminal() {
                generate_sampling_values(count)
            } else {
                let mut random_values = Vec::with_capacity(count);
                let mut lines = stdin.lock().lines();
                for index in 0..count {
                    let line = match lines.next() {
                        Some(Ok(line)) => line,
                        Some(Err(error)) => {
                            eprintln!("failed to read sampling input: {error}");
                            process::exit(1);
                        }
                        None => {
                            if random_values.is_empty() {
                                random_values = generate_sampling_values(count);
                                break;
                            }
                            eprintln!(
                                "sampling requires {count} random values, received {}",
                                random_values.len()
                            );
                            process::exit(1);
                        }
                    };
                    let line = line.trim();
                    if line.is_empty() {
                        eprintln!(
                            "invalid sampling value on line {}: value is empty",
                            index + 1
                        );
                        process::exit(1);
                    }
                    match line.parse::<f64>() {
                        Ok(value) => match random_values.len() {
                            _ if value.is_finite() && (0.0..=1.0).contains(&value) => {
                                random_values.push(value)
                            }
                            _ => {
                                eprintln!(
                                    "invalid sampling value on line {}: value must be between 0 and 1",
                                    index + 1
                                );
                                process::exit(1);
                            }
                        },
                        Err(error) => {
                            eprintln!("invalid sampling value on line {}: {error}", index + 1);
                            process::exit(1);
                        }
                    }
                }
                random_values
            }
        } else {
            Vec::new()
        };
        let config = ModelConfig {
            n_embd,
            n_head,
            n_layer,
            n_positions,
            n_inner,
            vocab_size,
        };
        let mut context = match GenerationContext::new(config) {
            Ok(context) => context,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        let result = match InferenceRuntime::new(&tensors, config).generate(
            &mut context,
            &ids,
            GenerationOptions {
                max_new_tokens: count,
                eos_token_id,
                sampling: temperature.map(|value| (value, top_p)),
                repetition_penalty,
                random_values: &random_values,
            },
        ) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("{error}");
                process::exit(1);
            }
        };
        println!("{}", serde_json::to_string(&result).unwrap());
    } else {
        eprintln!("Unknown command {command}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: &[u64], values: &[f32]) -> Tensor {
        Tensor {
            dtype: "F32".to_string(),
            shape: shape.to_vec(),
            values: values.to_vec(),
        }
    }

    fn generation_tensors(token_embeddings: &[f32]) -> HashMap<String, Tensor> {
        let mut tensors = HashMap::new();
        tensors.insert("wte.weight".to_string(), tensor(&[2, 1], token_embeddings));
        tensors.insert("wpe.weight".to_string(), tensor(&[3, 1], &[0.0; 3]));
        tensors.insert("ln_f.weight".to_string(), tensor(&[1], &[0.0]));
        tensors.insert("ln_f.bias".to_string(), tensor(&[1], &[1.0]));
        tensors.insert("h.0.ln_1.weight".to_string(), tensor(&[1], &[1.0]));
        tensors.insert("h.0.ln_1.bias".to_string(), tensor(&[1], &[0.0]));
        tensors.insert(
            "h.0.attn.c_attn.weight".to_string(),
            tensor(&[1, 3], &[0.0; 3]),
        );
        tensors.insert("h.0.attn.c_attn.bias".to_string(), tensor(&[3], &[0.0; 3]));
        tensors.insert(
            "h.0.attn.c_proj.weight".to_string(),
            tensor(&[1, 1], &[0.0]),
        );
        tensors.insert("h.0.attn.c_proj.bias".to_string(), tensor(&[1], &[0.0]));
        tensors.insert("h.0.ln_2.weight".to_string(), tensor(&[1], &[1.0]));
        tensors.insert("h.0.ln_2.bias".to_string(), tensor(&[1], &[0.0]));
        tensors.insert("h.0.mlp.c_fc.weight".to_string(), tensor(&[1, 1], &[0.0]));
        tensors.insert("h.0.mlp.c_fc.bias".to_string(), tensor(&[1], &[1.0]));
        tensors.insert("h.0.mlp.c_proj.weight".to_string(), tensor(&[1, 1], &[1.0]));
        tensors.insert("h.0.mlp.c_proj.bias".to_string(), tensor(&[1], &[0.0]));
        tensors
    }

    #[test]
    fn greedy_decode_updates_logits_after_each_generated_token() {
        let tensors = generation_tensors(&[0.0, 1.0]);
        let config = ModelConfig {
            n_embd: 1,
            n_head: 1,
            n_layer: 1,
            n_positions: 3,
            n_inner: 1,
            vocab_size: 2,
        };
        let generated = decode(&[0], 2, &tensors, config, None, &[]).unwrap();
        assert_eq!(generated, vec![1, 1]);
    }

    #[test]
    fn inference_runtime_stops_at_eos_without_decoding_it() {
        let tensors = generation_tensors(&[0.0, 1.0]);
        let config = ModelConfig {
            n_embd: 1,
            n_head: 1,
            n_layer: 1,
            n_positions: 3,
            n_inner: 1,
            vocab_size: 2,
        };
        let runtime = InferenceRuntime::new(&tensors, config);
        let mut context = GenerationContext::new(config).unwrap();
        let mut uninitialized_context = GenerationContext::new(config).unwrap();
        assert!(runtime.decode(&mut uninitialized_context, 0).is_err());
        assert!(uninitialized_context.caches[0].keys.is_empty());
        let generated = runtime
            .generate(
                &mut context,
                &[0],
                GenerationOptions {
                    max_new_tokens: 2,
                    eos_token_id: Some(1),
                    sampling: None,
                    repetition_penalty: 1.0,
                    random_values: &[],
                },
            )
            .unwrap();

        assert_eq!(generated, vec![1]);
        assert_eq!(context.generated_tokens, 1);
        assert_eq!(context.sequence_length, 1);
        assert_eq!(context.caches[0].keys.len(), 1);
        assert!(
            runtime
                .generate(
                    &mut GenerationContext::new(config).unwrap(),
                    &[0],
                    GenerationOptions {
                        max_new_tokens: 1,
                        eos_token_id: Some(config.vocab_size),
                        sampling: None,
                        repetition_penalty: 1.0,
                        random_values: &[],
                    },
                )
                .is_err()
        );
        assert!(
            runtime
                .generate(
                    &mut GenerationContext::new(config).unwrap(),
                    &[0],
                    GenerationOptions {
                        max_new_tokens: 3,
                        eos_token_id: None,
                        sampling: None,
                        repetition_penalty: 1.0,
                        random_values: &[],
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn prefill_initializes_cache_for_variable_prompt_lengths() {
        let tensors = generation_tensors(&[0.0, 1.0]);
        let config = ModelConfig {
            n_embd: 1,
            n_head: 1,
            n_layer: 1,
            n_positions: 3,
            n_inner: 1,
            vocab_size: 2,
        };
        for prompt in [&[0][..], &[0, 1][..], &[0, 1, 0][..]] {
            let output = prefill(prompt, &tensors, config).unwrap();
            assert_eq!(output.logits.len(), 2);
            assert_eq!(output.caches.len(), 1);
            assert_eq!(output.caches[0].keys.len(), prompt.len());
            assert_eq!(output.caches[0].values.len(), prompt.len());
        }
        assert!(prefill(&[], &tensors, config).is_err());
        assert!(prefill(&[0, 1, 0, 1], &tensors, config).is_err());
    }

    #[test]
    fn generation_context_tracks_progress_and_isolates_sessions() {
        let tensors = generation_tensors(&[0.0, 1.0]);
        let config = ModelConfig {
            n_embd: 1,
            n_head: 1,
            n_layer: 1,
            n_positions: 3,
            n_inner: 1,
            vocab_size: 2,
        };
        let mut first = GenerationContext::new(config).unwrap();
        let mut second = GenerationContext::new(config).unwrap();
        first
            .initialize(2, prefill(&[0, 1], &tensors, config).unwrap())
            .unwrap();
        second
            .initialize(1, prefill(&[1], &tensors, config).unwrap())
            .unwrap();

        assert_eq!(first.sequence_length, 2);
        assert_eq!(first.generated_tokens, 0);
        assert_eq!(second.sequence_length, 1);
        decode_token(
            0,
            first.sequence_length,
            &tensors,
            config,
            &mut first.caches,
        )
        .unwrap();
        first.record_decoded_token().unwrap();
        first.record_generated_token().unwrap();

        assert_eq!(first.sequence_length, 3);
        assert_eq!(first.generated_tokens, 1);
        assert_eq!(first.caches[0].keys.len(), 3);
        assert_eq!(second.sequence_length, 1);
        assert_eq!(second.generated_tokens, 0);
        assert_eq!(second.caches[0].keys.len(), 1);
        assert!(
            first
                .initialize(1, prefill(&[0], &tensors, config).unwrap())
                .is_err()
        );
    }

    #[test]
    fn cached_logits_match_full_prefix_recomputation() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            tensor(&[3, 2], &[0.2, -0.1, 0.7, 0.3, -0.4, 0.8]),
        );
        tensors.insert("wpe.weight".to_string(), tensor(&[4, 2], &[0.0; 8]));
        tensors.insert("ln_f.weight".to_string(), tensor(&[2], &[1.0, 1.0]));
        tensors.insert("ln_f.bias".to_string(), tensor(&[2], &[0.0, 0.0]));
        tensors.insert("h.0.ln_1.weight".to_string(), tensor(&[2], &[1.0, 1.0]));
        tensors.insert("h.0.ln_1.bias".to_string(), tensor(&[2], &[0.0, 0.0]));
        tensors.insert(
            "h.0.attn.c_attn.weight".to_string(),
            tensor(
                &[2, 6],
                &[
                    0.2, 0.1, 0.3, -0.2, -0.1, 0.4, -0.3, 0.5, 0.1, 0.2, 0.6, -0.2,
                ],
            ),
        );
        tensors.insert("h.0.attn.c_attn.bias".to_string(), tensor(&[6], &[0.0; 6]));
        tensors.insert(
            "h.0.attn.c_proj.weight".to_string(),
            tensor(&[2, 2], &[0.5, -0.1, 0.2, 0.4]),
        );
        tensors.insert("h.0.attn.c_proj.bias".to_string(), tensor(&[2], &[0.0; 2]));
        tensors.insert("h.0.ln_2.weight".to_string(), tensor(&[2], &[1.0, 1.0]));
        tensors.insert("h.0.ln_2.bias".to_string(), tensor(&[2], &[0.0, 0.0]));
        tensors.insert(
            "h.0.mlp.c_fc.weight".to_string(),
            tensor(&[2, 2], &[0.1, 0.3, -0.2, 0.4]),
        );
        tensors.insert("h.0.mlp.c_fc.bias".to_string(), tensor(&[2], &[0.0; 2]));
        tensors.insert(
            "h.0.mlp.c_proj.weight".to_string(),
            tensor(&[2, 2], &[0.3, -0.2, 0.1, 0.5]),
        );
        tensors.insert("h.0.mlp.c_proj.bias".to_string(), tensor(&[2], &[0.0; 2]));

        let second_layer_tensors = tensors
            .iter()
            .filter_map(|(name, source)| {
                let suffix = name.strip_prefix("h.0.")?;
                Some((
                    format!("h.1.{suffix}"),
                    tensor(&source.shape, &source.values),
                ))
            })
            .collect::<Vec<_>>();
        for (name, tensor) in second_layer_tensors {
            tensors.insert(name, tensor);
        }

        let config = ModelConfig {
            n_embd: 2,
            n_head: 1,
            n_layer: 2,
            n_positions: 4,
            n_inner: 2,
            vocab_size: 3,
        };
        let prompts: [&[usize]; 3] = [&[0], &[0, 1], &[1, 2, 0]];
        let decode_tokens = [2, 0, 1];
        let mut maximum_difference = 0.0_f32;

        for prompt in prompts {
            let mut prefix = prompt.to_vec();
            let PrefillOutput {
                logits: cached_logits,
                mut caches,
            } = prefill(prompt, &tensors, config).unwrap();
            let full_logits = sequence_logits(&prefix, &tensors, 2, 1, 2, 4, 2, 3).unwrap();
            maximum_difference =
                maximum_difference.max(assert_close_f32(&cached_logits, &full_logits, 1e-5));
            assert!(caches.iter().all(|cache| {
                cache.keys.len() == prompt.len() && cache.values.len() == prompt.len()
            }));

            for &token in decode_tokens.iter().take(config.n_positions - prefix.len()) {
                let cached_logits =
                    decode_token(token, prefix.len(), &tensors, config, &mut caches).unwrap();
                prefix.push(token);
                let full_logits = sequence_logits(&prefix, &tensors, 2, 1, 2, 4, 2, 3).unwrap();
                maximum_difference =
                    maximum_difference.max(assert_close_f32(&cached_logits, &full_logits, 1e-5));
                assert!(caches.iter().all(|cache| {
                    cache.keys.len() == prefix.len() && cache.values.len() == prefix.len()
                }));
            }

            assert_eq!(prefix.len(), config.n_positions);
            assert!(decode_token(0, prefix.len(), &tensors, config, &mut caches).is_err());
            assert!(caches.iter().all(|cache| {
                cache.keys.len() == prefix.len() && cache.values.len() == prefix.len()
            }));
        }
        eprintln!("maximum cached/full logits difference: {maximum_difference:e}");
    }

    #[test]
    fn greedy_decode_chooses_lower_token_id_when_scores_tie() {
        let tensors = generation_tensors(&[1.0, 1.0]);
        let config = ModelConfig {
            n_embd: 1,
            n_head: 1,
            n_layer: 1,
            n_positions: 3,
            n_inner: 1,
            vocab_size: 2,
        };
        let generated = decode(&[1], 1, &tensors, config, None, &[]).unwrap();
        assert_eq!(generated, vec![0]);
    }

    #[test]
    fn sampling_uses_random_value_and_top_p_filtering() {
        assert_eq!(sample_next_token(&[0.0, 0.0], 1.0, 1.0, 0.6).unwrap(), 1);
        assert_eq!(sample_next_token(&[0.0, 0.0], 1.0, 0.5, 0.9).unwrap(), 0);
    }

    #[test]
    fn repetition_penalty_applies_to_positive_and_negative_logits() {
        let mut scores = [2.0, -2.0, 1.0];
        apply_repetition_penalty(&mut scores, 2.0, &[0, 0, 1]);
        assert_eq!(scores, [1.0, -4.0, 1.0]);
    }

    #[test]
    fn repetition_penalty_changes_sampling_choice() {
        assert_eq!(
            sample_next_token_with_repetition_penalty(&[2.0, 1.0], 1.0, 1.0, 2.0, &[0], 0.9,)
                .unwrap(),
            1
        );
    }

    #[test]
    fn generated_sampling_values_are_valid_and_unique() {
        let values = generate_sampling_values(10);
        assert_eq!(values.len(), 10);
        assert!(values.iter().all(|&value| (0.0..=1.0).contains(&value)));
        assert!(
            values
                .iter()
                .skip(1)
                .enumerate()
                .all(|(index, &value)| { value != values[index] })
        );
    }

    #[test]
    fn sampling_is_stable_for_large_negative_logits() {
        assert_eq!(
            sample_next_token(&[-1000.0, -1001.0], 1.0, 1.0, 0.5).unwrap(),
            0
        );
    }

    #[test]
    fn sampling_rejects_invalid_options_and_random_values() {
        assert!(sample_next_token(&[0.0], 0.0, 1.0, 0.5).is_err());
        assert!(sample_next_token(&[0.0], 1.0, 0.0, 0.5).is_err());
        assert!(sample_next_token(&[0.0], 1.0, 1.0, 1.1).is_err());
    }

    #[test]
    fn sampled_decode_consumes_one_random_value_per_token() {
        let tensors = generation_tensors(&[1.0, 1.0]);
        let config = ModelConfig {
            n_embd: 1,
            n_head: 1,
            n_layer: 1,
            n_positions: 3,
            n_inner: 1,
            vocab_size: 2,
        };
        let generated = decode(&[0], 2, &tensors, config, Some((1.0, 1.0)), &[0.1, 0.9]).unwrap();
        assert_eq!(generated, vec![0, 1]);
    }

    #[test]
    fn linear_projection_applies_weights_and_bias() {
        let weight = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(&[2], &[0.5, -1.0]);
        let output = linear(&[vec![1.0, 2.0]], &weight, &bias).unwrap();
        assert_eq!(output, vec![vec![7.5, 9.0]]);
    }

    #[test]
    fn softmax_is_normalized_and_stable() {
        let mut scores = vec![1000.0_f32, 1001.0, 999.0];
        softmax(&mut scores);
        let sum: f32 = scores.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(scores.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn gelu_matches_known_values() {
        assert!(gelu(0.0).abs() < 1e-6);
        assert!((gelu(1.0) - 0.84119199).abs() < 1e-5);
        assert!((gelu(-1.0) - -0.15880801).abs() < 1e-5);
    }

    #[test]
    fn mlp_expands_activates_and_projects() {
        let c_fc_weight = tensor(&[2, 3], &[1.0, 0.0, -1.0, 0.0, 1.0, 1.0]);
        let c_fc_bias = tensor(&[3], &[0.0, 0.0, 0.0]);
        let c_proj_weight = tensor(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, -1.0]);
        let c_proj_bias = tensor(&[2], &[0.1, -0.2]);

        let output = mlp(
            &[vec![1.0, 2.0]],
            2,
            &c_fc_weight,
            &c_fc_bias,
            &c_proj_weight,
            &c_proj_bias,
        )
        .unwrap();

        let hidden_0 = gelu(1.0);
        let hidden_1 = gelu(2.0);
        let hidden_2 = gelu(1.0);
        assert_close_f32(
            &output[0],
            &[hidden_0 + hidden_2 + 0.1, hidden_1 - hidden_2 - 0.2],
            1e-5,
        );
    }

    #[test]
    fn causal_attention_does_not_look_at_future_values() {
        let c_attn_weight = tensor(&[1, 3], &[1.0, 1.0, 1.0]);
        let c_attn_bias = tensor(&[3], &[0.0, 0.0, 0.0]);
        let c_proj_weight = tensor(&[1, 1], &[1.0]);
        let c_proj_bias = tensor(&[1], &[0.0]);
        let output = attention(
            &[vec![1.0], vec![2.0]],
            1,
            1,
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
        )
        .unwrap();
        assert!((output[0][0] - 1.0).abs() < 1e-6);
        assert!((output[1][0] - 1.880797).abs() < 1e-4);
    }

    #[test]
    fn tensor_shape_validation_rejects_wrong_shape() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "h.0.attn.c_attn.weight".to_string(),
            tensor(&[2, 5], &[0.0; 10]),
        );
        let error = require_attention_tensors(&tensors, 0, 2).unwrap_err();
        assert!(error.to_string().contains("expected [2, 6]"));
    }

    #[test]
    fn masked_scores_keep_future_probability_at_zero() {
        let mut scores = vec![1.0_f32, f32::NEG_INFINITY, f32::NEG_INFINITY];
        softmax(&mut scores);
        assert_eq!(scores, vec![1.0, 0.0, 0.0]);
    }

    fn assert_close_f32(actual: &[f32], expected: &[f32], tolerance: f32) -> f32 {
        assert_eq!(actual.len(), expected.len());
        let mut maximum_difference = 0.0_f32;
        for (actual, expected) in actual.iter().zip(expected.iter()) {
            let difference = (actual - expected).abs();
            maximum_difference = maximum_difference.max(difference);
            assert!(
                difference <= tolerance,
                "actual={actual}, expected={expected}"
            );
        }
        maximum_difference
    }

    fn attention_weights(n_embd: usize) -> (Tensor, Tensor, Tensor, Tensor) {
        let c_attn_weight = tensor(
            &[n_embd as u64, (3 * n_embd) as u64],
            &vec![0.0; n_embd * 3 * n_embd],
        );
        let c_attn_bias = tensor(&[(3 * n_embd) as u64], &vec![0.0; 3 * n_embd]);
        let c_proj_weight = tensor(&[n_embd as u64, n_embd as u64], &vec![0.0; n_embd * n_embd]);
        let c_proj_bias = tensor(&[n_embd as u64], &vec![0.0; n_embd]);
        (c_attn_weight, c_attn_bias, c_proj_weight, c_proj_bias)
    }

    fn block_ln_weights(n_embd: usize) -> (Tensor, Tensor) {
        (
            tensor(&[n_embd as u64], &vec![1.0; n_embd]),
            tensor(&[n_embd as u64], &vec![0.0; n_embd]),
        )
    }

    #[test]
    fn block_layer_norm_normalizes_each_token_without_mutating_input() {
        let input = tensor(&[2, 2], &[1.0, 3.0, 10.0, 14.0]);
        let original = input.values.clone();
        let (ln_weight, ln_bias) = block_ln_weights(2);
        let (c_attn_weight, c_attn_bias, c_proj_weight, c_proj_bias) = attention_weights(2);

        let output = block(
            &input,
            2,
            1,
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &ln_weight,
            &ln_bias,
        )
        .unwrap();

        assert_eq!(input.values, original);
        assert_eq!(output.shape, input.shape);
        assert_eq!(output.dtype, input.dtype);
        assert!(output.values.iter().all(|value| value.is_finite()));

        // Zero attention output in this controlled setup makes the residual input.
        assert_close_f32(&output.values, &original, 1e-5);
        let first = layer_norm(&input.values[0..2], &ln_weight, &ln_bias);
        let second = layer_norm(&input.values[2..4], &ln_weight, &ln_bias);
        assert_close_f32(&first, &[-0.999995, 0.999995], 1e-4);
        assert_close_f32(&second, &[-0.9999988, 0.9999988], 1e-4);
    }

    #[test]
    fn block_single_token_and_residual_use_original_input() {
        let input = tensor(&[1, 2], &[2.0, 4.0]);
        let (ln_weight, ln_bias) = block_ln_weights(2);
        let (c_attn_weight, c_attn_bias, mut c_proj_weight, mut c_proj_bias) = attention_weights(2);
        c_proj_weight.values = vec![0.0; 4];
        c_proj_bias.values = vec![0.25, -0.5];

        let output = block(
            &input,
            2,
            1,
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &ln_weight,
            &ln_bias,
        )
        .unwrap();
        assert_close_f32(&output.values, &[2.25, 3.5], 1e-5);
    }

    #[test]
    fn block_multi_token_multiple_heads_preserves_shape_and_is_finite() {
        let input = tensor(
            &[3, 4],
            &[1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 1.0, 5.0, 4.0, 3.0, 2.0],
        );
        let (ln_weight, ln_bias) = block_ln_weights(4);
        let (c_attn_weight, c_attn_bias, c_proj_weight, c_proj_bias) = attention_weights(4);

        let output = block(
            &input,
            4,
            2,
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &ln_weight,
            &ln_bias,
        )
        .unwrap();
        assert_eq!(output.shape, vec![3, 4]);
        assert_eq!(output.values.len(), input.values.len());
        assert_eq!(output.dtype, "F32");
        assert!(output.values.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn block_causal_mask_ignores_future_tokens_at_earlier_rows() {
        let baseline = tensor(&[2, 2], &[1.0, 3.0, 2.0, 4.0]);
        let changed = tensor(&[2, 2], &[1.0, 3.0, 100.0, 101.0]);
        let (ln_weight, ln_bias) = block_ln_weights(2);
        let c_attn_weight = tensor(
            &[2, 6],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        );
        let c_attn_bias = tensor(&[6], &[0.0; 6]);
        let c_proj_weight = tensor(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let c_proj_bias = tensor(&[2], &[0.0, 0.0]);

        let baseline_output = block(
            &baseline,
            2,
            1,
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &ln_weight,
            &ln_bias,
        )
        .unwrap();
        let changed_output = block(
            &changed,
            2,
            1,
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &ln_weight,
            &ln_bias,
        )
        .unwrap();

        assert_close_f32(
            &baseline_output.values[0..2],
            &changed_output.values[0..2],
            1e-5,
        );
    }

    #[test]
    fn block_rejects_invalid_input_and_configuration() {
        let good_ln = block_ln_weights(2);
        let weights = attention_weights(2);

        let non_2d = tensor(&[4], &[1.0, 2.0, 3.0, 4.0]);
        assert!(
            block(
                &non_2d, 2, 1, &weights.0, &weights.1, &weights.2, &weights.3, &good_ln.0,
                &good_ln.1
            )
            .is_err()
        );

        let zero_embd = tensor(&[1, 0], &[]);
        assert!(
            block(
                &zero_embd, 0, 1, &weights.0, &weights.1, &weights.2, &weights.3, &good_ln.0,
                &good_ln.1
            )
            .is_err()
        );

        let inconsistent = tensor(&[2, 2], &[1.0, 2.0, 3.0]);
        assert!(
            block(
                &inconsistent,
                2,
                1,
                &weights.0,
                &weights.1,
                &weights.2,
                &weights.3,
                &good_ln.0,
                &good_ln.1
            )
            .is_err()
        );

        let good = tensor(&[1, 2], &[1.0, 2.0]);
        assert!(
            block(
                &good, 2, 0, &weights.0, &weights.1, &weights.2, &weights.3, &good_ln.0, &good_ln.1
            )
            .is_err()
        );
        assert!(
            block(
                &good, 2, 3, &weights.0, &weights.1, &weights.2, &weights.3, &good_ln.0, &good_ln.1
            )
            .is_err()
        );

        let bad_weight = tensor(&[3], &[1.0, 1.0, 1.0]);
        assert!(
            block(
                &good,
                2,
                1,
                &weights.0,
                &weights.1,
                &weights.2,
                &weights.3,
                &bad_weight,
                &good_ln.1
            )
            .is_err()
        );
        let bad_bias = tensor(&[1, 2], &[0.0, 0.0]);
        assert!(
            block(
                &good, 2, 1, &weights.0, &weights.1, &weights.2, &weights.3, &good_ln.0, &bad_bias
            )
            .is_err()
        );
    }

    #[test]
    fn unsupported_checkpoint_dtype_returns_tensor_and_file_error() {
        let path = std::env::temp_dir().join(format!(
            "inferon-unsupported-dtype-{}.safetensors",
            process::id()
        ));
        let header = serde_json::json!({
            "weight": {
                "dtype": "BF16",
                "shape": [1],
                "data_offsets": [0, 4]
            }
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0; 4]);
        fs::write(&path, bytes).unwrap();

        let result = load_tensors(&path.to_string_lossy());
        fs::remove_file(&path).unwrap();
        let error = result.unwrap_err().to_string();
        assert!(error.contains("weight"));
        assert!(error.contains("unsupported dtype BF16"));
        assert!(error.contains(&path.to_string_lossy().to_string()));
    }
}
