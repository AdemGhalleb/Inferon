use std::collections::HashMap;
#[allow(unused_imports)]
use std::env;
use std::fs;
use std::process;

/// One table of numbers from a safetensors file.
#[derive(Debug)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    values: Vec<f32>,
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
            .map_err(|error| anyhow::anyhow!("invalid safetensors header: {error}"))?;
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
            .map(|chunk| {
                let bits = u32::from_le_bytes(chunk.try_into().unwrap());
                match dtype.as_str() {
                    "F32" => f32::from_bits(bits),
                    "I32" => bits as i32 as f32,
                    _ => panic!("unsupported dtype {dtype}"),
                }
            })
            .collect();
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

fn embed(
    ids: &[usize],
    wte: &Tensor,
    wpe: &Tensor,
) -> Vec<Vec<f32>> {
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
    let input_dim = weight.shape[0] as usize;
    let output_dim = weight.shape[1] as usize;
    if bias.shape != vec![output_dim as u64] {
        anyhow::bail!(
            "bias has shape {:?}, expected [{output_dim}]",
            bias.shape
        );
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
    if n_head == 0 {
        anyhow::bail!("n_head must be positive");
    }
    if n_embd % n_head != 0 {
        anyhow::bail!("n_embd ({n_embd}) must be divisible by n_head ({n_head})");
    }

    let qkv = linear(input, c_attn_weight, c_attn_bias)?;
    let head_dim = n_embd / n_head;
    let mut context = vec![vec![0.0_f32; n_embd]; input.len()];

    for head in 0..n_head {
        let head_start = head * head_dim;
        let scale = (head_dim as f32).sqrt();
        for query_pos in 0..input.len() {
            let mut scores = vec![f32::NEG_INFINITY; input.len()];
            for key_pos in 0..=query_pos {
                let mut score = 0.0_f32;
                for dim in 0..head_dim {
                    let q = qkv[query_pos][head_start + dim];
                    let k = qkv[key_pos][n_embd + head_start + dim];
                    score += q * k;
                }
                scores[key_pos] = score / scale;
            }

            softmax(&mut scores);
            for dim in 0..head_dim {
                let mut value = 0.0_f32;
                for key_pos in 0..=query_pos {
                    let v = qkv[key_pos][2 * n_embd + head_start + dim];
                    value += scores[key_pos] * v;
                }
                context[query_pos][head_start + dim] = value;
            }
        }
    }

    linear(&context, c_proj_weight, c_proj_bias)
}

fn read_config(path: &str) -> anyhow::Result<(usize, usize, usize, usize)> {
    let config: serde_json::Value = serde_json::from_slice(&fs::read(path).map_err(
        |error| anyhow::anyhow!("failed to read config {path}: {error}"),
    )?)
    .map_err(|error| anyhow::anyhow!("invalid config JSON: {error}"))?;
    let field = |name: &str| {
        config[name]
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| anyhow::anyhow!("config field {name} must be a nonnegative integer"))
    };
    Ok((field("n_embd")?, field("n_head")?, field("n_layer")?, field("n_positions")?))
}

fn require_attention_tensors(
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    n_embd: usize,
) -> anyhow::Result<(&Tensor, &Tensor, &Tensor, &Tensor)> {
    let prefix = format!("h.{layer}.attn.");
    let c_attn_weight = tensor_2d(tensors, &format!("{prefix}c_attn.weight"), n_embd, 3 * n_embd)?;
    let c_attn_bias = tensor_1d(tensors, &format!("{prefix}c_attn.bias"), 3 * n_embd)?;
    let c_proj_weight = tensor_2d(tensors, &format!("{prefix}c_proj.weight"), n_embd, n_embd)?;
    let c_proj_bias = tensor_1d(tensors, &format!("{prefix}c_proj.bias"), n_embd)?;
    Ok((c_attn_weight, c_attn_bias, c_proj_weight, c_proj_bias))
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
    } 
     else if command == "embed" {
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

    }
    else if command == "attn" {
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
            })
        {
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
    }

    else {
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
        tensors.insert("h.0.attn.c_attn.weight".to_string(), tensor(&[2, 5], &[0.0; 10]));
        let error = require_attention_tensors(&tensors, 0, 2).unwrap_err();
        assert!(error.to_string().contains("expected [2, 6]"));
    }

    #[test]
    fn masked_scores_keep_future_probability_at_zero() {
        let mut scores = vec![1.0_f32, f32::NEG_INFINITY, f32::NEG_INFINITY];
        softmax(&mut scores);
        assert_eq!(scores, vec![1.0, 0.0, 0.0]);
    }
}
