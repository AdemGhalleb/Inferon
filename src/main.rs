use std::collections::HashMap;
#[allow(unused_imports)]
use std::env;
use std::fs;
use std::process;

/// One table of numbers from a safetensors file.
#[allow(dead_code)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

/// Reads every tensor in a safetensors file, with all of its numbers.
#[allow(dead_code)]
fn load_tensors(path: &str) -> HashMap<String, Tensor> {
    let file = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(file[0..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&file[8..8 + header_len]).unwrap();
    let data = &file[8 + header_len..];

    let mut tensors = HashMap::new();
    for (name, info) in &header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"].as_str().unwrap().to_string();
        let shape: Vec<u64> = info["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|dim| dim.as_u64().unwrap())
            .collect();
        let offsets = info["data_offsets"].as_array().unwrap();
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        let values: Vec<f32> = data[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| {
                let bits = u32::from_le_bytes(*chunk);
                match dtype.as_str() {
                    "F32" => f32::from_bits(bits),
                    "I32" => bits as i32 as f32,
                    _ => {
                        eprintln!("unsupported dtype {dtype}");
                        process::exit(1);
                    }
                }
            })
            .collect();
        tensors.insert(
            name.clone(),
            Tensor {
                dtype,
                shape,
                values,
            },
        );
    }
    tensors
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

        let tensors = load_tensors(path);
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
        let tensors = load_tensors(model_path);

        let wte = tensors.get("wte.weight").unwrap();
        let wpe = tensors.get("wpe.weight").unwrap();

        // 4. Calculate embeddings
        let result = embed(&ids, wte, wpe);

        // 5. Print JSON output
        println!("{}", serde_json::to_string_pretty(&result).unwrap());

    } 

    else {
        eprintln!("Unknown command {command}");
        process::exit(1);
    }
}
