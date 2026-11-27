#!/usr/bin/env python3
"""Generate deterministic local attention fixtures and independent expected outputs."""

import argparse
import json
import math
import shutil
import struct
from pathlib import Path


def linear(input_rows, weight, bias):
    input_dim = len(weight)
    output_dim = len(weight[0])
    if len(bias) != output_dim:
        raise ValueError("bias length does not match weight output dimension")
    return [
        [
            bias[col]
            + sum(input_rows[row][src] * weight[src][col] for src in range(input_dim))
            for col in range(output_dim)
        ]
        for row in range(len(input_rows))
    ]


def stable_softmax(values):
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


def weight_matrix(weight_tensor):
    shape, values = weight_tensor
    rows, cols = shape
    return [
        [values[row * cols + col] for col in range(cols)]
        for row in range(rows)
    ]


def attention(input_rows, n_embd, n_head, c_attn_weight, c_attn_bias,
              c_proj_weight, c_proj_bias):
    qkv = linear(input_rows, c_attn_weight, c_attn_bias)
    head_dim = n_embd // n_head
    context = [[0.0] * n_embd for _ in input_rows]

    for head in range(n_head):
        start = head * head_dim
        scale = math.sqrt(head_dim)
        for query_pos in range(len(input_rows)):
            scores = []
            for key_pos in range(query_pos + 1):
                score = sum(
                    qkv[query_pos][start + dim] * qkv[key_pos][n_embd + start + dim]
                    for dim in range(head_dim)
                )
                scores.append(score / scale)
            probabilities = stable_softmax(scores)
            for dim in range(head_dim):
                context[query_pos][start + dim] = sum(
                    probabilities[key_pos]
                    * qkv[key_pos][2 * n_embd + start + dim]
                    for key_pos in range(query_pos + 1)
                )

    return linear(context, c_proj_weight, c_proj_bias)


def gelu(value):
    return 0.5 * value * (
        1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (value + 0.044715 * value ** 3))
    )


def mlp(input_rows, n_embd, c_fc_weight, c_fc_bias,
        c_proj_weight, c_proj_bias):
    expanded = linear(input_rows, c_fc_weight, c_fc_bias)
    activated = [[gelu(value) for value in row] for row in expanded]
    return linear(activated, c_proj_weight, c_proj_bias)


def logits(input_rows, wte, ln_f_weight, ln_f_bias):
    results = []
    for row in input_rows:
        mean = sum(row) / len(row)
        variance = sum((value - mean) ** 2 for value in row) / len(row)
        normalized = [
            ((value - mean) / math.sqrt(variance + 1e-5)) * ln_f_weight[index]
            + ln_f_bias[index]
            for index, value in enumerate(row)
        ]
        results.append([
            sum(normalized[dim] * token_embedding[dim] for dim in range(len(row)))
            for token_embedding in wte
        ])
    return results


def write_safetensors(path, tensors):
    for name, (shape, values) in tensors.items():
        element_count = math.prod(shape)
        if len(values) != element_count:
            raise ValueError(
                f"{name}: shape {shape} requires {element_count} values, found {len(values)}"
            )

    header = {}
    data = bytearray()
    for name, (shape, values) in sorted(tensors.items()):
        start = len(data)
        data.extend(struct.pack("<" + "f" * len(values), *values))
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, len(data)],
        }

    header_json = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    header_len = len(header_json)
    padding = (8 - (header_len % 8)) % 8
    if padding:
        header_json = header_json[:-1] + (b" " * padding) + header_json[-1:]
    if len(header_json) % 8 != 0:
        raise AssertionError("safetensors header is not 8-byte aligned")

    path.write_bytes(
        struct.pack("<Q", len(header_json)) + header_json + bytes(data)
    )


def write_case(root, name, n_embd, n_head, n_layer, n_positions, input_rows,
               tensors, extra_inputs=None, layers=None):
    case_dir = root / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    config = {
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "n_positions": n_positions,
        "vocab_size": 50257,
    }
    (case_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (case_dir / "input.json").write_text(
        json.dumps(input_rows) + "\n", encoding="utf-8"
    )

    if layers is None:
        layers = {0: tensors}
    all_tensors = {}
    for layer_index, layer_tensors in layers.items():
        for suffix, tensor in layer_tensors.items():
            all_tensors[f"h.{layer_index}.attn.{suffix}"] = tensor
    write_safetensors(case_dir / "model.safetensors", all_tensors)

    def write_expected(filename, rows, layer_index):
        layer_tensors = layers[layer_index]
        expected = attention(
            rows,
            n_embd,
            n_head,
            weight_matrix(layer_tensors["c_attn.weight"]),
            layer_tensors["c_attn.bias"][1],
            weight_matrix(layer_tensors["c_proj.weight"]),
            layer_tensors["c_proj.bias"][1],
        )
        (case_dir / filename).write_text(
            json.dumps(expected) + "\n", encoding="utf-8"
        )
        return expected

    write_expected("expected.json", input_rows, 0)

    if extra_inputs:
        for filename, rows in extra_inputs.items():
            (case_dir / filename).write_text(json.dumps(rows) + "\n", encoding="utf-8")
            write_expected(
                filename.replace("input", "expected"),
                rows,
                0,
            )

    return case_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tests/fixtures/attention")
    args = parser.parse_args()
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)

    n_positions = 8

    write_case(
        root,
        "A-minimal",
        1,
        1,
        1,
        n_positions,
        [[1.0], [2.0]],
        {
            "c_attn.weight": ([1, 3], [1.0, 1.0, 1.0]),
            "c_attn.bias": ([3], [0.0, 0.0, 0.0]),
            "c_proj.weight": ([1, 1], [1.0]),
            "c_proj.bias": ([1], [0.0]),
        },
    )

    write_case(
        root,
        "B-matrix-bias-split",
        2,
        1,
        1,
        n_positions,
        [[1.0, 2.0], [2.0, -1.0], [0.5, 3.0]],
        {
            "c_attn.weight": ([2, 6], [
                1.0, 0.0, 0.0, 1.0, 1.0, -1.0,
                0.0, -1.0, 1.0, 0.0, 0.5, 1.0,
            ]),
            "c_attn.bias": ([6], [0.1, -0.2, 0.3, -0.4, 0.2, -0.3]),
            "c_proj.weight": ([2, 2], [1.2, -0.4, 0.3, 0.8]),
            "c_proj.bias": ([2], [0.2, -0.1]),
        },
    )

    causal_tensors = {
        "c_attn.weight": ([2, 6], [
            1.0, 0.0, 1.0, 0.0, 10.0, 0.0,
            0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
        ]),
        "c_attn.bias": ([6], [0.0] * 6),
        "c_proj.weight": ([2, 2], [1.0, 0.0, 0.0, 1.0]),
        "c_proj.bias": ([2], [0.0, 0.0]),
    }
    write_case(
        root,
        "C-causal-mask",
        2,
        1,
        1,
        n_positions,
        [[1.0, 0.0], [100.0, 0.0]],
        causal_tensors,
        extra_inputs={"input_changed.json": [[1.0, 0.0], [-100.0, 1000.0]]},
    )

    write_case(
        root,
        "D-softmax-stability",
        2,
        1,
        1,
        n_positions,
        [[40.0, -40.0], [40.0, 40.0], [-40.0, 40.0]],
        {
            "c_attn.weight": ([2, 6], [
                100.0, 0.0, 100.0, 0.0, 1.0, 0.0,
                0.0, 100.0, 0.0, 100.0, 0.0, 1.0,
            ]),
            "c_attn.bias": ([6], [0.0] * 6),
            "c_proj.weight": ([2, 2], [1.0, 0.25, -0.25, 1.0]),
            "c_proj.bias": ([2], [0.1, -0.2]),
        },
    )

    write_case(
        root,
        "E-projection-bias",
        2,
        1,
        1,
        n_positions,
        [[1.0, 0.5], [-0.25, 2.0]],
        {
            "c_attn.weight": ([2, 6], [
                0.5, -1.0, 0.25, 0.75, 1.5, -0.5,
                -0.5, 0.25, 1.0, -0.25, 0.5, 1.25,
            ]),
            "c_attn.bias": ([6], [0.3, -0.7, 0.2, 0.4, -0.6, 0.8]),
            "c_proj.weight": ([2, 2], [0.75, -0.25, 0.5, 1.25]),
            "c_proj.bias": ([2], [1.1, -2.2]),
        },
    )

    write_case(
        root,
        "F-layer-selection",
        2,
        1,
        2,
        n_positions,
        [[1.0, 2.0], [3.0, -1.0]],
        {},
        layers={
            0: {
                "c_attn.weight": ([2, 6], [
                    1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
                    0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
                ]),
                "c_attn.bias": ([6], [0.1, 0.2, -0.1, 0.3, 0.4, -0.2]),
                "c_proj.weight": ([2, 2], [1.0, 0.0, 0.0, 1.0]),
                "c_proj.bias": ([2], [0.5, -0.5]),
            },
            1: {
                "c_attn.weight": ([2, 6], [
                    0.0, 1.0, 1.0, 0.0, -1.0, 0.5,
                    2.0, 0.0, 0.0, -2.0, 0.25, 1.5,
                ]),
                "c_attn.bias": ([6], [-0.4, 0.6, 0.2, -0.8, 1.0, 0.1]),
                "c_proj.weight": ([2, 2], [-1.5, 0.75, 0.25, 2.0]),
                "c_proj.bias": ([2], [-1.0, 1.5]),
            },
        },
    )
    # Layer-selection tests require separate outputs for layers 0 and 1.
    layer_case = root / "F-layer-selection"
    base_rows = [[1.0, 2.0], [3.0, -1.0]]
    layer_tensors = {
        0: {
            "c_attn.weight": ([2, 6], [1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0]),
            "c_attn.bias": ([6], [0.1,0.2,-0.1,0.3,0.4,-0.2]),
            "c_proj.weight": ([2,2], [1.0,0.0,0.0,1.0]),
            "c_proj.bias": ([2], [0.5,-0.5]),
        },
        1: {
            "c_attn.weight": ([2, 6], [0.0,1.0,1.0,0.0,-1.0,0.5,2.0,0.0,0.0,-2.0,0.25,1.5]),
            "c_attn.bias": ([6], [-0.4,0.6,0.2,-0.8,1.0,0.1]),
            "c_proj.weight": ([2,2], [-1.5,0.75,0.25,2.0]),
            "c_proj.bias": ([2], [-1.0,1.5]),
        },
    }
    for layer in (0, 1):
        tensors = layer_tensors[layer]
        expected = attention(
            base_rows,
            2,
            1,
            weight_matrix(tensors["c_attn.weight"]),
            tensors["c_attn.bias"][1],
            weight_matrix(tensors["c_proj.weight"]),
            tensors["c_proj.bias"][1],
        )
        (layer_case / f"expected-layer-{layer}.json").write_text(
            json.dumps(expected) + "\n", encoding="utf-8"
        )

    mlp_case = root / "G-mlp"
    mlp_case.mkdir(exist_ok=True)
    mlp_n_embd = 2
    mlp_n_inner = 3
    mlp_config = {
        "n_embd": mlp_n_embd,
        "n_head": 1,
        "n_layer": 1,
        "n_positions": n_positions,
        "n_inner": mlp_n_inner,
        "vocab_size": 50257,
    }
    (mlp_case / "config.json").write_text(
        json.dumps(mlp_config, indent=2) + "\n", encoding="utf-8"
    )
    mlp_input = [[1.0, 2.0], [-1.0, 0.5], [3.0, -2.0]]
    (mlp_case / "input.json").write_text(
        json.dumps(mlp_input) + "\n", encoding="utf-8"
    )
    mlp_tensors = {
        "h.0.mlp.c_fc.weight": ([2, 3], [
            1.0, 0.0, -1.0,
            0.0, 1.0, 1.0,
        ]),
        "h.0.mlp.c_fc.bias": ([3], [0.1, -0.2, 0.3]),
        "h.0.mlp.c_proj.weight": ([3, 2], [
            1.0, 0.5,
            -0.25, 1.5,
            0.75, -1.0,
        ]),
        "h.0.mlp.c_proj.bias": ([2], [0.2, -0.1]),
    }
    write_safetensors(mlp_case / "model.safetensors", mlp_tensors)
    c_fc_weight = weight_matrix(mlp_tensors["h.0.mlp.c_fc.weight"])
    c_proj_weight = weight_matrix(mlp_tensors["h.0.mlp.c_proj.weight"])
    mlp_expected = mlp(
        mlp_input,
        mlp_n_embd,
        c_fc_weight,
        mlp_tensors["h.0.mlp.c_fc.bias"][1],
        c_proj_weight,
        mlp_tensors["h.0.mlp.c_proj.bias"][1],
    )
    (mlp_case / "expected.json").write_text(
        json.dumps(mlp_expected) + "\n", encoding="utf-8"
    )

    logits_case = root / "H-logits"
    if logits_case.exists():
        shutil.rmtree(logits_case)
    logits_case.mkdir()
    logits_n_embd = 3
    logits_vocab_size = 4
    logits_config = {
        "n_embd": logits_n_embd,
        "n_head": 1,
        "n_layer": 1,
        "n_positions": n_positions,
        "vocab_size": logits_vocab_size,
    }
    (logits_case / "config.json").write_text(
        json.dumps(logits_config, indent=2) + "\n", encoding="utf-8"
    )
    logits_input = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]
    (logits_case / "input.json").write_text(
        json.dumps(logits_input) + "\n", encoding="utf-8"
    )
    wte = [
        [0.2, -0.1, 0.5],
        [-0.3, 0.4, 0.1],
        [0.7, 0.2, -0.2],
        [0.0, -0.5, 0.3],
    ]
    ln_f_weight = [1.1, 0.8, -0.6]
    ln_f_bias = [0.05, -0.1, 0.2]
    logits_tensors = {
        "wte.weight": ([logits_vocab_size, logits_n_embd],
                       [value for row in wte for value in row]),
        "ln_f.weight": ([logits_n_embd], ln_f_weight),
        "ln_f.bias": ([logits_n_embd], ln_f_bias),
    }
    write_safetensors(logits_case / "model.safetensors", logits_tensors)
    expected_logits = logits(logits_input, wte, ln_f_weight, ln_f_bias)
    (logits_case / "expected.json").write_text(
        json.dumps(expected_logits) + "\n", encoding="utf-8"
    )

    print(f"Generated deterministic attention/MLP/logits fixtures under {root}")


if __name__ == "__main__":
    main()
