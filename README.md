This is a starting point for Rust solutions to the
["Build Your Own Inference Engine" Challenge](https://codecrafters.io/challenges/inference-engine).

In this challenge, you'll build a program that loads GPT-2's weights and writes
the next token IDs. Along the way you'll learn about attention, the transformer,
and more.

**Note**: If you're viewing this repo on GitHub, head over to
[codecrafters.io](https://codecrafters.io) to try the challenge.

# Passing the first stage

The entry point for your inference engine is in `src/main.rs`. Study and
uncomment the relevant code, and then run the command below to execute the tests
on our servers:

```sh
codecrafters submit
```

That's all!

# Stage 2 & beyond

Note: This section is for stages 2 and beyond.

1. Ensure you have `cargo (1.96)` installed locally
1. Run `./your_program.sh` to run your inference engine, which is implemented in
   `src/main.rs`. This command compiles your Rust project, so it might be slow
   the first time you run it. Subsequent runs will be fast.
1. Run `codecrafters submit` to submit your solution to CodeCrafters. Test
   output will be streamed to your terminal.

# Testing locally

The `your_program.sh` script reads the files you pass on the command line. For
example:

```sh
mkdir -p /tmp/testing && cd /tmp/testing
/path/to/your/repo/your_program.sh inspect model.safetensors
```

To make this easier to type out, you could add a
[shell alias](https://shapeshed.com/unix-alias/):

```sh
alias myengine=/path/to/your/repo/your_program.sh

mkdir -p /tmp/testing && cd /tmp/testing
myengine inspect model.safetensors
```

# Running GPT-2

The last stage runs your engine on GPT-2's real weights. To try it locally,
download them into your testing folder, outside this repository, so the 548 MB
file never ends up in a commit:

```sh
mkdir -p /tmp/testing && cd /tmp/testing
curl -L -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
```

That stage's instructions list the `config.json`, `ids.json`, and `tokens.json`
to run it with.

On Windows PowerShell, run the complete generation pipeline with:

```powershell
cargo run --release -- generate `
  "C:\Users\adgha\gpt inferon\model.safetensors" `
  "C:\Users\adgha\gpt inferon\config.json" `
  "C:\Users\adgha\gpt inferon\ids.json" `
  "C:\Users\adgha\gpt inferon\tokens.json"
```

The paths are passed as separate arguments, so quoting preserves the checkpoint
directory's space. `tokens.json` supplies the generation length through its
`count` field.

# Local synthetic test harness

The synthetic harness validates the real Rust executable without private model
weights or the CodeCrafters hosted runner. It is useful for every future stage:
fixtures are generated deterministically, and each CLI result is checked against
an independent Python reference implementation.

## Requirements

Only Python 3 is needed to generate fixtures. It uses the Python standard library;
there are no third-party packages to install.

On Windows PowerShell, verify Python is available with:

```powershell
python --version
```

If `python` is not available, install Python 3 and enable "Add python.exe to PATH",
or use the Windows Python launcher (`py -3 --version`). The integration test accepts
`python`, `python3`, or `py -3`.

## Run all tests

From the repository root:

```powershell
cargo test
```

`cargo test` first compiles the Rust binary, then runs unit tests and integration
tests. Integration tests automatically run
`scripts/generate_attention_fixtures.py`, write temporary fixtures, launch the
compiled Rust executable, and compare stdout JSON using an absolute tolerance of
`1e-4`. No network access is required.

The unit tests also compare deterministic two-layer GPT-2-shaped logits from a
full-prefix forward pass against prefill followed by one-token cached decoding.
They cover several prompt lengths, every decode step through the context limit,
and each layer's cache length. Comparisons use an absolute tolerance of `1e-5`;
the current synthetic fixture measured a maximum absolute difference of `0`.
Real checkpoints may exhibit small floating-point roundoff differences because
of operation ordering.

To generate fixture files for manual inspection:

```powershell
python scripts/generate_attention_fixtures.py --out tests\fixtures\attention
```

The generated cases cover the official 1-D example, nontrivial 2-D projections,
causal masking, large-logit softmax stability, both biases, layer 0 versus
layer 1, MLP expansion/GELU/projection, and final logits. The generator writes
`config.json`, `input.json`, `model.safetensors`, and independent `expected*.json`
files.

## Fixture format

`model.safetensors` is written in the actual binary safetensors layout: an 8-byte
little-endian header length, an 8-byte-aligned UTF-8 JSON header, and consecutive
little-endian F32 tensor data. Header shapes and byte offsets are validated by the
Rust loader.

All primary weights use explicit, reproducible values. The fixture script supports
multiple attention layers and tensors named:

- `h.L.attn.c_attn.weight`, shape `[n_embd, 3*n_embd]`
- `h.L.attn.c_attn.bias`, shape `[3*n_embd]`
- `h.L.attn.c_proj.weight`, shape `[n_embd, n_embd]`
- `h.L.attn.c_proj.bias`, shape `[n_embd]`

## Reference calculation

The Python reference is intentionally separate from Rust code. It performs matrix
projection, Q/K/V splitting, scaled dot products, causal masking, stable softmax,
weighted value aggregation, and output projection. It does not call the Rust binary
or reuse any Rust attention implementation.

The attention CLI syntax is:

```powershell
.\target\debug\codecrafters-inference-engine.exe attn model.safetensors config.json 0 input.json
```

The MLP CLI takes the same inputs and selected layer:

```powershell
.\target\debug\codecrafters-inference-engine.exe mlp model.safetensors config.json 0 input.json
```

The logits CLI accepts the final hidden-state rows and returns one vocabulary
logit row per input position. It applies `ln_f` and projects through the
transposed, tied `wte.weight` matrix:

```powershell
.\target\debug\codecrafters-inference-engine.exe logits model.safetensors config.json hidden.json
```

The `generate` CLI decodes a requested number of token IDs. Its `tokens.json`
input contains a `count` field. Without `temperature`, decoding is greedy and
does not read from stdin. With `temperature` (and optional `top_p`, defaulting
to `1`), it samples from the temperature-scaled probabilities after nucleus
filtering. Sampling reads exactly one value in `[0, 1]` per generated token from
stdin, one value per line:

```powershell
.\target\debug\codecrafters-inference-engine.exe generate model.safetensors config.json ids.json tokens.json
```

For example, the sampling options can be
`{"count":2,"temperature":0.8,"top_p":0.9,"repetition_penalty":1.2}`.
`repetition_penalty` defaults to `1` and must be at least `1`. It applies to
all prompt and generated token IDs in greedy and sampled decoding.
An optional `eos_token_id` stops generation after that token is emitted; the
EOS token is included in the returned token IDs.
The command prints only the newly generated IDs as a JSON array. Greedy decoding
chooses the lower token ID when logits tie.

The output must be a JSON array of rows; malformed output, NaN, infinity, wrong
row counts, wrong embedding dimensions, and values outside the tolerance fail the
test.

## Adding an attention fixture

1. Add a case in `scripts/generate_attention_fixtures.py` using `write_case`.
2. Supply deterministic matrices, biases, config values, and input rows.
3. Let `attention` in the same script generate the independent expected JSON.
4. Add or extend an integration test in `tests/attention_integration.rs` that
   launches `attn` and calls `assert_close`.

## Extending to future stages

Keep stage fixtures in `tests/fixtures`, reusable generation in `scripts`, and
independent calculations in the reference script or a dedicated reference module.
Integration tests should always launch the compiled Rust executable and pass the
same arguments used by CodeCrafters; unit tests should remain limited to isolated
tensor and numerical operations.
