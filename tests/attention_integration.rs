use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const ABSOLUTE_TOLERANCE: f64 = 1e-4;
static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

fn python_command() -> (String, Vec<String>) {
    for candidate in ["python", "python3"] {
        if Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
        {
            return (candidate.to_string(), vec![]);
        }
    }

    if Command::new("py")
        .args(["-3", "--version"])
        .output()
        .is_ok_and(|output| output.status.success())
    {
        return ("py".to_string(), vec!["-3".to_string()]);
    }
    panic!("Python 3 is required to generate local fixtures. Install it and add python to PATH.");
}

fn fixtures_dir(test_name: &str) -> PathBuf {
    let id = FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("inferon-{test_name}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let (python, prefix) = python_command();
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("generate_attention_fixtures.py");
    let mut command = Command::new(python);
    command.args(prefix);
    command.arg(script).arg("--out").arg(&dir);
    let output = command.output().expect("failed to run fixture generator");
    assert!(
        output.status.success(),
        "fixture generator failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    dir
}

fn run_attn(
    fixtures: &Path,
    case_name: &str,
    layer: usize,
    input_name: &str,
) -> (Output, Vec<Vec<f64>>) {
    let case_dir = fixtures.join(case_name);
    let binary = env!("CARGO_BIN_EXE_codecrafters-inference-engine");
    let output = Command::new(binary)
        .arg("attn")
        .arg(case_dir.join("model.safetensors"))
        .arg(case_dir.join("config.json"))
        .arg(layer.to_string())
        .arg(case_dir.join(input_name))
        .output()
        .expect("failed to launch Rust CLI");

    assert!(
        output.status.success(),
        "Rust CLI failed for {case_name}, layer {layer}\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout.clone()).expect("CLI stdout was not UTF-8");
    let parsed: Vec<Vec<f64>> =
        serde_json::from_str(&stdout).expect("CLI stdout was not a JSON 2D number array");
    assert!(
        parsed.iter().flatten().all(|value| value.is_finite()),
        "CLI emitted NaN or infinity"
    );
    (output, parsed)
}

fn read_expected(fixtures: &Path, case_name: &str, filename: &str) -> Vec<Vec<f64>> {
    let path = fixtures.join(case_name).join(filename);
    serde_json::from_slice(&fs::read(&path).unwrap())
        .unwrap_or_else(|error| panic!("failed to parse expected JSON {}: {error}", path.display()))
}

fn run_mlp(fixtures: &Path, case_name: &str, layer: usize) -> Vec<Vec<f64>> {
    let case_dir = fixtures.join(case_name);
    let binary = env!("CARGO_BIN_EXE_codecrafters-inference-engine");
    let output = Command::new(binary)
        .arg("mlp")
        .arg(case_dir.join("model.safetensors"))
        .arg(case_dir.join("config.json"))
        .arg(layer.to_string())
        .arg(case_dir.join("input.json"))
        .output()
        .expect("failed to launch Rust CLI");

    assert!(
        output.status.success(),
        "Rust CLI failed for {case_name}, MLP layer {layer}\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: Vec<Vec<f64>> =
        serde_json::from_slice(&output.stdout).expect("CLI stdout was not a JSON 2D number array");
    assert!(parsed.iter().flatten().all(|value| value.is_finite()));
    parsed
}

fn run_logits(fixtures: &Path, case_name: &str) -> Vec<Vec<f64>> {
    let case_dir = fixtures.join(case_name);
    let binary = env!("CARGO_BIN_EXE_codecrafters-inference-engine");
    let output = Command::new(binary)
        .arg("logits")
        .arg(case_dir.join("model.safetensors"))
        .arg(case_dir.join("config.json"))
        .arg(case_dir.join("input.json"))
        .output()
        .expect("failed to launch Rust CLI");

    assert!(
        output.status.success(),
        "Rust CLI failed for {case_name} logits\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: Vec<Vec<f64>> =
        serde_json::from_slice(&output.stdout).expect("CLI stdout was not a JSON 2D number array");
    assert!(parsed.iter().flatten().all(|value| value.is_finite()));
    parsed
}

fn assert_close(actual: &Vec<Vec<f64>>, expected: &Vec<Vec<f64>>, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: row count differs");
    for (row_index, (actual_row, expected_row)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            actual_row.len(),
            expected_row.len(),
            "{context}: embedding dimension differs at row {row_index}"
        );
        for (col_index, (actual_value, expected_value)) in
            actual_row.iter().zip(expected_row.iter()).enumerate()
        {
            assert!(
                (actual_value - expected_value).abs() <= ABSOLUTE_TOLERANCE,
                "{context}: mismatch at [{row_index}][{col_index}]: actual={actual_value}, expected={expected_value}, tolerance={ABSOLUTE_TOLERANCE}"
            );
        }
    }
}

#[test]
fn official_minimal_attention_matches_reference() {
    let fixtures = fixtures_dir("minimal");
    let (_, actual) = run_attn(&fixtures, "A-minimal", 0, "input.json");
    let expected = read_expected(&fixtures, "A-minimal", "expected.json");
    assert_close(&actual, &expected, "A-minimal");
}

#[test]
fn nontrivial_qkv_projection_and_output_projection_match() {
    let fixtures = fixtures_dir("nontrivial");
    let (_, actual) = run_attn(&fixtures, "B-matrix-bias-split", 0, "input.json");
    let expected = read_expected(&fixtures, "B-matrix-bias-split", "expected.json");
    assert_close(&actual, &expected, "B-matrix-bias-split");
}

#[test]
fn causal_mask_and_future_input_change_do_not_affect_earlier_rows() {
    let fixtures = fixtures_dir("causal");
    let (_, baseline) = run_attn(&fixtures, "C-causal-mask", 0, "input.json");
    let (_, changed) = run_attn(&fixtures, "C-causal-mask", 0, "input_changed.json");
    assert_close(
        &baseline,
        &read_expected(&fixtures, "C-causal-mask", "expected.json"),
        "C-causal baseline",
    );
    assert_close(
        &changed,
        &read_expected(&fixtures, "C-causal-mask", "expected_changed.json"),
        "C-causal changed",
    );
    assert!(
        (baseline[0][0] - changed[0][0]).abs() <= ABSOLUTE_TOLERANCE
            && (baseline[0][1] - changed[0][1]).abs() <= ABSOLUTE_TOLERANCE,
        "changing future input changed row 0"
    );
}

#[test]
fn softmax_stays_finite_and_normalized_by_reference() {
    let fixtures = fixtures_dir("stable");
    let (_, actual) = run_attn(&fixtures, "D-softmax-stability", 0, "input.json");
    let expected = read_expected(&fixtures, "D-softmax-stability", "expected.json");
    assert_close(&actual, &expected, "D-softmax-stability");
}

#[test]
fn c_attn_and_c_proj_biases_are_applied() {
    let fixtures = fixtures_dir("bias");
    let (_, actual) = run_attn(&fixtures, "E-projection-bias", 0, "input.json");
    let expected = read_expected(&fixtures, "E-projection-bias", "expected.json");
    assert_close(&actual, &expected, "E-projection-bias");
}

#[test]
fn layer_selection_runs_distinct_layer_zero_and_one_weights() {
    let fixtures = fixtures_dir("layers");
    let (_, layer_zero) = run_attn(&fixtures, "F-layer-selection", 0, "input.json");
    let (_, layer_one) = run_attn(&fixtures, "F-layer-selection", 1, "input.json");
    assert_close(
        &layer_zero,
        &read_expected(&fixtures, "F-layer-selection", "expected-layer-0.json"),
        "F-layer-0",
    );
    assert_close(
        &layer_one,
        &read_expected(&fixtures, "F-layer-selection", "expected-layer-1.json"),
        "F-layer-1",
    );
    assert!(
        layer_zero
            .iter()
            .flatten()
            .zip(layer_one.iter().flatten())
            .any(|(zero, one)| (zero - one).abs() > ABSOLUTE_TOLERANCE),
        "layer 0 and layer 1 outputs were identical"
    );
}

#[test]
fn mlp_expansion_gelu_and_projection_match_reference() {
    let fixtures = fixtures_dir("mlp");
    let actual = run_mlp(&fixtures, "G-mlp", 0);
    let expected = read_expected(&fixtures, "G-mlp", "expected.json");
    assert_close(&actual, &expected, "G-mlp");
}

#[test]
fn logits_apply_final_layer_norm_and_tied_embedding_projection() {
    let fixtures = fixtures_dir("logits");
    let actual = run_logits(&fixtures, "H-logits");
    let expected = read_expected(&fixtures, "H-logits", "expected.json");
    assert_close(&actual, &expected, "H-logits");
    assert_eq!(actual.len(), 2);
    assert!(actual.iter().all(|row| row.len() == 4));
}
