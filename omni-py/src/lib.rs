use pyo3::prelude::*;

/// Execute an OMNI .ai script directly from Python in native Rust memory
#[pyfunction]
fn run_code(code: String) -> PyResult<String> {
    let tmp = "/tmp/omni_py_eval.ai";
    std::fs::write(tmp, &code)?;
    let out = std::process::Command::new("omni").args(["run", tmp]).output()?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    } else {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            String::from_utf8_lossy(&out.stderr).to_string(),
        ))
    }
}

/// Fast zero-copy style Rust Softmax + Confidence deduction callable from Python
#[pyfunction]
fn verified_infer(logits: Vec<f64>, min_confidence: f64) -> PyResult<(usize, f64, bool)> {
    let max_val = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|v| (v - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let probs: Vec<f64> = exps.iter().map(|e| e / sum).collect();
    let (best_idx, &best_conf) = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap_or((0, &0.0));
    let passed_rule = best_conf >= min_confidence;
    Ok((best_idx, best_conf, passed_rule))
}

#[pymodule]
fn omni(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_code, m)?)?;
    m.add_function(wrap_pyfunction!(verified_infer, m)?)?;
    Ok(())
}
