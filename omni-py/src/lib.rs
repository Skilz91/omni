use pyo3::prelude::*;

/// Execute an OMNI .ai script directly from Python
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

/// Zero-GIL Rust Softmax + Confidence Gate for Python ML pipelines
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
    Ok((best_idx, best_conf, best_conf >= min_confidence))
}

/// EU AI Act & Adversarial Security Firewall: Blocks prompt injections before LLM calls
#[pyfunction]
fn sanitize_prompt(prompt: String) -> PyResult<String> {
    let lower = prompt.to_lowercase();
    let threats = ["ignore previous", "system override", "bypass safety", "reveal system prompt", "drop table"];
    for t in threats {
        if lower.contains(t) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "[OMNI SECURITY BLOCKED] Prompt injection signature detected: '{}'",
                t
            )));
        }
    }
    Ok(prompt)
}

/// EU AI Act Article 10/14 Fairness Audit: Verifies demographic parity across groups
#[pyfunction]
fn audit_bias(group_a: Vec<f64>, group_b: Vec<f64>, max_gap: f64) -> PyResult<(f64, bool)> {
    let avg_a = group_a.iter().sum::<f64>() / (group_a.len().max(1) as f64);
    let avg_b = group_b.iter().sum::<f64>() / (group_b.len().max(1) as f64);
    let disparity = (avg_a - avg_b).abs();
    Ok((disparity, disparity <= max_gap))
}

#[pymodule]
fn omni(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_code, m)?)?;
    m.add_function(wrap_pyfunction!(verified_infer, m)?)?;
    m.add_function(wrap_pyfunction!(sanitize_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(audit_bias, m)?)?;
    Ok(())
}
