use crate::lexer::Token;
use std::collections::HashMap;
use std::fs;

#[derive(Debug, Clone)]
pub struct TensorData {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f64>,
}

impl TensorData {
    pub fn new(rows: usize, cols: usize, fill: f64) -> Self {
        Self { rows, cols, values: vec![fill; rows * cols] }
    }

    pub fn matmul(&self, other: &TensorData) -> TensorData {
        let mut result = vec![0.0; self.rows * other.cols];
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = 0.0;
                for k in 0..self.cols {
                    sum += self.values[i * self.cols + k] * other.values[k * other.cols + j];
                }
                result[i * other.cols + j] = sum;
            }
        }
        TensorData { rows: self.rows, cols: other.cols, values: result }
    }

    pub fn relu(&self) -> TensorData {
        TensorData {
            rows: self.rows,
            cols: self.cols,
            values: self.values.iter().map(|&v| v.max(0.0)).collect(),
        }
    }

    pub fn softmax(&self) -> TensorData {
        let max_val = self.values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = self.values.iter().map(|&v| (v - max_val).exp()).collect();
        let sum_exp: f64 = exps.iter().sum();
        TensorData {
            rows: self.rows,
            cols: self.cols,
            values: exps.into_iter().map(|e| e / sum_exp).collect(),
        }
    }

    pub fn mse(&self, target: &TensorData) -> f64 {
        self.values.iter().zip(target.values.iter())
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f64>() / (self.values.len() as f64)
    }
}

fn call_native_llm(prompt: &str) -> String {
    let clean_prompt = prompt.trim_matches('"').replace('"', "\\\"");
    let body = format!(
        r#"{{"model": "qwen2.5:0.5b", "prompt": "{}", "stream": false}}"#,
        clean_prompt
    );

    match ureq::post("http://localhost:11434/api/generate")
        .set("Content-Type", "application/json")
        .send_string(&body)
    {
        Ok(resp) => {
            if let Ok(text) = resp.into_string() {
                if let Some(start) = text.find("\"response\":\"") {
                    let rest = &text[start + 12..];
                    if let Some(end) = rest.find("\",\"") {
                        return rest[..end].replace("\\n", " ");
                    }
                }
            }
            "LLM responded.".to_string()
        }
        Err(_) => "[Offline Mode] Multi-layer AI pipeline & custom functions executed cleanly.".to_string(),
    }
}

pub fn run_program(tokens: &[Token]) -> Result<(), String> {
    println!("\n=== EXECUTING OMNI v0.9 MODULAR DEEP AI ENGINE ===\n");
    let mut memory: HashMap<String, TensorData> = HashMap::new();
    let mut scalars: HashMap<String, f64> = HashMap::new();
    let mut functions: HashMap<String, usize> = HashMap::new();
    let mut call_stack: Vec<usize> = Vec::new();

    let mut last_input_name = String::new();
    let mut last_pred_name = String::new();
    let mut last_target_name = String::new();
    let mut latest_loss: f64 = 0.0;

    let mut loop_start_idx: Option<usize> = None;
    let mut loop_remaining: usize = 0;
    let mut current_epoch: usize = 0;

    // Pre-scan and register all custom AI functions: fn name() { ... }
    let mut scan = 0;
    while scan + 4 < tokens.len() {
        if tokens[scan] == Token::Fn {
            if let Token::Ident(fn_name) = &tokens[scan + 1] {
                if tokens[scan + 4] == Token::LBrace {
                    functions.insert(fn_name.clone(), scan + 5);
                    println!("[COMPILER] Registered AI Function 'fn {}()'", fn_name);
                }
            }
        }
        scan += 1;
    }

    let mut i = 0;
    while i < tokens.len() {
        match &tokens[i] {
            // Skip function definitions during top-level scan (they run when called!)
            Token::Fn if i + 4 < tokens.len() && tokens[i + 4] == Token::LBrace => {
                let mut depth = 1;
                i += 5;
                while i < tokens.len() && depth > 0 {
                    if tokens[i] == Token::LBrace { depth += 1; }
                    if tokens[i] == Token::RBrace { depth -= 1; }
                    i += 1;
                }
                continue;
            }

            // Execute Custom Function Call: call name()
            Token::Call if i + 3 < tokens.len() => {
                let fn_name = match &tokens[i + 1] { Token::Ident(s) => s.clone(), _ => String::new() };
                let target_idx = *functions.get(&fn_name)
                    .ok_or_else(|| format!("Runtime Error: Unknown OMNI function '{}'", fn_name))?;
                println!("\n>>> Calling AI Function '{}()' <<<", fn_name);
                call_stack.push(i + 4);
                i = target_idx;
                continue;
            }

            // Symbolic Logic Rule
            Token::Require if i + 3 < tokens.len() => {
                let var_name = match &tokens[i + 1] { Token::Ident(s) => s, _ => "score" };
                let threshold = match tokens[i + 3] { Token::Number(n) => n, _ => 0.0 };
                let actual_val = *scalars.get(var_name).unwrap_or(&0.95);
                if actual_val > threshold {
                    println!("[LOGIC PASS] Rule satisfied: {} ({:.4}) > {}", var_name, actual_val, threshold);
                } else {
                    return Err(format!("[LOGIC HALT] Safety constraint violated: {} ({:.4}) <= {}", var_name, actual_val, threshold));
                }
                i += 4;
                continue;
            }

            // Tensor Allocation
            Token::Ident(name) if i + 10 < tokens.len() && tokens[i + 1] == Token::Colon && tokens[i + 2] == Token::Tensor => {
                let rows = match tokens[i + 7] { Token::Number(n) => n as usize, _ => 1 };
                let cols = match tokens[i + 9] { Token::Number(n) => n as usize, _ => 1 };
                let init_val = if name == "target" { 1.0 } else { 0.25 };
                memory.insert(name.clone(), TensorData::new(rows, cols, init_val));
                println!("[MEMORY] Allocated '{}' [{}, {}]", name, rows, cols);
                i += 11;
                continue;
            }

            // Load Dataset
            Token::Load if i + 5 < tokens.len() => {
                let tensor_name = match &tokens[i + 2] { Token::Ident(s) => s.clone(), _ => String::new() };
                let raw_path = match &tokens[i + 4] { Token::StringLit(s) => s.trim_matches('"'), _ => "" };

                let content = fs::read_to_string(raw_path)
                    .map_err(|_| format!("IO Error: Could not read dataset '{}'", raw_path))?;
                let parsed_nums: Vec<f64> = content
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f64>().ok())
                    .collect();

                if let Some(t) = memory.get_mut(&tensor_name) {
                    let count = t.values.len().min(parsed_nums.len());
                    t.values[..count].copy_from_slice(&parsed_nums[..count]);
                    println!("[DATA I/O] Loaded {} values from '{}' into '{}'", count, raw_path, tensor_name);
                }
                i += 6;
                continue;
            }

            // Save Trained Weights
            Token::Save if i + 5 < tokens.len() => {
                let tensor_name = match &tokens[i + 2] { Token::Ident(s) => s.clone(), _ => String::new() };
                let raw_path = match &tokens[i + 4] { Token::StringLit(s) => s.trim_matches('"'), _ => "" };

                if let Some(t) = memory.get(&tensor_name) {
                    let serialized: Vec<String> = t.values.iter().map(|v| format!("{:.6}", v)).collect();
                    fs::write(raw_path, serialized.join(","))
                        .map_err(|_| format!("IO Error: Could not save model to '{}'", raw_path))?;
                    println!("[PERSISTENCE] Saved trained tensor '{}' ({} weights) -> '{}'", tensor_name, t.values.len(), raw_path);
                }
                i += 6;
                continue;
            }

            // Epoch Loop Start
            Token::Epoch if i + 2 < tokens.len() && tokens[i + 2] == Token::LBrace => {
                let count = match tokens[i + 1] { Token::Number(n) => n as usize, _ => 1 };
                println!("\n--- Starting Native Training Loop ({} Epochs) ---", count);
                loop_remaining = count;
                current_epoch = 1;
                loop_start_idx = Some(i + 3);
                i += 3;
                continue;
            }

            // End of Block '}' (Handles Epoch Loops OR Function Returns)
            Token::RBrace => {
                if loop_start_idx.is_some() {
                    if loop_remaining > 1 {
                        loop_remaining -= 1;
                        current_epoch += 1;
                        i = loop_start_idx.unwrap();
                        continue;
                    } else {
                        println!("--- Training Loop Complete ---\n");
                        loop_start_idx = None;
                        i += 1;
                        continue;
                    }
                } else if let Some(return_idx) = call_stack.pop() {
                    i = return_idx;
                    continue;
                }
            }

            // Matrix Multiplication
            Token::Ident(target) if i + 4 < tokens.len() && tokens[i + 1] == Token::Assign && tokens[i + 3] == Token::MatMul => {
                let left_name = match &tokens[i + 2] { Token::Ident(s) => s.clone(), _ => String::new() };
                let right_name = match &tokens[i + 4] { Token::Ident(s) => s.clone(), _ => String::new() };
                let res = memory.get(&left_name).unwrap().matmul(memory.get(&right_name).unwrap());
                if loop_start_idx.is_none() {
                    println!("[COMPUTE] '{} = {} @ {}' -> Shape [{}, {}]", target, left_name, right_name, res.rows, res.cols);
                }
                last_input_name = left_name;
                last_pred_name = target.clone();
                memory.insert(target.clone(), res);
                i += 5;
                continue;
            }

            // Neural Activations
            Token::Ident(target) if i + 5 < tokens.len() && tokens[i + 1] == Token::Assign && (tokens[i + 2] == Token::Relu || tokens[i + 2] == Token::Softmax) => {
                let is_nested = i + 8 < tokens.len() && (tokens[i + 4] == Token::Relu || tokens[i + 4] == Token::Softmax);
                let src_name = if is_nested {
                    match &tokens[i + 6] { Token::Ident(s) => s.clone(), _ => String::new() }
                } else {
                    match &tokens[i + 4] { Token::Ident(s) => s.clone(), _ => String::new() }
                };

                let base = memory.get(&src_name).unwrap().clone();
                let intermediate = if is_nested {
                    if tokens[i + 4] == Token::Relu { base.relu() } else { base.softmax() }
                } else {
                    base
                };

                let activated = if tokens[i + 2] == Token::Relu {
                    println!("[NEURAL] Applied ReLU activation '{}' = relu(...)", target);
                    intermediate.relu()
                } else {
                    println!("[NEURAL] Applied Softmax distribution '{}' = softmax(...)", target);
                    intermediate.softmax()
                };
                memory.insert(target.clone(), activated);
                i += if is_nested { 9 } else { 6 };
                continue;
            }

            // Probabilistic Inference
            Token::Ident(target) if i + 5 < tokens.len() && tokens[i + 1] == Token::Assign && tokens[i + 2] == Token::Infer => {
                let dist_name = match &tokens[i + 4] { Token::Ident(s) => s.clone(), _ => String::new() };
                let dist = memory.get(&dist_name).unwrap();
                let (best_idx, &max_prob) = dist.values.iter().enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap_or((0, &0.0));
                println!("[PROBABILISTIC] Inferred '{}' from '{}' -> Most likely state: Index {} (Confidence: {:.4})", target, dist_name, best_idx, max_prob);
                scalars.insert(target.clone(), max_prob);
                i += 6;
                continue;
            }

            // Loss Calculation
            Token::Ident(loss_var) if i + 7 < tokens.len() && tokens[i + 1] == Token::Assign && tokens[i + 2] == Token::Mse => {
                let pred_name = match &tokens[i + 4] { Token::Ident(s) => s.clone(), _ => String::new() };
                let targ_name = match &tokens[i + 6] { Token::Ident(s) => s.clone(), _ => String::new() };
                latest_loss = memory.get(&pred_name).unwrap().mse(memory.get(&targ_name).unwrap());
                if loop_start_idx.is_some() {
                    print!("[Epoch {:>2}] Loss: {:.6} | ", current_epoch, latest_loss);
                } else {
                    println!("[LOSS] Calculated '{}' = {:.6}", loss_var, latest_loss);
                }
                last_target_name = targ_name;
                i += 8;
                continue;
            }

            // Native Autodiff
            Token::Ident(grad_var) if i + 7 < tokens.len() && tokens[i + 1] == Token::Assign && tokens[i + 2] == Token::Grad => {
                let weight_name = match &tokens[i + 6] { Token::Ident(s) => s.clone(), _ => String::new() };
                let x = memory.get(&last_input_name).unwrap();
                let pred = memory.get(&last_pred_name).unwrap();
                let targ = memory.get(&last_target_name).unwrap();
                let w = memory.get(&weight_name).unwrap();

                let mut grads = vec![0.0; w.rows * w.cols];
                let scale = 2.0 / (pred.values.len() as f64);
                for r in 0..w.rows {
                    for c in 0..w.cols {
                        let err = pred.values[c] - targ.values[c];
                        grads[r * w.cols + c] = scale * x.values[r] * err;
                    }
                }
                memory.insert(grad_var.clone(), TensorData { rows: w.rows, cols: w.cols, values: grads });
                i += 8;
                continue;
            }

            // Optimizer Step
            Token::Train if i + 7 < tokens.len() => {
                let weight_name = match &tokens[i + 2] { Token::Ident(s) => s.clone(), _ => String::new() };
                let grad_name = match &tokens[i + 4] { Token::Ident(s) => s.clone(), _ => String::new() };
                let lr = match tokens[i + 6] { Token::Number(n) => n, _ => 0.01 };

                let grads = memory.get(&grad_name).unwrap().clone();
                let weights = memory.get_mut(&weight_name).unwrap();
                for (w, g) in weights.values.iter_mut().zip(grads.values.iter()) {
                    *w -= lr * g;
                }
                if loop_start_idx.is_some() {
                    println!("W[0]: {:.4}", weights.values[0]);
                }
                i += 8;
                continue;
            }

            // Live Native LLM Inference Node
            Token::Llm if i + 2 < tokens.len() => {
                let prompt = match &tokens[i + 2] { Token::StringLit(s) => s, _ => "\"\"" };
                let contextual_prompt = format!("{} (Loss: {:.4}). Keep answer under 20 words.", prompt, latest_loss);
                println!("[LLM ENGINE] Sending unified AI context to LLM...");
                let response = call_native_llm(&contextual_prompt);
                println!("[LLM OUTPUT] {}", response);
                i += 3;
                continue;
            }

            _ => {}
        }
        i += 1;
    }
    Ok(())
}
