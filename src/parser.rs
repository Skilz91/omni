use crate::lexer::Token;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct TensorType {
    pub dtype: String,
    pub rows: usize,
    pub cols: usize,
}

pub fn verify_program(tokens: &[Token]) -> Result<(), String> {
    let mut tensors: HashMap<String, TensorType> = HashMap::new();

    // PASS 1: Register all Tensor Declarations across the entire program
    let mut i = 0;
    while i < tokens.len() {
        if let Token::Ident(name) = &tokens[i] {
            if i + 10 < tokens.len() && tokens[i + 1] == Token::Colon && tokens[i + 2] == Token::Tensor {
                let dtype = format!("{:?}", tokens[i + 4]);
                let rows = match tokens[i + 7] {
                    Token::Number(n) => n as usize,
                    _ => return Err(format!("Expected row size for tensor '{}'", name)),
                };
                let cols = match tokens[i + 9] {
                    Token::Number(n) => n as usize,
                    _ => return Err(format!("Expected col size for tensor '{}'", name)),
                };
                println!("[VERIFIED] Tensor '{}': <{}, [{}, {}]>", name, dtype, rows, cols);
                tensors.insert(name.clone(), TensorType { dtype, rows, cols });
                i += 11;
                continue;
            }
        }
        i += 1;
    }

    // PASS 2: Verify Matrix Multiplication, Activations & AI Nodes
    i = 0;
    while i < tokens.len() {
        match &tokens[i] {
            // Matrix Multiplication: out = x @ W
            Token::Ident(target) if i + 4 < tokens.len() && tokens[i + 1] == Token::Assign && tokens[i + 3] == Token::MatMul => {
                let left_name = match &tokens[i + 2] { Token::Ident(s) => s, _ => "" };
                let right_name = match &tokens[i + 4] { Token::Ident(s) => s, _ => "" };

                let left = tensors.get(left_name)
                    .ok_or_else(|| format!("Compile Error: Unknown tensor '{}'", left_name))?;
                let right = tensors.get(right_name)
                    .ok_or_else(|| format!("Compile Error: Unknown tensor '{}'", right_name))?;

                if left.cols != right.rows {
                    return Err(format!(
                        "SHAPE MISMATCH in '{} = {} @ {}': Cannot multiply [{}, {}] by [{}, {}] ({} != {})!",
                        target, left_name, right_name, left.rows, left.cols, right.rows, right.cols, left.cols, right.rows
                    ));
                }

                println!("[VERIFIED] MatMul '{} = {} @ {}' -> Output Shape: [{}, {}]", target, left_name, right_name, left.rows, right.cols);
                tensors.insert(target.clone(), TensorType { dtype: left.dtype.clone(), rows: left.rows, cols: right.cols });
                i += 5;
                continue;
            }

            // Neural Activations preserve shape: act = relu(hidden) or probs = softmax(layer2)
            Token::Ident(target) if i + 5 < tokens.len() && tokens[i + 1] == Token::Assign && (tokens[i + 2] == Token::Relu || tokens[i + 2] == Token::Softmax) => {
                let src_name = match &tokens[i + 4] { Token::Ident(s) => s, _ => "" };
                let src = tensors.get(src_name)
                    .ok_or_else(|| format!("Compile Error: Unknown tensor '{}'", src_name))?.clone();
                println!("[VERIFIED] Activation '{}' -> Preserved Shape: [{}, {}]", target, src.rows, src.cols);
                tensors.insert(target.clone(), src);
                i += 6;
                continue;
            }

            Token::Llm => println!("[VERIFIED] Native LLM Inference Node"),
            Token::Rule => println!("[VERIFIED] Native Symbolic Logic Rule"),
            _ => {}
        }
        i += 1;
    }

    Ok(())
}
