use crate::ast::{BinOp, Expr, Stmt};
use crate::lexer::Token;
use std::collections::HashMap;

pub struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    pub fn new(tokens: &'a [Token]) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn advance(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: Token) -> Result<(), String> {
        match self.advance() {
            Some(t) if t == expected => Ok(()),
            Some(other) => Err(format!("Syntax Error: Expected {:?}, found {:?}", expected, other)),
            None => Err(format!("Syntax Error: Unexpected end of file, expected {:?}", expected)),
        }
    }

    pub fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while self.peek().is_some() {
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(Token::LBrace)?;
        let mut stmts = Vec::new();
        while let Some(tok) = self.peek() {
            if *tok == Token::RBrace {
                self.advance();
                return Ok(stmts);
            }
            stmts.push(self.parse_stmt()?);
        }
        Err("Syntax Error: Unclosed '{' block".into())
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, String> {
        self.expect(Token::LParen)?;
        let mut args = Vec::new();
        if self.peek() != Some(&Token::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if self.peek() == Some(&Token::Comma) {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        self.expect(Token::RParen)?;
        Ok(args)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek().cloned() {
            Some(Token::Import) => {
                self.advance();
                match self.advance() {
                    Some(Token::StringLit(path)) => Ok(Stmt::Import(path)),
                    _ => Err("Expected file path string after 'import'".into()),
                }
            }
            Some(Token::Struct) => {
                self.advance();
                let name = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected struct name after 'struct'".into()),
                };
                self.expect(Token::LBrace)?;
                let mut fields = Vec::new();
                while let Some(tok) = self.peek() {
                    if *tok == Token::RBrace {
                        self.advance();
                        break;
                    }
                    let field_name = match self.advance() {
                        Some(Token::Ident(s)) => s,
                        _ => return Err("Expected field name in struct".into()),
                    };
                    self.expect(Token::Colon)?;
                    let type_str = match self.advance() {
                        Some(Token::Tensor) => {
                            while let Some(t) = self.peek() {
                                if *t == Token::Greater {
                                    self.advance();
                                    break;
                                }
                                self.advance();
                            }
                            "tensor".into()
                        }
                        Some(t) => format!("{:?}", t),
                        None => "any".into(),
                    };
                    if self.peek() == Some(&Token::Comma) {
                        self.advance();
                    }
                    fields.push((field_name, type_str));
                }
                Ok(Stmt::StructDef { name, fields })
            }
            Some(Token::Model) => {
                self.advance();
                let name = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected model name after 'model'".into()),
                };
                let body = self.parse_block()?;
                Ok(Stmt::ModelDef { name, body })
            }
            Some(Token::Fn) => {
                self.advance();
                let name = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected function name after 'fn'".into()),
                };
                self.expect(Token::LParen)?;
                let mut params = Vec::new();
                if self.peek() != Some(&Token::RParen) {
                    loop {
                        match self.advance() {
                            Some(Token::Ident(p)) => params.push(p),
                            _ => return Err("Expected parameter name in function signature".into()),
                        }
                        if self.peek() == Some(&Token::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(Token::RParen)?;
                let body = self.parse_block()?;
                Ok(Stmt::FnDef { name, params, body })
            }
            Some(Token::Call) => {
                self.advance();
                let name = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected function name after 'call'".into()),
                };
                let args = self.parse_arg_list()?;
                Ok(Stmt::CallFn { name, args })
            }
            Some(Token::For) => {
                self.advance();
                let var = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected loop variable after 'for'".into()),
                };
                self.expect(Token::In)?;
                let iterable = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::For { var, iterable, body })
            }
            Some(Token::While) => {
                self.advance();
                let condition = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While { condition, body })
            }
            Some(Token::Try) => {
                self.advance();
                let try_body = self.parse_block()?;
                self.expect(Token::Catch)?;
                let err_var = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected error variable name after 'catch'".into()),
                };
                let catch_body = self.parse_block()?;
                Ok(Stmt::TryCatch { try_body, err_var, catch_body })
            }
            Some(Token::Epoch) => {
                self.advance();
                let count = match self.advance() {
                    Some(Token::Number(n)) => n as usize,
                    _ => return Err("Expected epoch count number".into()),
                };
                let body = self.parse_block()?;
                Ok(Stmt::Epoch { count, body })
            }
            Some(Token::If) => {
                self.advance();
                let condition = self.parse_expr()?;
                let then_branch = self.parse_block()?;
                let else_branch = if self.peek() == Some(&Token::Else) {
                    self.advance();
                    self.parse_block()?
                } else {
                    Vec::new()
                };
                Ok(Stmt::If { condition, then_branch, else_branch })
            }
            Some(Token::Rule) => {
                self.advance();
                let name = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected rule name".into()),
                };
                if self.peek() == Some(&Token::LParen) {
                    self.advance();
                    while let Some(t) = self.peek() {
                        if *t == Token::RParen {
                            self.advance();
                            break;
                        }
                        self.advance();
                    }
                }
                self.expect(Token::LBrace)?;
                let mut constraints = Vec::new();
                while let Some(tok) = self.peek() {
                    if *tok == Token::RBrace {
                        self.advance();
                        break;
                    }
                    self.expect(Token::Require)?;
                    constraints.push(self.parse_expr()?);
                }
                Ok(Stmt::Rule { name, constraints })
            }
            Some(Token::Return) => {
                self.advance();
                let expr = self.parse_expr()?;
                Ok(Stmt::Return(expr))
            }
            Some(Token::Ident(name)) => {
                if self.tokens.get(self.pos + 1) == Some(&Token::Colon) {
                    self.advance();
                    self.advance();
                    self.expect(Token::Tensor)?;
                    self.expect(Token::Less)?;
                    let dtype = format!("{:?}", self.advance().unwrap_or(Token::F32));
                    self.expect(Token::Comma)?;
                    self.expect(Token::LBracket)?;
                    let rows = match self.advance() {
                        Some(Token::Number(n)) => n as usize,
                        _ => return Err(format!("Expected row dimension for '{}'", name)),
                    };
                    self.expect(Token::Comma)?;
                    let cols = match self.advance() {
                        Some(Token::Number(n)) => n as usize,
                        _ => return Err(format!("Expected col dimension for '{}'", name)),
                    };
                    self.expect(Token::RBracket)?;
                    self.expect(Token::Greater)?;
                    return Ok(Stmt::TensorDecl { name, dtype, rows, cols });
                }

                if self.tokens.get(self.pos + 1) == Some(&Token::Dot) && self.tokens.get(self.pos + 3) == Some(&Token::Assign) {
                    self.advance();
                    self.advance();
                    let field = match self.advance() {
                        Some(Token::Ident(f)) => f,
                        _ => return Err("Expected field name after '.'".into()),
                    };
                    self.advance();
                    let value = self.parse_expr()?;
                    return Ok(Stmt::FieldAssign { object: name, field, value });
                }

                if self.tokens.get(self.pos + 1) == Some(&Token::Assign) {
                    self.advance();
                    self.advance();
                    let value = self.parse_expr()?;
                    return Ok(Stmt::Assign { target: name, value });
                }

                let expr = self.parse_expr()?;
                Ok(Stmt::ExprStmt(expr))
            }
            Some(_) => {
                let expr = self.parse_expr()?;
                Ok(Stmt::ExprStmt(expr))
            }
            None => Err("Unexpected end of input".into()),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_logical()
    }

    fn parse_logical(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_comparison()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::AndAnd => BinOp::And,
                Token::OrOr => BinOp::Or,
                _ => break,
            };
            self.advance();
            let right = self.parse_comparison()?;
            left = Expr::Binary { left: Box::new(left), op, right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_comparison(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_term()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::EqEq => BinOp::Eq,
                Token::NotEq => BinOp::NotEq,
                Token::Greater => BinOp::Greater,
                Token::Less => BinOp::Less,
                Token::GreaterEq => BinOp::GreaterEq,
                Token::LessEq => BinOp::LessEq,
                _ => break,
            };
            self.advance();
            let right = self.parse_term()?;
            left = Expr::Binary { left: Box::new(left), op, right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_term(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_factor()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::Plus => BinOp::Add,
                Token::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let right = self.parse_factor()?;
            left = Expr::Binary { left: Box::new(left), op, right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_factor(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_postfix()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::Star => BinOp::Mul,
                Token::Slash => BinOp::Div,
                Token::MatMul => BinOp::MatMul,
                _ => break,
            };
            self.advance();
            let right = self.parse_postfix()?;
            left = Expr::Binary { left: Box::new(left), op, right: Box::new(right) };
        }
        Ok(left)
    }

    // Handles chained dot access (obj.field) AND indexing (list[0] or map["key"])
    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.peek() == Some(&Token::Dot) {
                self.advance();
                let field = match self.advance() {
                    Some(Token::Ident(f)) => f,
                    _ => return Err("Expected field name after '.'".into()),
                };
                expr = Expr::FieldAccess { object: Box::new(expr), field };
            } else if self.peek() == Some(&Token::LBracket) {
                self.advance();
                let idx_expr = self.parse_expr()?;
                self.expect(Token::RBracket)?;
                expr = Expr::Index { target: Box::new(expr), index: Box::new(idx_expr) };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.advance() {
            Some(Token::Number(n)) => Ok(Expr::Number(n)),
            Some(Token::StringLit(s)) => Ok(Expr::StringLit(s)),
            Some(Token::LParen) => {
                let expr = self.parse_expr()?;
                self.expect(Token::RParen)?;
                Ok(expr)
            }
            // Dynamic List Literal: [item1, item2, ...]
            Some(Token::LBracket) => {
                let mut items = Vec::new();
                if self.peek() != Some(&Token::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if self.peek() == Some(&Token::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(Token::RBracket)?;
                Ok(Expr::List(items))
            }
            // Dynamic Map / Dictionary Literal: {"key": val, ...}
            Some(Token::LBrace) => {
                let mut entries = Vec::new();
                if self.peek() != Some(&Token::RBrace) {
                    loop {
                        let key = match self.advance() {
                            Some(Token::StringLit(s)) => s,
                            Some(Token::Ident(s)) => s,
                            _ => return Err("Expected string key in map literal".into()),
                        };
                        self.expect(Token::Colon)?;
                        let val = self.parse_expr()?;
                        if self.peek() == Some(&Token::Comma) {
                            self.advance();
                        }
                        entries.push((key, val));
                        if self.peek() == Some(&Token::RBrace) {
                            break;
                        }
                    }
                }
                self.expect(Token::RBrace)?;
                Ok(Expr::Map(entries))
            }
            Some(tok @ (Token::Ident(_) | Token::Relu | Token::Softmax | Token::Mse | Token::Grad | Token::Train | Token::Infer | Token::Llm | Token::LlmConstrained | Token::Load | Token::Save | Token::Len | Token::Push | Token::Conv2d | Token::Pid | Token::Distance | Token::Lerp | Token::Clamp | Token::Random | Token::CaptureFrame | Token::LoadImage | Token::Shell | Token::SerialSend | Token::HttpGet | Token::Speak | Token::ListenMic | Token::SqlQuery | Token::MongoExec | Token::Tensor3d | Token::Conv3d | Token::Project3d | Token::LogicGate | Token::FftMagnitude | Token::CircuitSolve | Token::RlUpdate | Token::KgAssert | Token::KgQuery | Token::AstarPath | Token::ExplainWeights | Token::SanitizePrompt | Token::AuditBias | Token::SpikeNeuron | Token::QuantumState | Token::LoadHf | Token::OnnxInfer | Token::LoadGguf | Token::LoadSafetensors | Token::Mean | Token::StdDev | Token::Correlate | Token::Normalize | Token::Kmeans | Token::BitAnd | Token::BitOr | Token::BitXor | Token::BitShift)) => {
                let name = match tok {
                    Token::Ident(s) => s,
                    Token::Relu => "relu".into(),
                    Token::Softmax => "softmax".into(),
                    Token::Mse => "mse".into(),
                    Token::Grad => "grad".into(),
                    Token::Train => "train".into(),
                    Token::Infer => "infer".into(),
                    Token::Llm => "llm".into(),
                    Token::LlmConstrained => "llm_constrained".into(),
                    Token::Load => "load".into(),
                    Token::Save => "save".into(),
                    Token::Len => "len".into(),
                    Token::Push => "push".into(),
                    Token::Conv2d => "conv2d".into(),
                    Token::Pid => "pid".into(),
                    Token::Distance => "distance".into(),
                    Token::Lerp => "lerp".into(),
                    Token::Clamp => "clamp".into(),
                    Token::Random => "random".into(),
                    Token::CaptureFrame => "capture_frame".into(),
                    Token::LoadImage => "load_image".into(),
                    Token::Shell => "shell".into(),
                    Token::SerialSend => "serial_send".into(),
                    Token::HttpGet => "http_get".into(),
                    Token::Speak => "speak".into(),
                    Token::ListenMic => "listen_mic".into(),
                    Token::SqlQuery => "sql_query".into(),
                    Token::MongoExec => "mongo_exec".into(),
                    Token::Tensor3d => "tensor3d".into(),
                    Token::Conv3d => "conv3d".into(),
                    Token::Project3d => "project_3d".into(),
                    Token::LogicGate => "logic_gate".into(),
                    Token::FftMagnitude => "fft_magnitude".into(),
                    Token::CircuitSolve => "circuit_solve".into(),
                    Token::RlUpdate => "rl_update".into(),
                    Token::KgAssert => "kg_assert".into(),
                    Token::KgQuery => "kg_query".into(),
                    Token::AstarPath => "astar_path".into(),
                    Token::ExplainWeights => "explain_weights".into(),
                    Token::SanitizePrompt => "sanitize_prompt".into(),
                    Token::AuditBias => "audit_bias".into(),
                    Token::SpikeNeuron => "spike_neuron".into(),
                    Token::QuantumState => "quantum_state".into(),
                    Token::LoadHf => "load_hf".into(),
                    Token::OnnxInfer => "onnx_infer".into(),
                    Token::LoadGguf => "load_gguf".into(),
                    Token::LoadSafetensors => "load_safetensors".into(),
                    Token::Mean => "mean".into(),
                    Token::StdDev => "std_dev".into(),
                    Token::Correlate => "correlate".into(),
                    Token::Normalize => "normalize".into(),
                    Token::Kmeans => "kmeans".into(),
                    Token::BitAnd => "bit_and".into(),
                    Token::BitOr => "bit_or".into(),
                    Token::BitXor => "bit_xor".into(),
                    Token::BitShift => "bit_shift".into(),
                    _ => unreachable!(),
                };

                if self.peek() == Some(&Token::LParen) {
                    let args = self.parse_arg_list()?;
                    return Ok(Expr::Call { func: name, args });
                }

                if self.peek() == Some(&Token::LBrace) && name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    self.advance();
                    let mut fields = Vec::new();
                    while let Some(t) = self.peek() {
                        if *t == Token::RBrace {
                            self.advance();
                            break;
                        }
                        let f_name = match self.advance() {
                            Some(Token::Ident(s)) => s,
                            _ => return Err("Expected field name in struct initializer".into()),
                        };
                        self.expect(Token::Colon)?;
                        let f_val = self.parse_expr()?;
                        if self.peek() == Some(&Token::Comma) {
                            self.advance();
                        }
                        fields.push((f_name, f_val));
                    }
                    return Ok(Expr::StructInit { struct_name: name, fields });
                }

                Ok(Expr::Ident(name))
            }
            other => Err(format!("Syntax Error: Unexpected token in expression: {:?}", other)),
        }
    }
}

pub fn verify_ast(stmts: &[Stmt]) -> Result<(), String> {
    let mut shapes: HashMap<String, (usize, usize)> = HashMap::new();
    collect_shapes(stmts, &mut shapes);
    verify_stmts(stmts, &mut shapes)
}

fn collect_shapes(stmts: &[Stmt], shapes: &mut HashMap<String, (usize, usize)>) {
    for stmt in stmts {
        match stmt {
            Stmt::Import(path) => println!("[AST VERIFIED] Module Import: '{}'", path),
            Stmt::StructDef { name, fields } => println!("[AST VERIFIED] Registered Struct '{}' ({} fields)", name, fields.len()),
            Stmt::TensorDecl { name, dtype, rows, cols } => {
                println!("[AST VERIFIED] Tensor '{}': <{}, [{}, {}]>", name, dtype, rows, cols);
                shapes.insert(name.clone(), (*rows, *cols));
            }
            Stmt::FnDef { name, params, body } => {
                println!("[AST VERIFIED] Registered Function 'fn {}({:?})'", name, params);
                collect_shapes(body, shapes);
            }
            Stmt::ModelDef { body, .. } | Stmt::Epoch { body, .. } | Stmt::For { body, .. } | Stmt::While { body, .. } => {
                collect_shapes(body, shapes);
            }
            Stmt::If { then_branch, else_branch, .. } => {
                collect_shapes(then_branch, shapes);
                collect_shapes(else_branch, shapes);
            }
            Stmt::TryCatch { try_body, catch_body, .. } => {
                collect_shapes(try_body, shapes);
                collect_shapes(catch_body, shapes);
            }
            _ => {}
        }
    }
}

fn infer_expr_shape(expr: &Expr, shapes: &HashMap<String, (usize, usize)>) -> Result<Option<(usize, usize)>, String> {
    match expr {
        Expr::Ident(name) => Ok(shapes.get(name).cloned()),
        Expr::Binary { left, op: BinOp::MatMul, right } => {
            let l_shape = infer_expr_shape(left, shapes)?;
            let r_shape = infer_expr_shape(right, shapes)?;
            if let (Some((lr, lc)), Some((rr, rc))) = (l_shape, r_shape) {
                if lc != rr {
                    return Err(format!("SHAPE MISMATCH: Cannot multiply [{}, {}] by [{}, {}] ({} != {})!", lr, lc, rr, rc, lc, rr));
                }
                return Ok(Some((lr, rc)));
            }
            Ok(None)
        }
        Expr::Call { func, args } if (func == "relu" || func == "softmax") && !args.is_empty() => {
            infer_expr_shape(&args[0], shapes)
        }
        _ => Ok(None),
    }
}

fn verify_stmts(stmts: &[Stmt], shapes: &mut HashMap<String, (usize, usize)>) -> Result<(), String> {
    for stmt in stmts {
        match stmt {
            Stmt::Assign { target, value } => {
                if let Some((r, c)) = infer_expr_shape(value, shapes)? {
                    println!("[AST VERIFIED] '{}' -> Deduced Tensor Shape: [{}, {}]", target, r, c);
                    shapes.insert(target.clone(), (r, c));
                }
            }
            Stmt::Rule { name, constraints } => {
                println!("[AST VERIFIED] Formal Symbolic Rule '{}' ({} compound constraints)", name, constraints.len());
            }
            Stmt::FnDef { body, .. } | Stmt::ModelDef { body, .. } | Stmt::Epoch { body, .. } | Stmt::For { body, .. } | Stmt::While { body, .. } => {
                verify_stmts(body, shapes)?;
            }
            Stmt::If { then_branch, else_branch, .. } => {
                verify_stmts(then_branch, shapes)?;
                verify_stmts(else_branch, shapes)?;
            }
            Stmt::TryCatch { try_body, catch_body, .. } => {
                verify_stmts(try_body, shapes)?;
                verify_stmts(catch_body, shapes)?;
            }
            _ => {}
        }
    }
    Ok(())
}
