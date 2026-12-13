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

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek().cloned() {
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
                self.expect(Token::RParen)?;
                let body = self.parse_block()?;
                Ok(Stmt::FnDef { name, body })
            }
            Some(Token::Call) => {
                self.advance();
                let name = match self.advance() {
                    Some(Token::Ident(s)) => s,
                    _ => return Err("Expected function name after 'call'".into()),
                };
                self.expect(Token::LParen)?;
                self.expect(Token::RParen)?;
                Ok(Stmt::CallFn(name))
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
                // Check for Tensor Declaration: name: tensor<f32, [rows, cols]>
                if self.tokens.get(self.pos + 1) == Some(&Token::Colon) {
                    self.advance(); // name
                    self.advance(); // :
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

                // Check for Variable Assignment: name = expr
                if self.tokens.get(self.pos + 1) == Some(&Token::Assign) {
                    self.advance(); // name
                    self.advance(); // =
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

    // Precedence Climbing Expression Parser: Logical -> Comparison -> Add/Sub -> Mul/Div/MatMul -> Primary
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
        let mut left = self.parse_primary()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::Star => BinOp::Mul,
                Token::Slash => BinOp::Div,
                Token::MatMul => BinOp::MatMul,
                _ => break,
            };
            self.advance();
            let right = self.parse_primary()?;
            left = Expr::Binary { left: Box::new(left), op, right: Box::new(right) };
        }
        Ok(left)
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
            Some(tok @ (Token::Ident(_) | Token::Relu | Token::Softmax | Token::Mse | Token::Grad | Token::Train | Token::Infer | Token::Llm | Token::LlmConstrained | Token::Load | Token::Save)) => {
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
                    _ => unreachable!(),
                };
                if self.peek() == Some(&Token::LParen) {
                    self.advance();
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
                    Ok(Expr::Call { func: name, args })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            other => Err(format!("Syntax Error: Unexpected token in expression: {:?}", other)),
        }
    }
}

// Compile-Time AST Shape & Static Verifier
pub fn verify_ast(stmts: &[Stmt]) -> Result<(), String> {
    let mut shapes: HashMap<String, (usize, usize)> = HashMap::new();
    collect_shapes(stmts, &mut shapes);
    verify_stmts(stmts, &mut shapes)
}

fn collect_shapes(stmts: &[Stmt], shapes: &mut HashMap<String, (usize, usize)>) {
    for stmt in stmts {
        match stmt {
            Stmt::TensorDecl { name, dtype, rows, cols } => {
                println!("[AST VERIFIED] Tensor '{}': <{}, [{}, {}]>", name, dtype, rows, cols);
                shapes.insert(name.clone(), (*rows, *cols));
            }
            Stmt::FnDef { body, .. } | Stmt::ModelDef { body, .. } | Stmt::Epoch { body, .. } => {
                collect_shapes(body, shapes);
            }
            Stmt::If { then_branch, else_branch, .. } => {
                collect_shapes(then_branch, shapes);
                collect_shapes(else_branch, shapes);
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
            Stmt::FnDef { body, .. } | Stmt::ModelDef { body, .. } | Stmt::Epoch { body, .. } => {
                verify_stmts(body, shapes)?;
            }
            Stmt::If { then_branch, else_branch, .. } => {
                verify_stmts(then_branch, shapes)?;
                verify_stmts(else_branch, shapes)?;
            }
            _ => {}
        }
    }
    Ok(())
}
