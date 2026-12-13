#[derive(Debug, Clone, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    MatMul,
    Eq,
    NotEq,
    Greater,
    Less,
    GreaterEq,
    LessEq,
    And,
    Or,
}

#[derive(Debug, Clone)]
pub enum Expr {
    Number(f64),
    StringLit(String),
    Ident(String),
    Binary {
        left: Box<Expr>,
        op: BinOp,
        right: Box<Expr>,
    },
    Call {
        func: String,
        args: Vec<Expr>,
    },
}

#[derive(Debug, Clone)]
pub enum Stmt {
    TensorDecl {
        name: String,
        dtype: String,
        rows: usize,
        cols: usize,
    },
    Assign {
        target: String,
        value: Expr,
    },
    ExprStmt(Expr),
    If {
        condition: Expr,
        then_branch: Vec<Stmt>,
        else_branch: Vec<Stmt>,
    },
    Epoch {
        count: usize,
        body: Vec<Stmt>,
    },
    Rule {
        name: String,
        constraints: Vec<Expr>,
    },
    FnDef {
        name: String,
        body: Vec<Stmt>,
    },
    ModelDef {
        name: String,
        body: Vec<Stmt>,
    },
    CallFn(String),
    Return(Expr),
}
