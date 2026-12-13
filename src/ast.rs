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
    List(Vec<Expr>),
    Map(Vec<(String, Expr)>),
    Index {
        target: Box<Expr>,
        index: Box<Expr>,
    },
    FieldAccess {
        object: Box<Expr>,
        field: String,
    },
    StructInit {
        struct_name: String,
        fields: Vec<(String, Expr)>,
    },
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
    Import(String),
    StructDef {
        name: String,
        fields: Vec<(String, String)>,
    },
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
    FieldAssign {
        object: String,
        field: String,
        value: Expr,
    },
    ExprStmt(Expr),
    If {
        condition: Expr,
        then_branch: Vec<Stmt>,
        else_branch: Vec<Stmt>,
    },
    For {
        var: String,
        iterable: Expr,
        body: Vec<Stmt>,
    },
    While {
        condition: Expr,
        body: Vec<Stmt>,
    },
    TryCatch {
        try_body: Vec<Stmt>,
        err_var: String,
        catch_body: Vec<Stmt>,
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
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    ModelDef {
        name: String,
        body: Vec<Stmt>,
    },
    CallFn {
        name: String,
        args: Vec<Expr>,
    },
    Return(Expr),
}
