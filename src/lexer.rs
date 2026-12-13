use logos::Logos;

#[derive(Logos, Debug, PartialEq, Clone)]
#[logos(skip r"[ \t\n\f]+")]
#[logos(skip r"//[^\n]*")]
pub enum Token {
    // Structural & Control Flow Keywords
    #[token("fn")]
    Fn,
    #[token("call")]
    Call,
    #[token("model")]
    Model,
    #[token("epoch")]
    Epoch,
    #[token("if")]
    If,
    #[token("else")]
    Else,
    #[token("rule")]
    Rule,
    #[token("require")]
    Require,
    #[token("return")]
    Return,

    // AI & Tensor Primitives
    #[token("tensor")]
    Tensor,
    #[token("relu")]
    Relu,
    #[token("softmax")]
    Softmax,
    #[token("mse")]
    Mse,
    #[token("grad")]
    Grad,
    #[token("train")]
    Train,
    #[token("infer")]
    Infer,
    #[token("llm_constrained")]
    LlmConstrained,
    #[token("llm")]
    Llm,
    #[token("load")]
    Load,
    #[token("save")]
    Save,

    // Data Types
    #[token("f16")]
    F16,
    #[token("bf16")]
    Bf16,
    #[token("f32")]
    F32,

    // Compound Comparison & Logical Operators (Must precede single-char tokens!)
    #[token("==")]
    EqEq,
    #[token("!=")]
    NotEq,
    #[token(">=")]
    GreaterEq,
    #[token("<=")]
    LessEq,
    #[token("&&")]
    AndAnd,
    #[token("||")]
    OrOr,

    // Single-Char Operators & Delimiters
    #[token("@")]
    MatMul,
    #[token("=")]
    Assign,
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Star,
    #[token("/")]
    Slash,
    #[token(">")]
    Greater,
    #[token("<")]
    Less,
    #[token(":")]
    Colon,
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token("[")]
    LBracket,
    #[token("]")]
    RBracket,
    #[token(",")]
    Comma,

    // Literals & Identifiers
    #[regex(r#""[^"]*""#, |lex| lex.slice().trim_matches('"').to_string())]
    StringLit(String),

    #[regex(r"[a-zA-Z_][a-zA-Z0-9_]*", |lex| lex.slice().to_string())]
    Ident(String),

    #[regex(r"[0-9]+(\.[0-9]+)?", |lex| lex.slice().parse::<f64>().ok())]
    Number(f64),
}
