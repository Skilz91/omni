use logos::Logos;

#[derive(Logos, Debug, PartialEq, Clone)]
#[logos(skip r"[ \t\n\f]+")]
#[logos(skip r"//[^\n]*")]
pub enum Token {
    // OMNI Unified AI Keywords (All 4 Pillars + Modularity)
    #[token("fn")]
    Fn,
    #[token("call")]
    Call,
    #[token("tensor")]
    Tensor,
    #[token("model")]
    Model,
    #[token("epoch")]
    Epoch,
    #[token("relu")]
    Relu,
    #[token("softmax")]
    Softmax,
    #[token("grad")]
    Grad,
    #[token("train")]
    Train,
    #[token("mse")]
    Mse,
    #[token("infer")]
    Infer,
    #[token("rule")]
    Rule,
    #[token("require")]
    Require,
    #[token("llm")]
    Llm,
    #[token("load")]
    Load,
    #[token("save")]
    Save,
    #[token("return")]
    Return,

    // Native AI Data Types
    #[token("f16")]
    F16,
    #[token("bf16")]
    Bf16,
    #[token("f32")]
    F32,

    // Operators & Punctuation
    #[token("@")]
    MatMul,
    #[token("=")]
    Assign,
    #[token("+")]
    Plus,
    #[token("*")]
    Star,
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
    #[regex(r#""[^"]*""#, |lex| lex.slice().to_string())]
    StringLit(String),

    #[regex(r"[a-zA-Z_][a-zA-Z0-9_]*", |lex| lex.slice().to_string())]
    Ident(String),

    #[regex(r"[0-9]+(\.[0-9]+)?", |lex| lex.slice().parse::<f64>().ok())]
    Number(f64),
}
