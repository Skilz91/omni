mod webgen;
mod gpu;
mod ast;
mod codegen;
mod engine;
mod lexer;
mod parser;
mod server;

use lexer::Token;
use logos::Logos;
use parser::Parser;
use std::env;
use std::fs;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() >= 2 && args[1] == "repl" {
        engine::start_repl();
        return;
    }
    if args.len() >= 3 && args[1] == "new" {
        let proj = &args[2];
        let _ = std::fs::create_dir_all(proj);
        let starter = format!(
            "// Starter OMNI v2.9.0 Project: {}\nmodel {}Agent {{\n    x: tensor<f32, [1, 4]>\n    W: tensor<f32, [4, 2]>\n    probs = softmax(relu(x @ W))\n    conf = infer(probs)\n    rule SafeCheck(conf) {{\n        require conf > 0.20\n    }}\n    out = llm_constrained(\"Confidence is {{conf}}. Select status.\", \"READY | HOLD\")\n}}\n",
            proj, proj
        );
        let _ = std::fs::write(format!("{}/main.ai", proj), starter);
        println!("[OMNI CLI] Created new AI project at ./{}/main.ai", proj);
        println!("Run it with: omni run {}/main.ai", proj);
        return;
    }

    if args.len() < 3 || (args[1] != "run" && args[1] != "build" && args[1] != "serve" && args[1] != "web") {
        eprintln!("OMNI Industrial AI Compiler v2.9.0");
        eprintln!("Usage:");
        eprintln!("  omni repl              Start interactive AST AI shell");
        eprintln!("  omni run <file.ai>     Compile & execute an OMNI program");
        eprintln!("  omni build <file.ai>   Compile an OMNI program into a standalone native binary");
        eprintln!("  omni serve <file.ai>   Launch a production CORS-enabled REST API server on port 8080
  omni web <file.ai>     Generate TypeScript / Next.js SDK omni serve <file.ai>   Launch a production REST API server on port 8080 Browser UI bundle");
        return;
    }

    let mode = &args[1];
    let filename = &args[2];
    let source = fs::read_to_string(filename)
        .unwrap_or_else(|_| panic!("Error: Could not read OMNI file '{}'", filename));

    println!("=== OMNI INDUSTRIAL AI COMPILER v2.9.0 ===");
    println!("Target File: {}\n", filename);

    let mut lexer = Token::lexer(&source);
    let mut tokens = Vec::new();

    while let Some(token) = lexer.next() {
        match token {
            Ok(t) => tokens.push(t),
            Err(_) => {
                eprintln!("Lexer Syntax Error at: {}", lexer.slice());
                return;
            }
        }
    }

    let mut parser = Parser::new(&tokens);
    let ast = match parser.parse_program() {
        Ok(tree) => tree,
        Err(err) => {
            eprintln!("\n[SYNTAX ERROR] {}", err);
            return;
        }
    };

    if let Err(err) = parser::verify_ast(&ast) {
        eprintln!("\n[TYPE/SHAPE ERROR] {}", err);
        return;
    }

    if mode == "web" {
        if let Err(err) = webgen::generate_web_bundle(filename) { eprintln!("Web export error: {}", err); }
        return;
    }
    if mode == "serve" {
        server::start_api_server(filename, &ast, 8080);
        return;
    }

    if mode == "build" {
        if let Err(err) = codegen::build_native_binary(filename, &tokens) {
            eprintln!("\n[AOT BUILD FAILED] {}", err);
        }
        return;
    }

    let mut interpreter = engine::Interpreter::new();
    if let Err(err) = interpreter.eval_program(&ast) {
        eprintln!("\n[RUNTIME HALTED] {}", err);
        return;
    }

    println!("\n[COMPLETE] '{}' executed cleanly via OMNI AST Engine!", filename);
}
