mod codegen;
mod engine;
mod lexer;
mod parser;

use lexer::Token;
use logos::Logos;
use std::env;
use std::fs;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 3 || (args[1] != "run" && args[1] != "build") {
        eprintln!("OMNI Unified AI Programming Language v1.0.0");
        eprintln!("Usage:");
        eprintln!("  omni run <file.ai>     Run an OMNI program directly");
        eprintln!("  omni build <file.ai>   Compile an OMNI program into a standalone native binary");
        return;
    }

    let mode = &args[1];
    let filename = &args[2];
    let source = fs::read_to_string(filename)
        .unwrap_or_else(|_| panic!("Error: Could not read OMNI file '{}'", filename));

    println!("=== OMNI UNIFIED AI COMPILER v1.0.0 ===");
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

    // Static Compile-Time Verification (Runs for both 'run' and 'build')
    if let Err(err) = parser::verify_program(&tokens) {
        eprintln!("\n[BUILD FAILED] {}", err);
        return;
    }

    if mode == "build" {
        if let Err(err) = codegen::build_native_binary(filename, &tokens) {
            eprintln!("\n[AOT BUILD FAILED] {}", err);
        }
        return;
    }

    if let Err(err) = engine::run_program(&tokens) {
        eprintln!("\n[RUNTIME HALTED] {}", err);
        return;
    }

    println!("\n[COMPLETE] '{}' executed cleanly with zero Python!", filename);
}
