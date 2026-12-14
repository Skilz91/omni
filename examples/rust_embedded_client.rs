// Rust / Systems Embedded Integration
use std::process::Command;

fn main() {
    let out = Command::new("omni")
        .args(["run", "examples/eu_ai_act_policy.ai"])
        .output()
        .expect("Failed to execute OMNI runtime");
    println!("{}", String::from_utf8_lossy(&out.stdout));
}
