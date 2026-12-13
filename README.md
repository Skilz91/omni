# OMNI Unified AI Programming Language (v1.0.0)

OMNI is a standalone, pure-Rust AI programming language designed to replace Python and fragmented AI toolchains by unifying all four paradigms of AI into a single syntax and compiler:

1. **Connectionist Deep Learning:** First-class `tensor<dtype, [rows, cols]>`, compile-time shape verification, `@` matrix multiplication, `relu`, `softmax`, `mse`, `grad`, `train`, and `epoch` loops.
2. **Generative LLMs:** Native `llm("...")` inference nodes with real-time neural context injection.
3. **Probabilistic Reasoning:** Native `infer(dist)` state and confidence deduction.
4. **Symbolic Logic:** Compile-time and runtime safety guardrails (`rule` / `require`).

## Quick Start
```bash
# Run an OMNI program directly
omni run deep_omni.ai

# Compile an OMNI program into a standalone native executable
omni build deep_omni.ai
./deep_omni
