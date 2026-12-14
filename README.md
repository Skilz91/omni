# ω OMNI v2.9.0 — The EU AI Act–Ready, Zero-Hallucination AI Programming Language

**OMNI** is a standalone, pure-Rust AI programming language and runtime engineered for **verifiable, on-premise, zero-hallucination AI systems**.

Unlike fragmented Python toolchains where LLMs can hallucinate or leak sensitive data to external clouds, OMNI unifies **Deep Learning (Vulkan GPU / Rayon CPU)**, **Formal Grammar-Constrained LLMs**, **Symbolic Safety Rules**, **Explainable AI (XAI)**, **Robotics/Vision**, and **Enterprise Bridges** into a single compiled language.

## Why Enterprises & Developers Choose OMNI
- **EU AI Act & GDPR Ready by Design:** Runs 100% locally on your hardware with built-in demographic bias auditing (`audit_bias`), prompt-injection defense (`sanitize_prompt`), mechanistic weight interpretability (`explain_weights`), and formal safety guardrails (`rule` / `require`).
- **Zero-Hallucination LLM Control (`llm_constrained`):** Mathematically locks LLM outputs to strictly permitted action tokens.
- **Works With Every Existing Stack:** Drop-in client bridges included in `bridges/` for **Python**, **C# / ASP.NET Core**, **Java**, **C**, **C++**, **PHP**, and **Next.js / TypeScript** via `omni serve`.
- **Complete 9-Domain Library (`docs/`):** Covers Core Architecture, Collections, Deep Learning, LLMs, Reinforcement Learning, Knowledge Graphs, A* Search, 2D/3D Vision, Robotics, EE/CompE, XAI, and Databases.

## Licensing (Dual License)
- **Open-Source Core:** Free for students, researchers, and AGPL-3.0 open-source projects (`LICENSE`).
- **Commercial & Enterprise Use:** Proprietary/closed-source deployment requires a Commercial License (`COMMERCIAL_LICENSE.md`).

## How OMNI Competes With PyTorch, Candle/Burn & Mojo

| Framework | Core Stack | Main Weakness | How OMNI Wins |
| :--- | :--- | :--- | :--- |
| **PyTorch** | Python + C++/CUDA | Heavy multi-GB runtime, GIL bottlenecks, no native safety/audit guarantees. | Single-binary deployment (~6 MB), native Vulkan portability, and built-in EU AI Act audit logs. |
| **Candle / Burn (Rust)** | Pure Rust + CUDA/WGPU | General-purpose ML libraries requiring verbose Rust boilerplate; lack native LLM guardrails. | Purpose-built AI DSL (`llm_constrained`, `rule`) that makes safe AI pipelines 10x shorter to write. |
| **Mojo** | Custom MLIR/LLVM Compiler | Heavy compiler complexity, proprietary roots, focused mostly on low-level kernel authoring. | Clean Rust-backed architecture focused on end-to-end verifiable AI systems rather than register tuning. |

## How OMNI Competes With PyTorch, Candle/Burn & Mojo

| Framework | Core Stack | Main Weakness | How OMNI Wins |
| :--- | :--- | :--- | :--- |
| **PyTorch** | Python + C++/CUDA | Heavy multi-GB runtime, GIL bottlenecks, no native safety/audit guarantees. | Single-binary deployment (~6 MB), native Vulkan portability, and built-in EU AI Act audit logs. |
| **Candle / Burn (Rust)** | Pure Rust + CUDA/WGPU | General-purpose ML libraries requiring verbose Rust boilerplate; lack native LLM guardrails. | Purpose-built AI DSL (`llm_constrained`, `rule`) that makes safe AI pipelines 10x shorter to write. |
| **Mojo** | Custom MLIR/LLVM Compiler | Heavy compiler complexity, proprietary roots, focused mostly on low-level kernel authoring. | Clean Rust-backed architecture focused on end-to-end verifiable AI systems rather than register tuning. |

## Core Rust Architecture
- **Vulkan GPU Compute (`wgpu`):** Cross-platform WGSL compute shaders across Linux, Windows, and WSL2.
- **Multi-Core CPU Parallelism (`rayon`):** Work-stealing parallel tensor execution.
- **Standalone 4-Bit GGUF Runtime (`load_gguf`):** Native Q4_0 quantized model loading with zero external daemons.
- **EU AI Act & XAI Safety Layer:** Built-in `audit_bias`, `sanitize_prompt`, `explain_weights`, and formal `rule` verification.
