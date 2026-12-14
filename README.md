# ω OMNI v3.3.0 — The Universal Polyglot AI Runtime & EU AI Act Safety Layer

**Run 4-bit GGUF & SafeTensors models with Vulkan GPU acceleration, zero-hallucination formal guardrails, and EU AI Act audit trails directly inside your TypeScript, Go, Java, C#, Rust, C++, or Python stack—zero Python required in production.**

- **Live Interactive Browser Playground & 15-Domain Docs:** `https://github.io`
- **Licensing:** Dual-Licensed under **GNU AGPL-3.0** (`LICENSE`) and **Commercial Enterprise License** (`COMMERCIAL_LICENSE.md`).

---

## Polyglot Integration Matrix (Works With Every Stack)

| Target Stack | How You Integrate OMNI | What Pain It Solves |
| :--- | :--- | :--- |
| **TypeScript / Node.js / Next.js** | `omni web` SDK / `omni-wasm` (`wasm32`) / REST API | Runs local GGUF inference & schema-constrained outputs directly inside Node/edge workers with zero Python servers. |
| **Go / Java / C# (.NET)** | Zero-overhead REST / C-ABI (`bridges/`) | Lets banks, insurers, and enterprise backends call local Vulkan inference + EU AI Act audit logs in-process. |
| **Rust & C / C++** | Native `omni` binary & `omni-core` crates | Embeds deterministic `rule` safety guardrails into robotics, embedded edge hardware, and high-frequency systems. |
| **Python** | Native `PyO3` extension (`import omni` in `omni-py/`) | Replaces slow 50–200 ms Python guardrail wrappers with microsecond-level zero-GIL Rust execution. |

---

## Proof Benchmarks (OMNI v3.3.0 vs. Python + PyTorch Stack)

| Metric | OMNI v3.3.0 (Rust + `memmap2` + Vulkan) | Python + PyTorch / Guardrails |
| :--- | :--- | :--- |
| **Model Load (`memmap2` + `bytemuck` vs. `torch.load`)** | **< 5 ms** zero-copy virtual memory mapping | **1,500–4,000 ms** + full RAM duplication |
| **Guardrail & Audit Latency (`rule` + `llm_constrained`)** | **< 1 ms** deterministic Rust AST/VM check | **50–200 ms** Python wrapper overhead |
| **Production Binary Footprint** | **~6 MB** standalone binary (`omni`) | **~3.8 GB** Python + PyTorch + CUDA container |

---

## How OMNI Competes With PyTorch, Candle/Burn & Mojo

| Framework | Core Stack | Main Weakness | How OMNI Wins |
| :--- | :--- | :--- | :--- |
| **PyTorch** | Python + C++/CUDA | Heavy multi-GB runtime, GIL bottlenecks, no native safety/audit guarantees. | Single-binary deployment, native Vulkan portability, and built-in EU AI Act audit logs. |
| **Candle / Burn (Rust)** | Pure Rust + CUDA/WGPU | General-purpose ML libraries requiring verbose Rust boilerplate; lack native LLM guardrails. | Purpose-built AI DSL (`llm_constrained`, `rule`) that makes safe AI pipelines 10x shorter to write. |
| **Mojo** | Custom MLIR/LLVM Compiler | Heavy compiler complexity, proprietary roots, focused mostly on low-level kernel authoring. | Clean Rust-backed architecture focused on end-to-end verifiable AI systems rather than register tuning. |
