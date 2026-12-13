# OMNI Industrial AI Programming Language (v2.7.0)

OMNI is a standalone, pure-Rust, zero-Python programming language unifying Deep Learning, Generative LLMs, Probabilistic Inference, Symbolic Logic, Robotics, Computer Vision, 3D Spatial AI, Databases, Electrical/Computer Engineering, and Full-Stack Web/Enterprise Bridges into a single industrial AST compiler.

## Core Capabilities
- **GPU & Multi-Core Deep Learning (`wgpu` Vulkan/WGSL + `rayon`):** `tensor`, `tensor3d`, `@`, `relu`, `softmax`, `mse`, chain-rule `grad`, `train`, `epoch`.
- **Formal Grammar-Constrained LLMs:** `llm` and `llm_constrained` with live variable interpolation and formal output locks.
- **Robotics, Vision, Video & Engineering:** `capture_frame`, `load_image`, `conv2d`, `conv3d`, `project_3d`, `pid`, `serial_send`, `logic_gate`, `fft_magnitude`, `circuit_solve`, `speak`, `listen_mic`.
- **Databases & OS Automation:** `sql_query` (PostgreSQL & SQL Server), `mongo_exec` (MongoDB), sandboxed `shell`, `http_get`.
- **General-Purpose & Enterprise Bridges:** `struct`, `fn`, `List`, `Map`, `for`, `while`, `try/catch`, `import`, `omni new`, `omni repl`, `omni serve`, `omni web`, `omni build`, plus ready-to-use `bridges/` for **C# / ASP.NET Core**, **Java**, **PHP**, **C++**, and **Next.js / TypeScript**.
