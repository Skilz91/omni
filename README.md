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
