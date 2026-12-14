# OMNI v2.7.0 Official Standard Library & Language Reference

## 1. Core Structure & Control Flow
- `model Name { ... }`: Defines an AI program container.
- `struct Name { field: type }`: Defines a data-oriented structure (`obj = Name { field: val }`, accessed via `obj.field`).
- `fn name(arg1, arg2) { ... return res }`: Defines a reusable function (`call name(a, b)` or `x = name(a, b)`).
- `import "path/file.ai"`: Imports external OMNI modules or `stdlib/core.ai`.
- `if cond { ... } else { ... }`: Conditional branching.
- `for item in list { ... }` / `while cond { ... }`: Iteration loops.
- `try { ... } catch err { ... }`: Graceful runtime error recovery.

## 2. Deep Learning & GPU Tensors
- `W: tensor<f32, [rows, cols]>`: Allocates a 2D GPU/CPU tensor with compile-time shape verification.
- `vol = tensor3d(depth, rows, cols)`: Allocates a 3D volumetric/video tensor.
- `out = x @ W`: Parallel matrix multiplication (`wgpu` Vulkan compute shader + `rayon` multi-core CPU).
- `relu(t)` / `softmax(t)`: Neural activations.
- `loss = mse(pred, target)`: Mean Squared Error loss.
- `g = grad(loss, W)` / `train(W, g, lr)` / `epoch 10 { ... }`: Native chain-rule autodiff & gradient descent.

## 3. Generative LLMs & Formal Symbolic Safety
- `llm("Prompt with {var}")`: Calls local LLM with live variable interpolation.
- `llm_constrained("Prompt", "OPT_A | OPT_B")`: Formal grammar-locked LLM output (prevents hallucinations).
- `infer(probs)`: Deduces highest-probability state confidence.
- `rule Guard(x) { require x > 0.30 && loss < 0.05 }`: Mathematical safety guardrail.

## 4. Robotics, Computer Vision, Video & Engineering
- `capture_frame(cam_id, rows, cols)` / `load_image(path, rows, cols)`: Live camera/video frame capture.
- `conv2d(img, kernel)` / `conv3d(vol, kernel)`: 2D image & 3D video feature extraction.
- `project_3d(x, y, z, focal)`: 3D world-to-2D viewport projection.
- `pid(setpoint, current, kp, ki, kd)`: Robotics & self-driving actuator controller.
- `serial_send("/dev/ttyUSB0", "CMD")`: Hardware UART/microcontroller messaging.
- `logic_gate("XOR", a, b)`: Digital hardware logic (`AND`, `OR`, `XOR`, `NAND`, `NOR`).
- `fft_magnitude(signal_tensor)`: Frequency-spectrum DSP analysis.
- `circuit_solve(volts, ohms)`: Returns `[current_amps, power_watts]`.

## 5. Databases, Voice, OS & Web Deployment
- `sql_query("postgres://...", "SELECT ...")`: PostgreSQL & SQL Server queries (blocks `DROP`/`DELETE`).
- `mongo_exec("mongodb://...", "coll", "{...}")`: MongoDB document operations.
- `speak("Text")` / `listen_mic(seconds)`: Voice TTS & STT hooks.
- `shell("cmd")` / `http_get("url")`: Sandboxed OS execution & web fetching.
- CLI Commands: `omni new <app>`, `omni run <file.ai>`, `omni serve <file.ai>`, `omni web <file.ai>`, `omni build <file.ai>`, `omni repl`.
