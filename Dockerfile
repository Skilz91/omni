FROM rust:1-slim-bookworm

WORKDIR /app
COPY . .

# Compile and install OMNI v1.0.0 globally inside the container
RUN cargo install --path . && cargo clean

# Default command runs the unified multi-layer AI showcase
CMD ["omni", "run", "deep_omni.ai"]
