FROM rust:1-slim-bookworm

WORKDIR /app
COPY . .

RUN cargo install --path . && cargo clean

EXPOSE 8080
CMD ["omni", "serve", "industrial_agent.ai"]
