# mistral-vibe-proxy, statically linked.
#
# The binary needs no shell and no CA bundle on disk — rustls compiles the roots
# in via webpki-roots at build time — so the runtime stage is a bare scratch
# image holding one file. That also means the container cannot be exec'd into;
# diagnose from the logs, which is all this proxy needs anyway.
FROM rust:1-alpine AS build
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
# The model catalog is compiled in via include_str!, so it is a build input.
COPY data ./data
# Vendored dependency graph is small; a plain release build keeps the Dockerfile
# honest about what it compiles.
RUN cargo build --release --locked
RUN strip target/release/vibe-proxy || true

FROM scratch
COPY --from=build /src/target/release/vibe-proxy /vibe-proxy
# 6933 is the upstream default, but the container binds 0.0.0.0: in a scratch
# image the default 127.0.0.1 would be unreachable from the Service, so the
# address is set here rather than left to the chart.
ENV VIBE_PROXY_HOST=0.0.0.0 \
    VIBE_PROXY_PORT=6933
EXPOSE 6933
USER 65534:65534
ENTRYPOINT ["/vibe-proxy"]
