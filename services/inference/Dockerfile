# Prebuilt CPU image from the llama.cpp project.
# PIN THIS TAG before the semester starts: replace ":server" with a specific
# build tag (for example ":server-bNNNN") that you have verified loads your
# Qwen3.5 GGUF. A moving tag means two students can get different servers.
#FROM --platform=linux/amd64 ghcr.io/ggml-org/llama.cpp:server
ARG LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-b12973

FROM --platform=linux/amd64 ${LLAMA_IMAGE}

COPY entrypoint.sh /entrypoint.sh

RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
