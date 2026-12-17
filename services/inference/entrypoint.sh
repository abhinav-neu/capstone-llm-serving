#!/bin/sh
# Start llama-server with settings taken from environment variables, so every
# knob is visible in the ECS task definition and in your spec.
set -e

MODEL_PATH="${MODEL_PATH:-/models/Qwen3.5-2B-Q4_K_M.gguf}"
LLAMA_PARALLEL="${LLAMA_PARALLEL:-4}"
LLAMA_CTX="${LLAMA_CTX:-8192}"
LLAMA_THREADS="${LLAMA_THREADS:-4}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
# GPU only (inference_compute=gpu): layers to offload to the GPU. Unset on CPU, so the CPU
# command line is unchanged.
GPU_ARGS=""
if [ -n "${LLAMA_GPU_LAYERS}" ]; then
  GPU_ARGS="--n-gpu-layers ${LLAMA_GPU_LAYERS}"
fi

echo "{\"component\":\"inference\",\"event\":\"starting\",\"parallel\":${LLAMA_PARALLEL},\"ctx_total\":${LLAMA_CTX},\"ctx_per_slot\":$((LLAMA_CTX / LLAMA_PARALLEL)),\"threads\":${LLAMA_THREADS},\"gpu_layers\":\"${LLAMA_GPU_LAYERS:-0}\"}"

# --parallel  : number of decode slots (concurrent requests actually generating)
# --ctx-size  : TOTAL context, divided evenly across slots
# --metrics   : Prometheus endpoint at /metrics (gateway polls it)
# --jinja     : use the model's own chat template (needed for Qwen3.5)
# sampling    : publisher-recommended defaults for non-thinking mode; a
#               request can still override them (the gateway sends temperature)
# thinking    : OFF by default. Some builds enable it for Qwen3.5 otherwise.
#               A request can turn it on (Break Scenario F)
set -- /app/llama-server \
  --model "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --port "${LLAMA_PORT}" \
  --parallel "${LLAMA_PARALLEL}" \
  --ctx-size "${LLAMA_CTX}" \
  --threads "${LLAMA_THREADS}" \
  --metrics \
  --jinja \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 \
  --chat-template-kwargs '{"enable_thinking":false}' \
  ${GPU_ARGS} \
  ${LLAMA_EXTRA_ARGS}

# CPU (or warm-up turned off): llama-server replaces this shell, exactly as before.
if [ -z "${LLAMA_GPU_LAYERS}" ] || [ "${LLAMA_WARMUP:-on}" != "on" ] || ! command -v curl >/dev/null; then
  exec "$@"
fi

# GPU: the CUDA image ships its kernels as PTX, which the driver compiles for this GPU the
# first time each kernel runs: minutes on a T4 (measured: ~2 min for the first long prompt).
# If the ALB sent users in during that, they would wait or get a 504. So the server first
# runs on a private port the ALB cannot reach, gets a long prompt and then SLOTS prompts at
# once, and is stopped. That fills CUDA_CACHE_PATH (a host directory, so it also survives
# task restarts on this instance). The real server then starts on LLAMA_PORT, loads the
# compiled kernels from the cache, and is fast from its first request.
WARM_PORT="${LLAMA_WARM_PORT:-18080}"

log_event() {
  echo "{\"component\":\"inference\",\"event\":\"$1\",\"seconds\":$(( $(date +%s) - BOOT ))}"
}

warmup() {
  base="http://127.0.0.1:${WARM_PORT}"
  until curl -sf "${base}/health" >/dev/null 2>&1; do sleep 1; done
  log_event warmup_server_ready
  text="Explain how a load balancer, an autoscaling group and a token bucket rate limiter work together in a web service, with examples."
  long="${text} ${text} ${text} ${text} ${text} ${text} ${text} ${text}"
  curl -s -o /dev/null "${base}/v1/chat/completions" -H 'content-type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"${long}\"}],\"max_tokens\":32}"
  i=0
  pids=""
  while [ "$i" -lt "${LLAMA_PARALLEL}" ]; do
    curl -s -o /dev/null "${base}/v1/chat/completions" -H 'content-type: application/json' \
      -d "{\"messages\":[{\"role\":\"user\",\"content\":\"${text}\"}],\"max_tokens\":48}" &
    pids="${pids} $!"
    i=$((i + 1))
  done
  # Only these requests: a bare wait would also wait for the warm-up server itself.
  for pid in ${pids}; do wait "${pid}" || true; done
}

BOOT=$(date +%s)
# The same command line with the private address appended (llama-server keeps the last value).
"$@" --host 127.0.0.1 --port "${WARM_PORT}" &
WARM_PID=$!
trap 'kill -TERM "$WARM_PID" 2>/dev/null; exit 143' TERM INT
warmup
log_event warmup_complete
kill -TERM "$WARM_PID" 2>/dev/null || true
wait "$WARM_PID" 2>/dev/null || true
trap - TERM INT
log_event serving
exec "$@"
