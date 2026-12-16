# INFO7375 Capstone Core: LLM Serving ("Design Claude")

This repo is the working core of the capstone. It serves a small language
model (Qwen3.5-2B, Q4_K_M GGUF) with llama.cpp on CPU in ECS Fargate, behind
a FastAPI gateway. Students design and build everything a real assistant
needs around it: token-based rate limiting, admission control, safety,
conversation storage, observability, and scaling.

## Architecture

```
                         +---------------------------------------------+
                         |  VPC (2 AZ, 1 NAT)                          |
                         |                                             |
  client                 |  +----------+        +-------------------+  |
  (curl / Artillery) --->|  | public   | :80    | Gateway (Fargate) |  |
                         |  | ALB      |------->| FastAPI :8000     |  |
                         |  +----------+        | - RateLimiter hook|  |
                         |                      | - SafetyFilter    |  |
                         |                      | - EMF metrics     |  |
                         |                      +---------+---------+  |
                         |                                |            |
                         |                      +---------v---------+  |
                         |                      | internal ALB :8080|  |
                         |                      +---------+---------+  |
                         |                                |            |
                         |   +----------------------------v---------+  |
                         |   | Inference task (Fargate, 4 vCPU)     |  |
                         |   |  1. ModelFetcher (init container)    |  |
                         |   |     S3 -> /models/model.gguf         |  |
                         |   |  2. llama-server :8080               |  |
                         |   |     --parallel N slots, --metrics    |  |
                         |   +--------------------------------------+  |
                         +---------------------------------------------+
                                        ^
          S3 model bucket --------------+   (outside the stack, survives destroy)
```

## Request path

1. Rate limiter hook (allows everything; designing it is your job).
2. Input safety filter (off, or a deliberately naive keyword filter).
3. Gateway streams from llama-server, always, so time to first token (TTFT)
   is measured even when the client asked for a non-streaming answer.
4. Output safety filter runs as text accumulates.
5. Metrics go to CloudWatch through Embedded Metric Format log lines.

What the core does NOT do: limit how many requests it accepts, or limit how
many tokens one request may ask for.

The API is stateless: the client sends the whole conversation every time,
like the real Claude Messages API.

```
POST /v1/chat
{"messages":[{"role":"user","content":"hi"}], "max_tokens":200,
 "stream":false, "user_id":"alice"}

-> {"text":"...", "output_tokens":42, "ttft_ms":310.5, "total_ms":3120.0,
    "tokens_per_second":14.9, "thinking_tokens":0, "blocked":false}
```

With `"stream": true` the gateway returns server-sent events:
`{"type":"delta","text":...}` repeated, then `{"type":"done",...}` or
`{"type":"error",...}`.

Debug endpoints (exposed on purpose; whether they should be is a spec
question): `/debug/config`, `/debug/slots`, `/debug/metrics`.

## The one formula for this week

```
slots_needed          = arrival_rate x seconds_per_request
max_sustainable_rate  = slots / seconds_per_request
```

Same as the Week 4 connection pool rule, with generation time instead of
query time. One request holds one slot for its whole generation. One
difference from a DB pool: busy slots share the same vCPUs, so adding slots
makes each request slower. Measure both effects with
`scripts/measure_throughput.py`.

## Comparison with Week 4

| Property | Week 4 Microservices | Capstone LLM Serving |
|---|---|---|
| Scarce resource | DB connections in a shared pool | Decode slots and vCPUs in llama-server |
| Cost of one request | ~10-100 ms of a connection | ~5-30 s of a slot (measure yours) |
| Load test rates | 100/s collapse, 20/s containment | ~2/s collapse, ~0.3/s containment |
| Unit of rate limiting | Requests | Tokens (one request can be 50 or 5,000) |
| Primary instrument | Internal ALB latency per service | Slots busy vs queued, TTFT p99 |
| Timeout risk | Long timeouts hold connections | ALB idle timeout cuts silent responses |
| Cold start | Seconds (small image) | Model download + load before healthy |
| Failure that stays up but is wrong | Payment 402s | Safety filter bypass |

## Repo layout

```
cdk/                 app.py, stack.py (all SPEC values, overridable with -c)
services/gateway/    FastAPI gateway (rate limiter hook, safety Strategy)
services/search_indexer/  Lambda: DynamoDB streams -> OpenSearch chat index
services/inference/  llama.cpp llama-server image + entrypoint
services/model_fetcher/  init container, S3 -> task volume
scripts/seed.py      upload the model to S3
scripts/search_backfill.py     index existing chats into OpenSearch (via the indexer Lambda)
scripts/measure_throughput.py  single-slot vs full-load tokens/s, Little's Law
scripts/break_scenarios.py     Break phase CLI (A-D, bonus E-F)
load-test/           load-test.yml (collapse), load-test-containment.yml
docker-compose.yml   local gateway (+ optional emulated inference)
LOCAL_SETUP.md       install llama.cpp, get or quantize the model, run locally
RUNBOOK.md           every command from model download to teardown
ASSIGNMENT.md        student assignment (Parts 1-4, capstone extensions)
```
