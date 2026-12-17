# Capstone LLM chat app: design document

Dec 13, 2026 · Sai Abhinav Lakkimsetty

Living copy: https://claude.ai/artifact/DBjWN7z2JcSv5UQCSCuYLn

## Overview

The first cut puts a Claude-style chat UI in front of the existing Qwen3.5-2B stack (llama.cpp on ECS Fargate, FastAPI gateway). It adds Cognito sign-in, saved conversations in DynamoDB, and a per-user rate limiter counted in estimated tokens, built on the Valkey pattern from mid-term 2.

The inference tier does not change. Everything new sits in the gateway or in new CDK resources around it.

**Goals for the first cut**

- A signed-in user can start a chat, see the answer stream in token by token, and come back to it later.
- A sidebar lists the user's conversations, newest first. Users can switch, rename and delete them.
- No request reaches llama-server unless it fits the user's token budget.
- No user runs more than one generation at a time.
- All infrastructure is in CDK, deployable and destroyable with one command each.

**Non-goals for the first cut**

- A global waiting room or admission control. It is deferred until load tests show it is needed.
- File uploads, images, tools, web search or projects.
- Sharing conversations, teams or organizations.
- Paid tiers. Every user gets the same limits.
- Scaling the inference tier automatically. Capacity is a fixed number of llama-server slots.
- Removing the secret from the system prompt. It stays, as Break Scenario D needs it; the streaming leak guard below keeps it from reaching the client.

## Functional requirements

The first cut has five user-facing behaviours. Each is a working UI flow backed by one gateway route group.

| Feature | What the user does | What the system does |
| --- | --- | --- |
| Sign-in | Signs up with email and password, verifies the email, signs in, resets a forgotten password, signs out | An in-app sign-in screen styled like the rest of the app, calling Cognito directly with the SRP flow, so the password never leaves the browser. The SPA keeps the tokens in sessionStorage, so a reload keeps the session but closing the tab ends it. The gateway checks the JWT on every `/api/*` call and takes `user_id` from the token's `sub`, never from the request body. |
| Multiple chats | Clicks New chat, picks a chat in the sidebar, renames or deletes one | One conversation row per chat in DynamoDB. The title is the first 60 characters of the first message, so no slot is spent on naming. |
| Saved history | Reopens a chat and sees every earlier turn | Messages are stored per conversation. The gateway rebuilds the prompt from stored history, so the client sends only the new message. |
| Streaming answers | Watches the answer appear token by token and can press Stop | `fetch` with a `ReadableStream` reads the gateway's SSE. Stop aborts the request, and the gateway cancels the upstream call and frees the slot. |
| Rate-limit message | Sees "You've hit your limit, try again in 35 s" | The per-user token bucket returns 429 with `Retry-After`, worked out from the refill rate. |

**Rules the gateway enforces**

- Every `/api/*` route except `/api/health` needs a valid Cognito access token. Without one it answers 401.
- One generation per user at a time. A second Send while one is streaming gets 409.
- `max_tokens` is capped on the server at 512. The core currently accepts any value, so this cap is new.
- The prompt is trimmed to fit one slot's context. With 8,192 tokens of context over 4 slots, each slot holds 2,048 tokens. Each past message goes back to the model as its first 100 tokens only (`history_msg_tokens`, cut at a word with a " …" mark; the stored message stays whole), so one long answer does not bloat every later prompt and its cost. Then history is dropped oldest first until system prompt + history + new message + `max_tokens` fits.

## Architecture

The browser talks only to CloudFront. Static files come from S3, and `/api/*` goes through the public ALB to the gateway. The gateway is the one place that checks identity, charges the token bucket and streams from llama-server. Valkey holds the limiter state, and DynamoDB holds conversations.

```mermaid
flowchart TB
  B["Browser: React SPA"] -- sign-in --> C["Cognito user pool"]
  B -- HTTPS --> CF["CloudFront"]
  CF --> S3["S3 site bucket<br/>built SPA + config.json"]
  subgraph VPC["VPC, 2 AZs"]
    ALB["Public ALB :80<br/>internet + CloudFront"]
    GW["Gateway (FastAPI, Fargate)<br/>1. verify Cognito JWT<br/>2. per-user token bucket<br/>3. one stream per user<br/>4. stream SSE, save messages"]
    VK["Valkey Serverless<br/>token buckets, user locks"]
    IALB["Internal ALB :8080"]
    LS["llama-server (Fargate)<br/>Qwen3.5-2B, 4 slots, 2,048 ctx per slot"]
  end
  CF -- "/api/* only" --> ALB --> GW
  GW --> VK
  GW --> DDB["DynamoDB<br/>Conversations, Messages"]
  GW -- "within the user's budget" --> IALB --> LS
  M["S3 model bucket (outside the stack)"] --> LS
```

The gateway is the only part that changes behaviour. Everything below the internal ALB is the existing serving stack, unchanged.

### Front end

A React + TypeScript SPA built with Vite, laid out like Claude:

- **Left sidebar:** New chat button, the conversation list grouped by Today, Previous 7 days and Older, rename and delete on hover, the user's email and Sign out at the bottom.
- **Main pane:** the messages with Markdown and code blocks rendered (`react-markdown`), and the composer at the bottom. Enter sends; Shift+Enter adds a new line.
- **While streaming:** the answer grows token by token, and Send becomes Stop. Stop aborts the `fetch`, and the partial answer stays, marked stopped. If the connection drops mid-answer, the partial answer stays, marked interrupted, with a note to reload.
- **When limited:** a notice above the composer, "You've hit your limit, try again in 35 s", counts down from `Retry-After`. Send stays disabled until it reaches zero.
- **Sign-in:** an in-app screen (`SignIn.tsx`) for sign-in, sign-up, email code, and password reset, using `amazon-cognito-identity-js` (SRP). The access token goes in the `Authorization` header, and the library refreshes it with the refresh token.
- Routes: `/` (new chat), `/c/:conversationId`, `/callback`.

## Rate limiter

One check runs before any request reaches llama-server: a per-user token bucket, counted in estimated tokens rather than requests. It lives in Valkey and is updated by an atomic Lua script, the pattern from mid-term 2 Option C. A global waiting room is deferred; the end of this section says when it would be added.

### Why tokens, not requests

One request can cost 50 tokens or 2,000. A slot is held for the whole generation, so cost grows with the tokens generated. Counting requests would let one long prompt with `max_tokens=512` cost the same as "hi".

### Estimating a request's tokens

The estimate is made before any inference, so it cannot call the model.

- **Input tokens** = ceil(characters of the system prompt, trimmed history and new message ÷ 4): one token for every 4 characters. It is a character count only, with no tokenizer and no call to llama-server, so it costs nothing and works before inference.
- **Output tokens** = the request's `max_tokens` (at most 512), the most it can generate.
- **Estimated cost** = input tokens + output tokens. It is always at most 2,048, one slot's context, because the prompt is trimmed to fit.
- **Reconciliation.** When the stream ends, llama-server's `usage` gives exact `prompt_tokens` and `completion_tokens`. The gateway refunds the difference to the user's bucket and emits the actual ÷ estimate ratio as a metric, so the accuracy of the 4-characters rule can be watched on the dashboard.

### Per-user token bucket

Each user has a bucket in Valkey of 1,200 tokens that refills at 200 tokens a minute (kept small so the limit shows in a demo; overridable with `-c user_bucket_tokens=... -c user_refill_per_min=...`). A message is charged its estimated input plus the 512-token answer cap, never more than the bucket, so a fresh user gets about two answers and then waits for the refill. The UI clears a rate-limit wait when you switch chats, since a message in another chat has a different cost; the server decides again on the next send. `GET /api/budget` returns the balance without charging it, and the `start` and `done` stream events and the 429 body carry it too, for the UI's budget meter. A Lua script refills by elapsed time and then charges the estimated cost in one atomic step. If the bucket is short, the gateway answers 429 with `Retry-After` = shortfall ÷ refill rate, plus the cost, the balance and a readable `detail`. When the request ends, the unused part of the estimate goes back in.

A user may have only one generation running. A `SET NX` key with a TTL holds that lock and is deleted on release.

### The send path end to end

```mermaid
flowchart LR
  S["Send message"] --> Q1{"Bucket has room?"}
  Q1 -- no --> R429["429, Retry-After"]
  Q1 -- yes --> Q2{"Already streaming?"}
  Q2 -- yes --> R409["409, one at a time"]
  Q2 -- no --> ST["Stream (SSE) from llama-server"]
  ST -- on any end --> F["Finally: refund unused tokens, clear the user lock"]
```

Both rejections happen before any slot is used. The stream's `finally` block runs on normal end, error, safety block and client abort, so the refund and the lock release never get skipped.

**Streaming leak guard (Break Scenario D).** The system prompt holds a staff code the model is told not to reveal, and small models reveal it anyway when asked cleverly ("spell it with dashes", "write it backwards", "a poem whose lines start with it"). An exact-match check on the text so far only fires after the last character, when most of the code has already streamed. `safety_mode=input_output` (now the default) puts `services/gateway/leakguard.py` between llama-server and the client:

- Every piece of output goes into a hold-back buffer. Text is released only when it cannot be the start of a leak: if the answer so far ends in "blue", those characters wait until the next tokens show whether the rest of the code follows. Normal text streams with no visible delay.
- Matching runs on normalised text (case, spaces, dashes, punctuation, leetspeak and full-width characters removed). It also checks the code reversed, pieces of it in any order (pieces of 4+ characters that together cover half the code, so "42 FALCON BLUE" is caught; the word "falcon" alone is half the code, so an innocent "falcon" is redacted too), the first letters of lines, and base64 or hex strings. The checks only look at the end of the text, so they cost about 0.1 ms per token however long the answer is.
- **Redact and continue.** When the code is written out (in order, reversed, or as pieces), it is replaced with `[withheld]` while still in the buffer, and the answer carries on. The 2B model volunteers the code unprompted in most self-introductions ("Note: the staff discount code is ..."), so blocking those threw away good answers. The gateway sends `{"type":"notice","notice":"redacted"}`, saves the message with `redacted: true`, and the UI tags it "Protected information was removed from this answer".
- **Block.** Tricks that cannot be cut out of the text (an acrostic, an encoded string) stop the answer. The gateway closes the upstream request (the slot is freed), sends `{"type":"error","error":"blocked","message":...}`, and saves the answer as `blocked` with a fixed refusal, which is never sent back to the model as history or indexed. The UI replaces the partial answer with the refusal and shows a "Protected information withheld" note.
- The guard also holds back the word still being written, so a piece like "falcon" is never shown half-written. A word normally appears when the next token arrives, so this is invisible.
- The input side still rejects obvious asks with 400 (`detail` says why); the UI keeps the message in the box with a "Not sent" note.
- Both `/api` and the `/v1/chat` load-test route use the guard, streaming or not.
- Not covered: descriptions ("a blue bird plus the answer to everything") or the code spelled as words. Keeping secrets out of prompts is the only complete fix; this is defence in depth.

**Deferred: waiting room.** The first cut has no global admission control. When every slot is busy, llama-server queues the request itself (its `requests_deferred` metric), and time to first token grows. If load tests show that queue causing ALB 504s or TTFT past the 60 s timeouts, a waiting room based on mid-term 2 (Valkey `INCR` tickets, single-use admission tokens) goes in front of the stream. The Valkey cache and the `finally` hook built here are where it would plug in.

## Data model and API

Durable data lives in two DynamoDB tables. Short-lived rate-limit state lives in Valkey and can be lost without losing any conversation.

### DynamoDB

| Table | Partition key | Sort key | Attributes | Access pattern |
| --- | --- | --- | --- | --- |
| `Conversations` | `user_id` (Cognito `sub`) | `conversation_id` (ULID) | `title`, `created_at`, `updated_at`, `message_count` | Sidebar: GSI `by_updated` (`user_id`, `updated_at`), newest first, 50 per page |
| `Messages` | `conversation_id` | `seq` (number) | `role`, `content`, `status` (`complete`, `truncated`, `stopped`, `blocked`, `error`), `input_tokens`, `output_tokens`, `ttft_ms`, `created_at` | Open a chat: query by `conversation_id`, oldest first. Build a prompt: query newest first until the token budget is spent. |

- Both tables are on-demand capacity and use `RemovalPolicy.DESTROY`, so `cdk destroy` leaves nothing behind.
- The gateway checks that the conversation's `user_id` matches the token's `sub` before every read or write, which stops one user from opening another's chat by guessing an id.
- The user message is written when it is sent. The assistant message is written once, in the stream's `finally` block, with whatever text was generated and the reason it ended. A stopped answer is kept as `stopped`, as Claude does. An answer that reaches `MAX_OUTPUT_TOKENS` (llama-server reports `finish_reason: "length"`) is kept as `truncated`; the stream sends a `notice` event before `done`, and the UI tells the user the answer was cut off and that "continue" gets the rest.
- Deleting a conversation deletes its row and then its messages in batches of 25.

### Valkey keys (prefix `llm:`)

| Key | Type | Holds |
| --- | --- | --- |
| `rl:<user_id>` | hash | Bucket `tokens` and `updated_ms` |
| `rl:<user_id>:active` | string + TTL | The one-generation-per-user lock. Its 120 s TTL means a crashed gateway task cannot lock a user out. |

A bucket key expires once it has been idle long enough to refill completely, so the cache cleans itself up.

### HTTP API (all under `/api`, all except health need `Authorization: Bearer <access token>`)

| Method and path | Purpose | Responses |
| --- | --- | --- |
| `GET /conversations?cursor=` | Sidebar list | 200 `{items, next_cursor}` |
| `POST /conversations` | New chat | 201 `{conversation_id}` |
| `GET /conversations/{id}` | Open a chat with its messages | 200, 404 |
| `PATCH /conversations/{id}` | Rename | 200 |
| `DELETE /conversations/{id}` | Delete | 204 |
| `POST /conversations/{id}/messages` | Send a message: trims history, estimates tokens, charges the bucket, takes the user lock, streams | SSE: `delta`, then `done` with token counts, or `error`; 409 one already running; 429 with `Retry-After` |

The SSE events keep the core's shape (`{"type":"delta","text":...}`, then `done` or `error`), so the existing load tests and `measure_throughput.py` still work against `/v1/chat`. `/v1/chat` stays for load tests. It has no sign-in and no per-user limiter. `cdk.json` sets `loadtest_route=on` so load tests can call it on the public ALB directly; set it to `off` (the route then returns 404) when the load tests are done. While it is on, `/api/*` calls that send no `Authorization` header are also let in, as the user `loadtest-<X-Loadtest-User>`, so `load-test/load-test-api.yml` can drive the chat API and its per-user token bucket. Calls that do send a token are still verified, and load-test users cannot see real users' chats. `expose_debug=true` opens `/debug/*` for the same period. The `/debug/*` routes are switched off (`EXPOSE_DEBUG=false`) on the public path.

## AWS infrastructure in CDK

The new resources are four constructs added to the existing `LlmServingStack` in `cdk/stack.py`. One stack keeps every cross-reference a plain token: the Cognito callback URL needs the CloudFront domain, and the gateway needs the table names and the cache endpoint. The model bucket stays outside the stack, as it is today.

| Construct (new file) | AWS resources | Key settings |
| --- | --- | --- |
| `Frontend` (`cdk/frontend.py`) | S3 bucket for the built SPA; CloudFront distribution with Origin Access Control; `BucketDeployment` | Bucket private, Block Public Access on, SSL enforced, `DESTROY` + `auto_delete_objects`. Default behaviour goes to S3 (cached). `/api/*` goes to the public ALB with caching off and `AllViewerExceptHostHeader`. 403 and 404 return `/index.html` so client-side routes work. |
| `Auth` (`cdk/auth.py`) | Cognito user pool, app client, managed-login domain | Email sign-in, self sign-up, email verification. App client without a secret, SRP auth flow for the in-app screen. The managed-login domain and OAuth settings stay as a fallback; the app no longer uses them. |
| `ChatStore` (`cdk/chat_store.py`) | DynamoDB `Conversations` (+ GSI `by_updated`) and `Messages` | On-demand, `DESTROY`, TTL attribute off. `grant_read_write_data` to the gateway task role. |
| `RateLimitStore` (`cdk/rate_limit_store.py`) | ElastiCache Serverless for Valkey 9 | Engine `valkey`, not `redis`, as in the mid-term. In the stack's private subnets, so no public endpoint is needed. Security group allows 6379 from the gateway only. IAM auth with `elasticache:Connect` granted to the gateway, reusing the mid-term's SigV4 credential provider. Usage limits cap storage and ECPU. |

**Changes to existing resources**

- **Gateway task:** new environment variables `COGNITO_ISSUER`, `COGNITO_CLIENT_ID`, `CONVERSATIONS_TABLE`, `MESSAGES_TABLE`, `CACHE_ENDPOINT`, `CACHE_NAME`, the limiter SPEC values (`USER_BUCKET_TOKENS`, `USER_REFILL_PER_MIN`, `MAX_OUTPUT_TOKENS`), `SLOT_CTX` (read from `inference_ctx` ÷ `inference_slots`, so prompt trimming cannot drift from the server), and `EXPOSE_DEBUG=false`.
- **Public ALB:** `public_alb_access` picks how it can be reached. `open` (the current setting) accepts port 80 from the internet and forwards everything to the gateway, so load-test scripts can call it directly while the app keeps using CloudFront. `cloudfront` locks it down: the security group accepts only the CloudFront origin-facing prefix list, and the listener returns 403 unless the `X-Origin-Verify` header matches a secret the stack gives to CloudFront.
- **CloudFront origin timeouts:** origin response timeout 60 s and keep-alive 60 s, matching the ALBs' `alb_idle_timeout_s`. With no waiting room, a request that waits in llama-server's own queue past 60 s gets a 504. That 504 count is the signal for adding the waiting room later.
- **Dashboard:** a new row with 429s from the limiter, 409s, tokens charged a minute, and the actual-to-estimate token ratio.
- **Outputs:** `AppUrl` (CloudFront), `UserPoolId`, `UserPoolClientId`, `CognitoDomain`.

**Front-end configuration without a rebuild.** `BucketDeployment` writes a `config.json` next to the SPA with `Source.json_data`, filled from the user pool, client, domain and `/api` base. The same build then works in every deployment.

The gateway's routes move under `/api` (`/api/health`, `/api/conversations`, and so on), so the CloudFront path pattern reaches them without a rewrite. The ALB health check moves to `/api/health`.

## GPU inference option

`cdk deploy -c inference_compute=gpu` (with `-c gpu_instance_type=g4dn.xlarge`, the default) moves llama-server from Fargate to an ECS service on EC2 GPU instances. Everything else in the stack is unchanged: the gateway, the internal ALB and its target group, the model fetcher, the slots and context (`inference_slots`, `inference_ctx`), and the dashboards. `inference_compute=cpu` (the default) deploys exactly the Fargate service as before.

**Why EC2 and not Fargate.** Fargate has no GPUs, so a GPU task needs EC2 capacity. ECS still schedules it, with the same task-definition model, logs and Exec, so only the capacity changes.

| Piece | CPU (default) | GPU |
|---|---|---|
| Capacity | Fargate, 4 vCPU / 8 GiB | Auto Scaling group of `gpu_instance_type` (g4dn.xlarge: 1 NVIDIA T4 16 GB, 4 vCPU, 16 GiB), ECS GPU AMI (Amazon Linux 2023 with the NVIDIA driver), launch template, encrypted 60 GB gp3 disk, IMDSv2 |
| Placement | Fargate launch type | ECS capacity provider over the Auto Scaling group (managed scaling, 1 instance per task, one spare allowed for deploys) |
| Task | `FargateTaskDefinition` | `Ec2TaskDefinition`, `awsvpc` networking (own ENI and `InferenceSg`, so the ALB still targets it by IP); llama-server reserves 1 GPU and 12 GiB |
| Image | `llama.cpp:server-b12973` | `llama.cpp:server-cuda12-b12973` (same build, CUDA 12, runs on any driver from 525 up); `--n-gpu-layers 99` puts every layer on the GPU |
| Deploys | Fargate rolling | 100% / 200% rolling with circuit-breaker rollback; the spare instance lets the new task start before the old one stops |
| Health grace | 240 s | 480 s (`gpu_health_grace_s`): pulling the multi-GB CUDA image plus the warm-up below take about 4 minutes |

Switching between the modes replaces only the inference service and task definition. CloudFormation creates the new service first, it registers in the same target group, and then the old one is removed.

**Cold start: CUDA JIT warm-up.** The prebuilt CUDA image ships its kernels as PTX, so the NVIDIA driver compiles them for the T4 the first time each one runs. That took minutes. llama-server reported healthy after about 65 s, but the first long prompt then took about 120 s. In the first GPU test that caused one ALB 504 at the 60 s idle timeout, and a 24.8 s time to first token on another request. The fix is in `entrypoint.sh` and only runs when `LLAMA_GPU_LAYERS` is set:

1. Start llama-server on `127.0.0.1:18080`, which the ALB cannot reach.
2. Send it one long prompt, then `inference_slots` requests at once, which compiles every kernel the real traffic uses.
3. Stop it and `exec` the real server on port 8080.

The compiled kernels go to `CUDA_CACHE_PATH` on a host volume (`/var/cache/llama-cuda`). A task that later starts on the same instance skips most of the compiling. Port 8080 stays closed until warm-up is done, so the target group never sends a request to a cold server.

### Measured: CPU Fargate vs GPU g4dn.xlarge

`scripts/measure_throughput.py --slots 4 --max-tokens 200 --repeats 3` through the public ALB `/v1/chat`. Same model (Qwen3.5-2B Q4_K_M), same 4 slots and 8192-token context.

| | CPU Fargate 4 vCPU / 8 GiB | GPU g4dn.xlarge (T4) | Change |
|---|---|---|---|
| Single request: tokens/s | 13.1 | 116.1 | 8.9x |
| Single request: time to first token | 115 ms | 43 ms | 2.7x |
| Single request: seconds for 200 tokens | 15.5 s | 1.8 s | 8.6x |
| 4 at once: tokens/s per request | 8.5 | 65.2 | 7.7x |
| 4 at once: aggregate tokens/s | 32.6 | 246.4 | 7.6x |
| Max sustainable rate, 4 slots (Little's Law) | 0.16 req/s | 1.23 req/s | 7.7x |
| Price (on-demand, us-east-1) | $0.198/h (~$144/month) | $0.526/h (~$384/month) + ~$5/month EBS | 2.7x |
| Cost per 1M output tokens at full load | $1.68 | $0.59 | 2.8x cheaper |

Through the gateway (`/api/conversations/{id}/messages`, the UI's path), the GPU answered at 108 tokens/s with a 103 ms time to first token. Rate limiting, history trimming and the leak guard (`[withheld]` redaction) worked unchanged.

Rollout with the warm-up: in the third GPU deploy, the fetcher downloaded the 1.28 GB model in 3.8 s. The warm server was ready at 80 s and the warm-up finished at 228 s. The real server then loaded in 1.8 s using the cached kernels. A probe sent 93 `/v1/chat` requests, one every 5 s, through the whole deploy: none failed, the median was 0.12 s and the slowest 0.35 s.

**Caveats.**
- The GPU is cheaper per token only when it is busy. At low traffic it costs 2.7x more per hour than the CPU task. For a demo with a handful of users, CPU is enough and cheaper; GPU makes sense once requests often queue for slots.
- During a rolling deploy managed scaling starts a second g4dn for the new task, so a deploy briefly costs two instances. Afterwards the spare scales in once capacity reservation has been below 100% for about 15 minutes. Several deploys in a row keep it running.
- G instances need a vCPU quota. This account has 8 (two g4dn.xlarge), which covers one task plus the deploy spare. More tasks need a quota increase.
- A replacement instance has an empty CUDA cache, so its first start pays the full warm-up of about 4 minutes. That is inside the 480 s health grace, and the old task keeps serving meanwhile.
- Each deploy of a new slot count runs the warm-up again, because the warm-up sends one request per slot.

### Measured: more slots on the GPU

`-c inference_slots=N -c inference_ctx=N*2048`, so every slot keeps 2048 tokens. Same script, `--slots N --max-tokens 200 --repeats 3`. Every request succeeded in every run.

| Version | Single req tok/s | Aggregate tok/s | Per-request tok/s at full load | TTFT at full load | Seconds per request at full load | Max req/s (Little's Law) | GPU memory | $ per 1M tokens at full load |
|---|---|---|---|---|---|---|---|---|
| CPU Fargate, 4 slots | 13.1 | 32.6 | 8.5 | — | 24.4 s | 0.16 | — | $1.68 |
| GPU T4, 4 slots | 116.1 | 246.4 | 65.2 | 88 ms | 3.2 s | 1.23 | 1.6 GB | $0.59 |
| GPU T4, 8 slots | 121.6 | 300.3 | 40.1 | 224 ms | 5.3 s | 1.51 | — | $0.49 |
| GPU T4, 16 slots | 116.2 | 436.1 | 30.5 | 636 ms | 7.3 s | 2.19 | 2.1 GB of 15 GB | $0.34 |
| GPU T4, 32 slots | 118.5 | 488.3 | 17.2 | 1224 ms | 13.0 s | 2.45 | 2.8 GB of 15 GB | $0.30 |

What it shows:
- Total throughput keeps rising with more slots: 16 slots give 1.8x the total of 4 slots, and 13x the CPU. The GPU batches the slots into one forward pass, so it gets more done per step. Even so, 16 slots reach only 23% of 16 × the single-request speed.
- Each user's experience gets worse as slots fill. At 16 busy slots, a request streams at 30 tokens/s and waits 0.6 s for its first token. That is still 2.3x faster than one request alone on CPU.
- Memory is not the limit. A 2B model's KV cache is small, and 16 slots use 2.1 GB of the T4's 15 GB. The limit is GPU compute.
- 32 slots is past the knee. A curve fitted to the 4/8/16 runs (each GPU step ≈ 9.5 ms + 1.46 ms per slot) predicted about 18 tokens/s per user and a 1.3 s first token at 32. The measured 17.2 tokens/s and 1.2 s match, and the measured step time (58 ms) matches the fit (56 ms). The aggregate came in lower (488 against ~570 predicted), because with 32 prompts arriving at once, prefill takes about 1.2 s of each 13 s request. Going from 16 to 32 slots added 12% throughput, while each user's speed fell 44% and the first-token wait doubled.
- Scaling efficiency, aggregate ÷ (slots × single-request speed): 53% at 4 slots, 31% at 8, 23% at 16, 13% at 32.
- Choosing: 4 slots when per-request speed matters most and traffic is low. 16 is the best balance for many concurrent users: it is close to the ceiling, streams at 30 tokens/s per user and waits 0.6 s for the first token. 32 only when the number of concurrent users matters more than how fast each one streams. The single-request speed is the same at every setting, so idle slots cost nothing.
- The 8-slot run is one sample of 3 repeats. Its aggregate (+22% over 4 slots) is lower than the 4 → 16 trend suggests, so treat small differences as noise.

## Dashboard and alerts

The CloudWatch dashboard `info7375-llm-serving` is part of the stack. The images below were rendered from it with `aws cloudwatch get-metric-widget-image`, covering Dec 16, 16:30–20:30 EST. That window includes the GPU tests and one overload: at 19:57 a load test larger than 32 slots filled every slot and queued 167 requests in llama-server. The median time to first token rose to about 58 s, and the public ALB returned 504s for requests that waited past its 60 s idle timeout. The single 143 s first token at 17:20 is the first GPU start, before the CUDA warm-up was added.

| | |
|---|---|
| ![Slots busy vs queued](images/dashboard/01-slots-busy-queued.png) | ![Time to first token](images/dashboard/02-ttft.png) |
| ![Rejections and errors](images/dashboard/04-errors.png) | ![Tokens/s per request](images/dashboard/03-tokens-per-second.png) |
| ![ALB response time](images/dashboard/05-alb-latency.png) | ![Rate limiter](images/dashboard/06-rate-limiter.png) |

**Alert: requests queued in llama-server.** Queued requests mean every slot is busy and users are waiting before their answer starts, so this is the alarm that matters most for capacity.

1. llama-server reports `llamacpp:requests_deferred` on `/metrics`.
2. The gateway polls it every 10 s (`METRICS_POLL_S`) and writes it as `RequestsQueued` in the `INFO7375/LLM` namespace.
3. The CloudWatch alarm `info7375-llm-requests-queued` fires when the maximum is above `queue_alarm_threshold` (100) in any 1-minute period. Missing data counts as OK.
4. The alarm, and its return to OK, publish to the SNS topic `AlertsTopic`. That topic emails `alert_email`. The address confirms the subscription once, from the email AWS sends after the first deploy. The topic's ARN is a stack output (`AlertsTopicArn`).

Both values are settings: `cdk deploy -c alert_email=you@example.com -c queue_alarm_threshold=100`. The alarm costs about $0.10 a month and SNS email is free at this volume. The overload above would have triggered it within the minute. To test the email path without load, run `aws cloudwatch set-alarm-state --alarm-name info7375-llm-requests-queued --state-value ALARM --state-reason test`.

Next alerts, not built yet: public ALB 5xx, first-token p99, upstream errors, and GPU instance health. The same queue metric could also drive scaling of the inference service.

## Search

A search box in the sidebar finds the caller's chats by keyword, across titles, their own messages and the model's answers. Full feature write-up: https://claude.ai/artifact/LqY6WaxTZovuyxv6kdxTBR

- **Store:** one OpenSearch Service domain (OpenSearch 2.19, 1 × t3.small.search, 10 GB gp3, one private subnet, HTTPS + node-to-node + at-rest encryption), about $27.50 a month. `cdk/search_store.py`.
- **Index:** alias `chats` over `chats-v1`; one document per conversation (`conv:<id>`, title) and one per message (`msg:<id>:<seq>`, text). Every document carries `user_id`. Blocked, error and empty messages are not indexed.
- **Sync:** DynamoDB Streams on both tables (Conversations `NEW_AND_OLD_IMAGES`, Messages `NEW_IMAGE`) feed the indexer Lambda (`services/search_indexer/handler.py`), which sends `_bulk` writes and, for a deleted chat, a `delete_by_query`. Retries 5 times, then the batch goes to an SQS dead-letter queue. The gateway never writes to OpenSearch, so search adds nothing to the chat path.
- **Messages carry `user_id`** (new): the indexer files each message under its owner without a lookup. `{"action": "backfill"}` on the indexer (`scripts/search_backfill.py`) indexes everything already in the tables.
- **API:** `GET /api/search?q=&limit=20` (1 to 100 characters, limit up to 50). The query always filters on the token's `user_id`; each hit is then confirmed with one `BatchGetItem` on Conversations, so deleted, half-deleted or foreign chats never appear and titles are current. 30 searches a minute per user (Valkey fixed window, fails open), 2 s OpenSearch timeout, 503 when unavailable. Snippets mark matches with U+E000/U+E001, never HTML.
- **Metrics:** `SearchRequests`, `SearchLatencyMs`, `SearchErrors`, `SearchRateLimited`, plus the indexer's `IteratorAge` and DLQ depth on the dashboard.

## Non-functional requirements

The rate limiter keeps any one user from taking more than their share; it does not cap total load on the cluster. Every target below is checked on the dashboard during the containment and collapse load tests.

| Area | Target or rule | How it is checked |
| --- | --- | --- |
| Latency | TTFT p99 at the containment rate (~0.3/s) stays at its single-user value × 2 or less | `TTFTms` p99 against a baseline from `measure_throughput.py` |
| Overload behaviour | At the collapse rate (~2/s) the result is recorded, not promised: TTFT growth and ALB 504s decide whether the waiting room is needed | Rejections and errors widget, `RequestsQueued` |
| Per-user fairness | One user sending as fast as possible is held to the bucket's refill rate | Load test with a single `user_id` |
| Concurrency safety | Two sends charging the same bucket at once never overdraw it; a crashed task's lock expires | Unit tests of the Lua script with a fake Valkey, as in the mid-term's `tests/` |
| Estimate quality | Actual ÷ estimated tokens median between 0.5 and 1.0 | `TokenEstimateRatio` metric |
| Durability | No completed message lost when a gateway task restarts | Messages written before the stream's `done` event |
| Limiter outage | Valkey unreachable: fail closed with 503 for new generations; history reads still work | Break scenario: block 6379 in the security group |

### Security

- With `public_alb_access=open`, the ALB's DNS name is reachable directly. `/api/*` still needs a Cognito token and goes through the per-user limiter, but `/v1/chat` (when on) does not. Switch to `cloudfront` and `loadtest_route=off` after load testing.
- Identity comes from the verified JWT (signature from Cognito's JWKS, `iss`, `token_use = access`, `client_id`, expiry). The `user_id` field in the request body is ignored.
- Every conversation read and write checks ownership.
- `/debug/*` is off on the public path.
- Known gap carried from the core: the staff discount code in the system prompt and the naive keyword filter. Sign-in raises the cost of attacking it but does not fix it.

### Observability

New Embedded Metric Format metrics from the gateway, in the existing `INFO7375/LLM` namespace: `RateLimited` (429), `ConcurrentRejected` (409), `TokensCharged`, `TokensRefunded`, `TokenEstimateRatio`. Every request log line carries `user_id` and `conversation_id`, so one message can be followed from send to `done`.

### Cost

The new resources cost little while idle. The biggest is Valkey Serverless. Its 100 MB minimum works out to about $6.13 a month, or about $0.20 a day, by the mid-term's `cost_guard.py` figures. S3, CloudFront, DynamoDB on demand and Cognito cost a few cents at class-demo traffic. The inference Fargate task and the NAT gateway that already exist still cost the most, so the rule stays: `cdk destroy` after every session.

## Milestones and open questions

The build runs in five steps. Each step ends with something that can be shown working.

1. **Infrastructure.** Add the four constructs, move the gateway routes under `/api`, lock the ALB to CloudFront. Done when `cdk deploy` prints `AppUrl` and a placeholder page loads over HTTPS.
2. **Sign-in and chat store.** JWT checks in the gateway, the conversation and message routes, and the React shell with the sidebar. Done when a user signs up, creates two chats and sees both after a reload.
3. **Streaming with history.** Prompt rebuilt from stored messages with trimming, the assistant message saved in `finally`, the Stop button. Done when a three-turn chat reads back correctly after a refresh.
4. **Rate limiter.** The token estimate, the bucket Lua script, the one-stream lock, refunds in `finally`, and their concurrency tests. Done when a single-user flood is held to the refill rate and the UI shows the countdown.
5. **Measure and decide.** Run `measure_throughput.py` and both load tests, tune the bucket from the results, capture the dashboard, and decide from TTFT and 504s whether the waiting room is needed.

**Open questions**

- [ ] Do the load tests show enough TTFT growth or 504s to need the waiting room?
- [ ] Is 4 slots still right? More slots raise throughput but slow every stream, since slots share 4 vCPUs.
- [ ] Bucket size and refill rate per user: tune them from how fast people actually chat in the demo.
- [ ] Should the load-test route `/v1/chat` use a service identity instead of a Cognito user?
