# Arbiter API Reference

Complete API reference for client developers integrating with the Arbiter GPU model server.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Endpoints Reference](#2-endpoints-reference) — Jobs, Bulk Status, Reference Files, Model Management, Reservations, System Status, Health
3. [Job Types Reference](#3-job-types-reference)
4. [Client Workflow](#4-client-workflow)
5. [Model Memory & Scheduling](#5-model-memory--scheduling)
6. [Rate Limits & Quotas](#6-rate-limits--quotas)

---

## 1. Overview

### Base URL

```
http://localhost:8400
```

### Core Concepts

- **Async job model**: All work is asynchronous. Submit a job, receive a `job_id`, then poll for the result. There is no synchronous inference endpoint.
- **Three ways to pass binary data**:
  1. **Base64 inline**: Encode binary as base64 and pass directly in the JSON params (e.g., `"image": "<base64>"`).
  2. **File path**: Pass a local filesystem path in a `_file` param (e.g., `"image_file": "/path/to/file.png"`).
  3. **Reference file**: Upload a file once via `POST /v1/refs`, then reference it in any job with a `ref:` prefix (e.g., `"image_file": "ref:a1b2c3.png"`). The file persists until explicitly deleted. Ideal for files reused across many jobs.
- **No authentication**: Arbiter is designed for internal/local use and does not require API keys or tokens.
- **Persistent queue**: Jobs are stored in SQLite and survive server restarts. If Arbiter crashes, in-flight jobs are automatically re-queued on the next startup.

### Job Lifecycle

Every job passes through these states in order:

```
queued -> scheduled -> running -> completed
                                   \-> failed
         \-> cancelled
```

| State       | Description                                          |
|-------------|------------------------------------------------------|
| `queued`    | Job accepted, waiting in the priority queue          |
| `scheduled` | Scheduler has picked this job; model is loading      |
| `running`   | Model is loaded and inference is in progress         |
| `completed` | Inference finished successfully; result is available |
| `failed`    | Inference failed; `error` field contains the reason  |
| `cancelled` | Job was cancelled via `DELETE /v1/jobs/{id}`         |

---

## 2. Endpoints Reference

### POST /v1/jobs -- Submit a Job

Submit a new inference job to the queue.

**Request**

```
POST /v1/jobs
Content-Type: application/json
```

| Field             | Type   | Required | Description                                      |
|-------------------|--------|----------|--------------------------------------------------|
| `type`            | string | Yes      | One of the job type strings (see Section 3)      |
| `model`           | string | No       | Explicit top-level routing model                 |
| `params`          | object | No       | Parameters specific to the job type (default `{}`) |
| `idempotency_key` | string | No       | Non-empty key (maximum 256 UTF-8 bytes). Identical normalized retries return the existing job; conflicting reuse returns HTTP 409. |
| `source`          | object | No       | Caller provenance: `{"who": "...", "why": "..."}`. `who` (≤128 bytes) identifies the submitting service/agent; `why` (≤256 bytes) is the human-meaningful root reason when a task chain drives the job (e.g. `"hang williams video"`). Recorded per job row and shown in `/v1/ps`, `/v1/jobs`, `GET /v1/jobs/{id}`, and the event log. Deliberately NOT part of the dedup/idempotency identity or the LLM cache key. The Python clients (`arbiter.client`, `arbiter_client`) fall back to ambient `ARBITER_WHO`/`ARBITER_WHY` environment context when the explicit arguments are unset, so a root process exports them once and every nested tool inherits them. |

**Request Body Example**

```json
{
  "type": "background-remove",
  "params": {
    "image_file": "/mnt/arbiter-store/inbox/photo.png"
  },
  "source": {"who": "waggler", "why": "hang williams video"}
}
```

**Response (202 Accepted)**

```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "queued",
  "model": "birefnet",
  "estimated_seconds": 1.0
}
```

| Field               | Type        | Description                                                                 |
|---------------------|-------------|-----------------------------------------------------------------------------|
| `job_id`            | string      | Unique job identifier (UUID)                                                |
| `status`            | string      | Always `"queued"` on submission                                             |
| `model`             | string      | The model that will process this job                                        |
| `estimated_seconds` | float/null  | Estimated total time including model load (if needed) and inference          |

**Error Responses**

| Status | Condition                         | Body Example                                              |
|--------|-----------------------------------|-----------------------------------------------------------|
| 400    | Unknown job type                  | `{"detail": "Unknown job type: foo"}`                     |
| 400    | Still-image generation requested  | `{"error": "still-image generation is actively disabled..."}` |
| 400    | Invalid parameters for job type   | `{"detail": "Invalid params: Field required: 'prompt'"}`  |
| 422    | Malformed JSON / missing `type`   | Standard FastAPI validation error                         |

---

### GET /v1/jobs/{job_id} -- Get Job Status / Result

Retrieve the current status of a job. When the job is completed, the response includes the full result with base64-encoded output data.

**Request**

```
GET /v1/jobs/{job_id}
```

**Response -- Queued/Scheduled/Running**

```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "running",
  "model": "birefnet",
  "created_at": 1711000000.0,
  "started_at": 1711000002.5,
  "finished_at": null,
  "error": null,
  "result": null
}
```

**Response -- Completed**

```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "completed",
  "model": "birefnet",
  "created_at": 1711000000.0,
  "started_at": 1711000002.5,
  "finished_at": 1711000014.5,
  "error": null,
  "result": {
    "format": "png",
    "width": 1024,
    "height": 1024,
    "data": "/9j/4AAQSkZJRgABAQ..."
  }
}
```

The `result` object varies by job type (see Section 3 for each type's result schema). The `data` field contains the base64-encoded output file.

**Response -- Failed**

```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "failed",
  "model": "birefnet",
  "created_at": 1711000000.0,
  "started_at": 1711000002.5,
  "finished_at": 1711000003.1,
  "error": "CUDA out of memory",
  "result": null
}
```

**Response -- Cancelled**

```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "cancelled",
  "model": "birefnet",
  "created_at": 1711000000.0,
  "started_at": null,
  "finished_at": 1711000001.2,
  "error": null,
  "result": null
}
```

| Field         | Type        | Description                                         |
|---------------|-------------|-----------------------------------------------------|
| `job_id`      | string      | The job identifier                                  |
| `status`      | string      | One of: `queued`, `scheduled`, `running`, `completed`, `failed`, `cancelled` |
| `model`       | string      | Model ID that processed (or will process) this job  |
| `created_at`  | float       | Unix timestamp when job was submitted               |
| `started_at`  | float/null  | Unix timestamp when inference began                 |
| `finished_at` | float/null  | Unix timestamp when job completed or failed         |
| `error`       | string/null | Error message if job failed                         |
| `result`      | object/null | Result payload when completed (varies by job type)  |

**Error Responses**

| Status | Condition      | Body Example                                  |
|--------|----------------|-----------------------------------------------|
| 404    | Job not found  | `{"detail": "Job not found: nonexistent-id"}` |

---

### DELETE /v1/jobs/{job_id} -- Cancel a Job

Cancel a queued or in-progress job. Jobs that are already finished cannot be cancelled.

**Request**

```
DELETE /v1/jobs/{job_id}
```

**Response -- Successfully Cancelled (200)**

```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "cancelled"
}
```

**Response -- Job Already Finished (200)**

```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "completed",
  "message": "Job already finished"
}
```

**Error Responses**

| Status | Condition                     | Body Example                                  |
|--------|-------------------------------|-----------------------------------------------|
| 404    | Job not found                 | `{"detail": "Job not found: nonexistent-id"}` |
| 409    | Could not cancel (race cond.) | `{"detail": "Could not cancel job"}`          |

---

### GET /v1/jobs -- List Jobs

List jobs with optional filters.

**Request**

```
GET /v1/jobs?state=queued&model=birefnet&limit=50
```

| Query Param | Type   | Required | Default | Description                                    |
|-------------|--------|----------|---------|------------------------------------------------|
| `state`     | string | No       | all     | Filter by state: `queued`, `running`, `completed`, `failed`, `cancelled` |
| `model`     | string | No       | all     | Filter by model ID (e.g. `birefnet`)           |
| `limit`     | int    | No       | 100     | Maximum number of jobs to return               |

**Response (200)**

```json
[
  {
    "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "type": "background-remove",
    "model": "birefnet",
    "status": "completed",
    "created_at": 1711000000.0,
    "started_at": 1711000002.5,
    "finished_at": 1711000014.5
  },
  {
    "job_id": "b2c3d4e5-f6a7-8901-bcde-f12345678901",
    "type": "caption",
    "model": "moondream",
    "status": "queued",
    "created_at": 1711000010.0,
    "started_at": null,
    "finished_at": null
  }
]
```

Note: The list endpoint does not include `result` or `error` fields. Use `GET /v1/jobs/{job_id}` to retrieve the full result for a specific job.

---

### GET /v1/ps -- System Status

Returns a snapshot of the current system state: VRAM usage, loaded models, and job queue counts.

**Request**

```
GET /v1/ps
```

**Response (200)**

```json
{
  "vram_budget_gb": 100.0,
  "vram_used_gb": 37.0,
  "gpu_utilization_pct": 86,
  "models": [
    {
      "id": "birefnet",
      "state": "loaded",
      "memory_gb": 32.0,
      "active_jobs": 1,
      "queued_jobs": 3,
      "idle_seconds": null
    },
    {
      "id": "sonic",
      "state": "loaded",
      "memory_gb": 5.0,
      "active_jobs": 0,
      "queued_jobs": 0,
      "idle_seconds": 142.3
    },
    {
      "id": "moondream",
      "state": "unloaded",
      "memory_gb": 18.0,
      "active_jobs": 0,
      "queued_jobs": 1,
      "idle_seconds": null
    }
  ],
  "queue": {
    "queued": 4,
    "running": 1,
    "completed": 57,
    "failed": 2,
    "cancelled": 0
  },
  "active_jobs_detail": [
    {
      "job_id": "a1b2c3d4",
      "type": "ltx25-encode",
      "model": "ltx25",
      "state": "running",
      "created_at": 1774045000.0,
      "started_at": 1774045005.0,
      "who": "waggler",
      "why": "hang williams video"
    }
  ]
}
```

| Field            | Type  | Description                                        |
|------------------|-------|----------------------------------------------------|
| `vram_budget_gb`      | float | Total VRAM budget configured for the server             |
| `vram_used_gb`        | float | VRAM currently used by loaded models                    |
| `gpu_utilization_pct` | int   | GPU compute utilization percentage (0-100, -1 if unavailable) |
| `models`              | array | Status of each registered model                         |
| `queue`               | object| Job counts by state across all models                   |
| `active_jobs_detail`  | array| Live-jobs panel: every non-terminal job (queued/scheduled/running/following, oldest first, capped at 200) with its caller provenance (`who`/`why`, present when submitted with `source`). Lets a dashboard answer "who is using the GPU and why" at a glance. |

Each model object:

| Field          | Type        | Description                                   |
|----------------|-------------|-----------------------------------------------|
| `id`           | string      | Model identifier                              |
| `state`        | string      | `loaded` or `unloaded`                        |
| `memory_gb`    | float       | VRAM consumed when loaded                     |
| `active_jobs`  | int         | Jobs currently running on this model          |
| `queued_jobs`  | int         | Jobs waiting in queue for this model          |
| `idle_seconds` | float/null  | Seconds since last inference (null if active or unloaded) |

---

### POST /v1/refs -- Upload a Reference File

Upload a file once for reuse across multiple jobs. Reference files persist until explicitly deleted.

**Request (multipart)**

```
POST /v1/refs
Content-Type: multipart/form-data
```

Attach the file as the `file` field.

**Request (raw body)**

```
POST /v1/refs?filename=voice.wav
Content-Type: application/octet-stream

<raw file bytes>
```

**Response (201 Created)**

```json
{
  "ref_id": "a1b2c3d4e5f6.wav",
  "size_bytes": 128000,
  "filename": "voice.wav"
}
```

The `ref_id` includes the file extension from the original filename. Use it in jobs with the `ref:` prefix:

```json
{
  "type": "tts-clone",
  "params": {
    "text": "Hello world",
    "ref_text": "Reference transcript",
    "ref_audio_file": "ref:a1b2c3d4e5f6.wav"
  }
}
```

This works with any `_file` parameter on any job type (e.g., `image_file`, `audio_file`, `ref_audio_file`).

**Error Responses**

| Status | Condition                          | Body Example                                  |
|--------|------------------------------------|-----------------------------------------------|
| 400    | Missing file or empty body         | `{"detail": "empty file"}`                    |
| 400    | Raw upload without `?filename=`    | `{"detail": "raw upload requires ?filename= query param"}` |

**curl Examples**

```bash
# Upload via multipart
curl -X POST http://localhost:8400/v1/refs -F file=@voice_sample.wav

# Upload via raw body
curl -X POST "http://localhost:8400/v1/refs?filename=voice.wav" \
  --data-binary @voice_sample.wav
```

---

### GET /v1/refs -- List Reference Files

List all uploaded reference files.

**Response (200)**

```json
[
  {
    "ref_id": "a1b2c3d4e5f6.wav",
    "size_bytes": 128000,
    "created_at": 1711000000
  },
  {
    "ref_id": "f0e1d2c3b4a5.png",
    "size_bytes": 2048000,
    "created_at": 1711000050
  }
]
```

---

### GET /v1/refs/{id} -- Download a Reference File

Download a reference file by its `ref_id`.

**Response (200)**

Returns the raw file bytes with the appropriate `Content-Type` header.

**Error Responses**

| Status | Condition      | Body Example                    |
|--------|----------------|---------------------------------|
| 404    | Ref not found  | `{"detail": "ref not found"}`   |

---

### DELETE /v1/refs/{id} -- Delete a Reference File

Permanently delete a reference file. Jobs already using this ref will fail if the file is needed again.

**Response (200)**

```json
{
  "ref_id": "a1b2c3d4e5f6.wav",
  "status": "deleted"
}
```

**Error Responses**

| Status | Condition      | Body Example                    |
|--------|----------------|---------------------------------|
| 404    | Ref not found  | `{"detail": "ref not found"}`   |

---

### GET /v1/health -- Health Check

Simple liveness check.

**Request**

```
GET /v1/health
```

**Response (200)**

```json
{
  "status": "ok",
  "uptime_seconds": 3621.5
}
```

| Field            | Type   | Description                          |
|------------------|--------|--------------------------------------|
| `status`         | string | Always `"ok"` if server is running   |
| `uptime_seconds` | float  | Seconds since server started         |

---

### LLM categories (aliases)

LLM aliases are stable, operator-controlled category names such as
`local-chat` and `local-extract`. They route to registered concrete `llm:*`
models without creating another scheduler queue, model instance, or adapter.
Names must match `^local-[a-z0-9][a-z0-9-]*$`; targets must be existing
canonical `llm:*` IDs. Chains, wildcards, duplicate normalized names, and
model/alias shadowing are rejected.

Resolution precedence at admission is:

1. exact configured model ID;
2. configured bare LLM name (`qwen` resolves to `llm:qwen`);
3. exact alias;
4. `404 Not Found`.

Resolution happens once. Queued and running jobs retain the concrete target
chosen when admitted; requests admitted after a successful remap use the new
target. Workers receive the canonical bare model name. Management paths under
`/v1/models/{model_id}` do not resolve aliases.

Every non-stream chat response echoes the caller's original string in
`response.model`, including fresh, cache-hit, async-result, and deduplicated
subscriber responses. `X-Arbiter-Requested-Model` carries that string and
`X-Arbiter-Resolved-Model` carries the canonical ID;
`X-Arbiter-Alias` is present when an alias was used. Streaming is deliberately
raw: SSE chunks retain the worker's canonical model value and are not rewritten.
Stream callers must use the three pre-body headers for identity.

#### GET /v1/llm/aliases

Returns a name-sorted object. Each value contains `target`, `resolved`,
`target_configured`, `fallbacks` when any are configured, and `params` when the
alias enforces chat parameters. `resolved` is what
admission would pick right now, so it differs from `target` while the primary
has no servable placement.

```json
{
  "local-chat": {
    "target": "llm:remote-only",
    "resolved": "llm:spark-local",
    "target_configured": true,
    "fallbacks": ["llm:spark-local"]
  }
}
```

#### Alias fallbacks

A model is *servable* when at least one of its placements is the local host or a
reachable remote host. An alias whose primary target is NOT servable resolves to
the first servable entry of its ordered `llm_alias_fallbacks` list. Without this,
such an alias admits jobs that can never be dispatched: they sit `queued`
indefinitely and nothing fails (2026-09-10: `local-chat` pointed at a model
placed only on a powered-off Mac and the backlog grew silently for half an hour).
Resolution stays admission-time only, the primary wins the moment its host is
reachable again, and an alias with no fallbacks behaves exactly as before.
Arbiter emits `llm.alias_fallback` whenever a fallback is used.

#### Alias params (role-level generation policy)

An alias names *what the caller wants* (a summary, an extraction), so generation
policy such as thinking and effort belongs to the role, not to whichever client
calls it. `llm_alias_params` maps an alias to a JSON object merged into every
chat body admitted through that alias (both `POST /v1/chat/completions` and
`chat-completion` jobs). The role wins over the caller; nested objects such as
`chat_template_kwargs` merge key-by-key, so unrelated caller keys survive. The
params are applied after alias resolution and before cache/dedup keys are
computed, they still apply when the alias resolves to a fallback model, and they
never touch requests that name a concrete model. `model`, `messages`, and
`stream` are reserved and rejected. When a caller's differing value is
replaced, Arbiter emits `llm.alias_params_overrode`.

```json
"llm_alias_params": {
  "local-summariser": {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": false}}
}
```

(2026-10: a bare client calling `local-summariser` left thinking on; Nemotron
spent the whole 4,096-token default thinking and 758 of 1,203 summaries in one
week came back empty.)

#### PUT /v1/llm/aliases/{alias}

Creates or remaps one alias using `{"target":"llm:qwen"}`, optionally with
`"fallbacks":["llm:other"]` to replace that alias's ordered fallback list (an
explicit `[]` clears it; omitting the field leaves it untouched) and/or
`"params":{...}` to replace its enforced chat params (an explicit `{}` clears
them; omitting the field leaves them untouched). A fallback must
be a registered canonical `llm:*` id that is neither an alias nor the primary
target, and must not repeat. Arbiter validates the complete proposed map,
atomically persists it, then swaps the live map. Concurrent updates serialize; a
persistence failure leaves the live map unchanged. The response includes
`old_target`, `new_target`, `fallbacks`, `params`, and the live `resolved` model, and
Arbiter emits `llm.alias_updated`.

#### DELETE /v1/llm/aliases/{alias}

Deletes an unused alias. Arbiter returns `409 Conflict` if the alias admitted
traffic during the previous 24 hours. `?force=1` overrides the guard.

> **Warning:** deletion is fleet-affecting and immediately makes every caller
> on that lane receive 404. Retarget with `PUT`; never delete and recreate.

Concrete model deletion also returns 409 while aliases depend on it.
`DELETE /v1/models/{id}?force=1` atomically removes the model and all dependent
aliases from configuration.

#### Operator cheat sheet

```bash
# List categories
curl -s http://10.0.0.254:8400/v1/llm/aliases | jq .

# Swap every coder-lane caller without client deploys
curl -sS -X PUT http://10.0.0.254:8400/v1/llm/aliases/local-coder \
  -H 'content-type: application/json' \
  -d '{"target":"llm:SOME-NEW-MODEL"}'

# Smoke a category
curl -sS http://10.0.0.254:8400/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local-chat","messages":[{"role":"user","content":"ping"}],"max_tokens":16}'
```

#### Chat provenance (who/why)

`POST /v1/chat/completions` (and `-stream`) accepts non-standard top-level
`who` (≤128 bytes) and `why` (≤256 bytes) string fields for caller provenance.
They are popped from the body before canonicalization, so they never reach the
worker, never change the LLM cache key, and are recorded as the job's `source`
instead — visible in `/v1/ps` `active_jobs_detail`, `/v1/jobs`, and
`GET /v1/jobs/{id}`.

# Roll back a bad remap in one operation
curl -sS -X PUT http://10.0.0.254:8400/v1/llm/aliases/local-coder \
  -H 'content-type: application/json' -d '{"target":"llm:PREVIOUS-MODEL"}'
```

New clients should request `local-chat`, `local-summariser`, `local-extract`,
`local-coder`, `local-vision`, or `local-titler`. Durable provenance must record the resolved
canonical ID from the response header or job fields, never the category.

### POST /v1/jobs/status -- Bulk Poll Job Status

Poll up to 1000 jobs in a single request. Returns statuses in request order with `null` for unknown IDs. Result metadata is included but file data is not (use `GET /v1/jobs/{id}` to fetch file data for individual completed jobs).

**Request**

```
POST /v1/jobs/status
Content-Type: application/json

{"job_ids": ["abc123", "def456", "unknown789"]}
```

**Response (200)**

```json
{
  "jobs": [
    {
      "job_id": "abc123",
      "status": "completed",
      "model": "moondream",
      "type": "caption",
      "created_at": 1774045000.0,
      "started_at": 1774045001.0,
      "finished_at": 1774045003.0,
      "result": {"caption": "A dog sitting on grass", "format": "json"}
    },
    {
      "job_id": "def456",
      "status": "running",
      "model": "birefnet",
      "type": "background-remove",
      "created_at": 1774045100.0,
      "started_at": 1774045110.0
    },
    null
  ]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `jobs` | array | One entry per requested ID, in request order. `null` if ID not found. |

Each non-null entry has the same fields as `GET /v1/jobs/{id}` except `result.data` is omitted (no inline file bytes).

---

### POST /v1/models -- Register a Model at Runtime

Add configuration for a repository-owned adapter without restarting Arbiter. Model IDs must name a built-in adapter, or be remote-only through `placements`. Still-image generators and unknown local adapters are rejected unconditionally.

**Request**

```
POST /v1/models
Content-Type: application/json

{
  "model_id": "birefnet",
  "memory_gb": 1,
  "max_concurrent": 1,
  "max_instances": 1,
  "keep_alive_seconds": 1800,
  "avg_inference_ms": 5000,
  "load_ms": 45000
}
```

**Response (201)**

```json
{
  "model_id": "birefnet",
  "max_instances": 1,
  "max_concurrent": 1,
  "added": 1,
  "status": "registered"
}
```

Use only the adapter's job-compatible model:

```json
{"type": "background-remove", "model": "birefnet", "params": {"image_file": "..."}}
```

Remote-only LLM (no spark worker, no restart). `placements` is required; omitting it defaults the model to local spark and the worker-policy check returns 400 for an unknown `llm:*` adapter. PATCH `/v1/models/{id}` accepts the same field and heals missing remote instances.

```json
{
  "model_id": "llm:nemotron-30b-a3b",
  "memory_gb": 40,
  "max_concurrent": 2,
  "max_instances": 1,
  "placements": ["boringstack"],
  "adapter_params": {
    "remote_model_tag": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
  }
}
```

---

### GET /v1/models -- List Live Model Config

Returns the currently loaded arbiter model config, including runtime-registered models and LLMs.

### GET /v1/models/{model_id} -- Inspect One Live Model Config

Returns the live config for one model. For LLMs, both `llm:my-model` and bare `my-model` are accepted in the path.

---

### PATCH /v1/models/{model_id} -- Update Model Configuration

Change a model configuration at runtime. Persists to `local/config.json`.

**Request**

```
PATCH /v1/models/moondream
Content-Type: application/json

{"max_instances": 8}
```

You can also roll just that model's workers to pick up new adapter code or configuration without restarting Arbiter:

```json
{
  "reload_workers": true
}
```

`worker_cmd` is not an arbitrary command hook. The server accepts only exact,
model-compatible repository identities: `llm-worker` for `llm:*` llama.cpp
models, `vllm-chat-worker` for `llm:*` vLLM models, `vllm-worker` for
`tts-voxtral`, and `python -m arbiter.worker_main <adapter>` through the
following exact adapter-to-venv mappings:

| Adapter | Venv under the Arbiter project root |
|---|---|
| `aesthetic-scorer` | `venvs/aesthetic` |
| `birefnet` | `venvs/birefnet` |
| `demucs`, `vocal-stem` | `venvs/demucs` |
| `embed-text` | `venvs/embed` |
| `insightface` | `venvs/insightface` |
| `moondream` | `venvs/moondream` |
| `rvc-convert`, `rvc-train` | `venvs/rvc` |
| `tts-clone`, `tts-custom`, `tts-design` | `venvs/qwentts` |
| `tts-kokoro` | `venvs/kokoro` |
| `whisper-large` | `venvs/whisper` |

The executable must be `<venv>/bin/python` at that exact project-relative
path. Arguments, scripts, path aliases, repository-worker symlinks, unknown
Python modules, and any other adapter/venv pairing are rejected. Standard venv
interpreter symlinks at the exact documented path are allowed. Built-in
adapters normally omit `worker_cmd` entirely.

`adapter_params` is also a closed schema, not an environment-variable map.
Unknown keys, non-ASCII/case variants, loader variables (`LD_*`, `DYLD_*`),
`PATH`, Python or shell startup variables, runtime option variables such as
`NODE_OPTIONS`, and free-form command flags are rejected before runtime state
or `local/config.json` is changed. Persisted configuration is checked again at
startup and every reload; workers receive a newly constructed minimal
environment rather than Arbiter's complete environment.

| Worker class | Allowed `adapter_params` |
|---|---|
| Built-in Python adapters (LTX2/video, BiRefNet, vision, TTS/STT, talking-head, composite) | None. Their documented tuning remains job parameters, not process environment. |
| Remote placement | `remote_model_tag` (canonical model identifier; metadata only, never exported to a subprocess) |
| llama.cpp `llm-worker` | `LLM_BACKEND=llamacpp`, `LLM_HF_REPO`, `LLM_HF_FILE`, `LLM_MODEL_PATH` (existing canonical `.gguf` file), `LLM_CTX_SIZE`, `LLM_GPU_LAYERS`, `LLM_PARALLEL`, `LLAMA_SERVER_BIN` (sanctioned path only), `LLAMA_ARG_CACHE_TYPE_K`, `LLAMA_ARG_CACHE_TYPE_V`, `LLAMA_ARG_FLASH_ATTN`, `LLAMA_ARG_JINJA` |
| vLLM chat | `LLM_BACKEND=vllm`, `LLM_CTX_SIZE`, `VLLM_MODEL`, `VLLM_MAX_MODEL_LEN`, `VLLM_QUANTIZATION`, `VLLM_DTYPE`, `VLLM_TENSOR_PARALLEL_SIZE`, `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_MAX_NUM_SEQS`, `VLLM_READY_TIMEOUT_SEC`, plus the model-specific `VLLM_EXTRA_ARGS` exception below |
| Voxtral TTS | The production mode selector is only `VLLM_MODE=tts`, not `LLM_BACKEND`; the remaining sanctioned vLLM keys above are accepted where applicable. |

All numeric and enum values use canonical spelling and bounded ranges. vLLM
tuning normally uses fixed structured keys. `vllm_extra_args` is always
rejected. `VLLM_EXTRA_ARGS` is accepted only for these exact model/value pairs:

```text
llm:qwen3.6-35b      = --max-model-len 32768 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.50 --kv-cache-memory-bytes 8G --enforce-eager
llm:qwen3.6-35b      = --max-model-len 32768 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.25 --enforce-eager
llm:qwen3.6-35b      = --max-model-len 32768 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.50 --enforce-eager
llm:qwen3.6-35b      = --max-model-len 32768 --max-num-batched-tokens 32768 --kv-cache-memory-bytes 8G --enforce-eager
```

Matching is byte-for-byte and model-specific. Every other model, reordered or
missing argument, alternate spelling or JSON layout, duplicate or extra
argument, and cross-model vector is rejected. A sanctioned vector is also
rejected when combined with either overlapping structured key
`VLLM_MAX_MODEL_LEN` or `VLLM_GPU_MEMORY_UTILIZATION`; non-overlapping
structured keys remain permitted. The four qwen vectors form a rollback-safe
transition. The combined `0.50` plus `8G` vector is the policy primary; the
three previously deployed vectors remain accepted for persisted-config
rollback.
A measured Spark load proved `0.50` unsafe: vLLM allocated 21.88 GiB of model
weights plus 55.19 GiB of KV cache (2,565,266 tokens, or 78.29 concurrent
32,768-token requests), reaching a 78.676 GiB process snapshot against
Arbiter's 59.0953125 GiB reservation before the memory guardian killed it at
7.53 GiB `MemAvailable`.

vLLM 0.20 uses `--kv-cache-memory-bytes` instead of
`--gpu-memory-utilization` when sizing KV, but utilization still controls its
startup memory-admission check. With the explicit-only `8G` vector, vLLM parsed
the requested 8 GiB cache yet applied its default `0.92` admission threshold:
75.68 GiB was free against 109.98 GiB desired, so startup failed before model
load. The combined vector supplies `0.50` for admission and `8G` for KV sizing.
The cache target retains more than four full 32,768-token requests of capacity
(one measured request used approximately 0.7 GiB) while targeting 21.88 GiB of
weights plus 8 GiB of KV before runtime overhead.

After this release is deployed, production can migrate to the combined vector
and safely roll back to this release; a pre-combined-vector binary must not be
restored after that migration. The previous vectors can be removed only in a
later cleanup after this release leaves the rollback window.

**Response (200)**

```json
{
  "model_id": "moondream",
  "max_instances": 8,
  "previous_max_instances": 4,
  "added": 4,
  "removed": 0,
  "condemned": 0
}
```

| Field | Type | Description |
|-------|------|-------------|
| `model_id` | string | The model that was updated |
| `max_instances` | int | New instance count |
| `previous_max_instances` | int | Previous instance count |
| `added` | int | New instances created (unloaded, loaded on demand) |
| `removed` | int | Instances removed immediately (were idle or unloaded) |
| `condemned` | int | Instances with running jobs that will auto-remove when done |
| `reload_workers` | bool | Whether arbiter replaced only this model's workers to pick up new code/config |

**Scaling behavior:**

- **Scale up**: New instances start stopped and load on demand when the scheduler needs them.
- **Scale down**: Idle instances are evicted and removed immediately. Instances with active jobs are "condemned" — they finish their work, then auto-evict. No jobs are killed.
- **`max_instances: 0`**: Disables all dispatch for the model. Queued jobs wait until you scale back up. Useful for temporarily prioritizing other models.
- **`reload_workers: true`**: Only the targeted model is rotated. Other adapters continue running unchanged.
- **LLM aliasing**: For LLMs, path IDs accept either `llm:my-model` or plain `my-model`.

---

### POST /v1/models/{model_id}/reload -- Reload One Model

Reload one model's workers using the already-persisted config. This is the explicit per-model reload path when you want new worker settings or adapter code to take effect without editing files or restarting arbiter.

**Request**

```
POST /v1/models/custom-llm/reload
```

**Response (200)**

```json
{
  "model_id": "llm:custom-llm",
  "added": 1,
  "removed": 1,
  "condemned": 0,
  "status": "reloaded"
}
```

---

### DELETE /v1/models/{model_id}/queue -- Clear Queued Jobs

Cancel all queued (not running) jobs for a model.

**Request**

```
DELETE /v1/models/moondream/queue
```

**Response (200)**

```json
{
  "model_id": "moondream",
  "cancelled": 15
}
```

| Field | Type | Description |
|-------|------|-------------|
| `cancelled` | int | Number of queued jobs cancelled |

Running jobs are not affected. Combine with `max_instances: 0` to fully drain a model.

---

### DELETE /v1/models/{model_id}/running -- Kill Running Jobs

Cancel all queued AND running jobs for a model. Sends SIGUSR1 to all active instances to abort in-progress inference.

**Request**

```
DELETE /v1/models/moondream/running
```

**Response (200)**

```json
{
  "model_id": "moondream",
  "cancelled_queued": 5,
  "cancelled_running": 3
}
```

| Field | Type | Description |
|-------|------|-------------|
| `cancelled_queued` | int | Queued/scheduled jobs cancelled in the store |
| `cancelled_running` | int | Running jobs signalled to abort |

Running jobs receive a cancel signal and will transition to `cancelled` state shortly after. This is a hard stop — use `DELETE /v1/models/{model_id}/queue` if you only want to clear the queue without killing running work.

---

### DELETE /v1/models/{model_id}/workers -- Hard Kill One Adapter

Force-kill all worker processes for one model without restarting arbiter. Queued jobs are cancelled, active jobs are marked failed immediately, and arbiter recreates fresh stopped worker slots for that model using its current config.

**Request**

```
DELETE /v1/models/tts-voxtral/workers
```

**Response (200)**

```json
{
  "model_id": "tts-voxtral",
  "cancelled_queued": 2,
  "failed_active": 1,
  "killed_workers": 1,
  "recreated": 1,
  "status": "hard_killed"
}
```

Use this when one adapter is wedged and you want a clean per-model reset without touching the rest of arbiter.

---

### DELETE /v1/models/{model_id} -- Remove a Model

Remove a model configuration and its routing entry without restarting arbiter.

- Default behavior: refuses removal if the model still has queued or active jobs.
- `?force=1`: cancels queued jobs, fails active jobs, hard-kills worker processes, removes config, and removes any job-type mappings that pointed at that model.

**Request**

```
DELETE /v1/models/birefnet-alt?force=1
```

**Response (200)**

```json
{
  "model_id": "birefnet-alt",
  "force": true,
  "removed_job_types": [],
  "cancelled_queued": 0,
  "failed_active": 0,
  "killed_workers": 1,
  "status": "removed"
}
```

If a built-in job type mapped to the removed model, that job type becomes unavailable until another model is mapped to it.

---

### POST /v1/reserve -- Reserve VRAM Budget

Reserve VRAM budget space to prevent the scheduler from using it for model loads. Useful for adapter testing or manual GPU work.

**Request**

```
POST /v1/reserve
Content-Type: application/json

{"memory_gb": 64, "label": "adapter testing"}
```

**Response (201)**

```json
{
  "reservation_id": "abc123",
  "memory_gb": 64.0,
  "label": "adapter testing"
}
```

### GET /v1/reserve -- List Active Reservations

Returns all active VRAM reservations.

### DELETE /v1/reserve/{id} -- Release a Reservation

Releases a previously created VRAM reservation.

---

## 3. Job Types Reference

Still-image creation and editing are not Arbiter job types. Requests using
`image-generate`, `image-edit`, Flux/Flux2/Schnell/Kontext/LoRA, Z-Image, or
other still-image generator aliases return HTTP 400. Use the Mac mini Codex
image service. BiRefNet background removal and LTX2 video remain supported.

**One scoped exception — `reference-image-edit` (owner decision 2026-09-16).**
A reference-conditioned local editor (FLUX.2-klein-9B, `venvs/flux2`) whose
only purpose is to render *reference targets* for other pipelines — e.g. a
"what would a pro DSLR shot of this photo look like" image that a per-segment
grading loop then steers the ORIGINAL pixels toward. It always requires an
input image (no text-to-image path), it is never wired into `generate_image`,
`daz-agent-sdk`, or the Codex IGS route, and it must never be used as a
fallback for real image generation. Cannot be reached through `image-edit`,
`image-generate`, or any other job type, and cannot be redirected to another
adapter.

```json
{"type": "reference-image-edit",
 "params": {"prompt": "the same photo taken with a professional DSLR, ...",
            "image_file": "/mnt/arbiter-store/inbox/photo.jpg",
            "steps": 4, "guidance_scale": 1.0, "seed": 42}}
```

Result: `{"format":"png","width":W,"height":H,"steps":4,"seed":42,"file":"result.png",
"model":"black-forest-labs/FLUX.2-klein-9B"}` plus `result_path`. Inputs larger
than 1536 px on the long side are downscaled (klein is a ~1 MP model).

**Second scoped exception — `qwen-image` (owner decision, 2026-09-21).**
A local unified text-to-image + reference-image editing adapter
(`Qwen/Qwen-Image-2.1`, 7B single-stream DiT + Qwen3-VL text encoder, ~33 GB
bf16, `venvs/qwenimage`, declared 44 GB) exposed only through the
`qwen-image` job type / `qwen-image-2.1` model id. `prompt` alone is
text-to-image; `prompt` + `image` switches to edit/enhance/multi-reference
mode (the pipeline derives output dimensions from the condition image's
aspect ratio at `output_resolution`, default 1024). Native RGBA transparency
is prompt-driven ("This is an RGBA image with transparency. ..."). The model
is meant to be sampled WITHOUT classifier-free guidance: `true_cfg_scale`
stays 1.0 unless a `negative_prompt` justifies raising it. Sides cap at
2752 px and snap to /16; steps default 40 (max 60). Like exception #1 it is
not wired into `generate_image` / `daz-agent-sdk` / the Codex IGS route, and
every other `qwen-image*` id (LoRA variants, renamed copies) stays denied.
See `requirements/qwen-image.txt` to recreate the venv.

```json
{"type": "qwen-image",
 "params": {"prompt": "a panda riding a bicycle through a bamboo forest, ...",
            "width": 1280, "height": 768, "steps": 40, "seed": 42}}
{"type": "qwen-image",
 "params": {"prompt": "the same shot as if taken by the greatest photographer ...",
            "image_file": "/mnt/arbiter-store/inbox/photo.jpg",
            "output_resolution": 1280}}
```

Result: `{"format":"png","mode":"t2i"|"edit","width":W,"height":H,"steps":N,
"seed":S,"true_cfg_scale":C,"model":"Qwen/Qwen-Image-2.1","file":"result.png"}`
plus `result_path`.

**Fifth scoped exception — `qwen-image-turbo` (owner decision, 2026-10-10).**
The official accelerated checkpoint `Qwen/Qwen-Image-2.1-Turbo`, same
`QwenImage21Pipeline` and same 7B architecture, exposed only through the
`qwen-image-turbo` job type / `qwen-image-2.1-turbo` model id. The checkpoint
ships an 8-step `sample_sigmas` schedule; `steps` is recorded as
`requested_steps` but does not override that grid, and the adapter does not
pass a call-time `sigmas` list. Prefix KV caching defaults on (`use_kv_cache`).
It is not wired into `generate_image` / IGS. The worker is
`venvs/qwenimage-turbo` because the stock diffusers pin predates the schedule
support (diffusers `da1d3829`, PR #14950). Weights live at
`/home/darren/nvme-models/Qwen-Image-2.1-Turbo` on Spark — do not set
`auto_download`; the T9 hub cache cannot hold another 32 GB copy. Declared
52 GB. See `requirements/qwen-image-turbo.txt`.

```json
{"type": "qwen-image-turbo",
 "params": {"prompt": "a red panda in a yellow raincoat, misty cedar forest",
            "width": 1024, "height": 1024, "seed": 42}}
```

Result adds `"schedule":"checkpoint-sample-sigmas"`, `"requested_steps"`,
and `"use_kv_cache"`. `steps` is the actual schedule length (8).

**Owner-directed benchmark — `flux3-klein-bf16` / `flux3-klein-fp8` /
`flux3-klein-nvfp4` (2026-10-16).** FLUX 3 Image Klein distilled
(`black-forest-labs/flux-3-image-klein` rev `8454017…`, reference code
`45e57c9…`, `venvs/flux3`) at three exact precisions, each served only
through its identically named job type. Text-to-image only: 16 steps, no CFG,
no prompt upsampler, default 1024x1024, explicit seed. Unknown params are
rejected. Not wired into `generate_image` / IGS and never a fallback; every
other `flux*` id stays denied. Results add `precision`, `provenance`,
`timings` and peak `memory`. See `docs/flux3-klein.md`.

```json
{"type": "flux3-klein-nvfp4",
 "params": {"prompt": "a red fox in fresh snow, golden hour", "seed": 7}}
```

<!-- Retired still-image API reference intentionally hidden; retained only as migration history.

### 3.1 image-generate

Generate an image from a text prompt using Flux Schnell.

**Model**: `flux-schnell` (32 GB VRAM)

**Parameters**

| Parameter      | Type   | Required | Default | Description                                           |
|----------------|--------|----------|---------|-------------------------------------------------------|
| `prompt`       | string | Yes      | --      | Text description of the desired image                 |
| `width`        | int    | No       | 1024    | Output width in pixels                                |
| `height`       | int    | No       | 1024    | Output height in pixels                               |
| `aspect_ratio` | string | No       | null    | Aspect ratio override (e.g. `"16:9"`, `"3:2"`)       |
| `steps`        | int    | No       | 4       | Number of diffusion steps (more = higher quality)     |
| `seed`         | int    | No       | 42      | Random seed for reproducibility                       |
| `transparent`  | bool   | No       | false   | Generate with transparent background                  |

**Result Object**

```json
{
  "format": "png",
  "width": 1024,
  "height": 1024,
  "data": "<base64-encoded PNG>"
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 32 GB     |
| Model load     | ~248 s    |
| Inference      | ~12 s     |
| Cold start     | ~260 s    |

**curl Example**

```bash
# Submit job
curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "type": "image-generate",
    "params": {
      "prompt": "A golden retriever playing in autumn leaves, oil painting style",
      "width": 1024,
      "height": 1024,
      "steps": 4,
      "seed": 123
    }
  }'

# Response:
# {"job_id":"abc123","status":"queued","model":"flux-schnell","estimated_seconds":12.0}

# Poll for result
curl -s http://localhost:8400/v1/jobs/abc123

# When completed, decode the image:
curl -s http://localhost:8400/v1/jobs/abc123 | jq -r '.result.data' | base64 -d > output.png
```

---

### 3.2 image-edit

Transform an existing image guided by a text prompt (image-to-image).

**Model**: `flux-schnell` (32 GB VRAM)

**Parameters**

| Parameter     | Type   | Required | Default | Description                                           |
|---------------|--------|----------|---------|-------------------------------------------------------|
| `prompt`      | string | Yes      | --      | Text description of the desired transformation        |
| `image`       | string | Yes      | --      | Base64-encoded input image                            |
| `width`       | int    | No       | 1024    | Output width in pixels                                |
| `height`      | int    | No       | 1024    | Output height in pixels                               |
| `steps`       | int    | No       | 4       | Number of diffusion steps                             |
| `seed`        | int    | No       | 42      | Random seed for reproducibility                       |
| `strength`    | float  | No       | 0.75    | How much to transform (0.0 = no change, 1.0 = full)  |
| `transparent` | bool   | No       | false   | Generate with transparent background                  |

**Result Object**

```json
{
  "format": "png",
  "width": 1024,
  "height": 1024,
  "data": "<base64-encoded PNG>"
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 32 GB     |
| Model load     | ~248 s    |
| Inference      | ~12 s     |
| Cold start     | ~260 s    |

**curl Example**

```bash
# Encode your input image
IMAGE_B64=$(base64 -w0 input.png)

# Submit job
curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"image-edit\",
    \"params\": {
      \"prompt\": \"Make it look like a watercolor painting\",
      \"image\": \"$IMAGE_B64\",
      \"strength\": 0.6,
      \"steps\": 4,
      \"seed\": 99
    }
  }"

# Poll and decode
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.data' | base64 -d > edited.png
```

---

-->

### 3.3 background-remove

Remove the background from an image, producing a transparent PNG.

**Model**: `birefnet` (1 GB VRAM)

**Parameters**

| Parameter | Type   | Required | Default | Description                    |
|-----------|--------|----------|---------|--------------------------------|
| `image`   | string | Yes      | --      | Base64-encoded input image     |

**Result Object**

```json
{
  "format": "png",
  "data": "<base64-encoded PNG with alpha channel>"
}
```

**Timing Estimates**

| Metric         | Value    |
|----------------|----------|
| VRAM           | 1 GB     |
| Model load     | ~5.4 s   |
| Inference      | ~1 s     |
| Cold start     | ~6.4 s   |

**curl Example**

```bash
IMAGE_B64=$(base64 -w0 photo.jpg)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"background-remove\",
    \"params\": {
      \"image\": \"$IMAGE_B64\"
    }
  }"

# Poll and decode
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.data' | base64 -d > no-bg.png
```

---

### 3.4 caption

Generate a text caption describing an image.

**Model**: `moondream` (18 GB VRAM)

**Parameters**

| Parameter | Type   | Required | Default    | Description                                      |
|-----------|--------|----------|------------|--------------------------------------------------|
| `image`   | string | Yes      | --         | Base64-encoded input image                       |
| `length`  | string | No       | `"normal"` | Caption length: `"short"`, `"normal"`, or `"long"` |

**Result Object**

```json
{
  "text": "A golden retriever sitting on a wooden porch, looking at the camera with its tongue out. The background shows a garden with blooming flowers."
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 18 GB     |
| Model load     | ~142 s    |
| Inference      | ~103 s    |
| Cold start     | ~245 s    |

**curl Example**

```bash
IMAGE_B64=$(base64 -w0 photo.jpg)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"caption\",
    \"params\": {
      \"image\": \"$IMAGE_B64\",
      \"length\": \"long\"
    }
  }"

# Poll for result
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.text'
```

---

### 3.5 query

Ask a question about an image and get a text answer (visual question answering).

**Model**: `moondream` (18 GB VRAM)

**Parameters**

| Parameter  | Type   | Required | Default | Description                    |
|------------|--------|----------|---------|--------------------------------|
| `image`    | string | Yes      | --      | Base64-encoded input image     |
| `question` | string | Yes      | --      | Question about the image       |

**Result Object**

```json
{
  "text": "There are three people in the image."
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 18 GB     |
| Model load     | ~142 s    |
| Inference      | ~103 s    |
| Cold start     | ~245 s    |

**curl Example**

```bash
IMAGE_B64=$(base64 -w0 photo.jpg)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"query\",
    \"params\": {
      \"image\": \"$IMAGE_B64\",
      \"question\": \"How many people are in this image?\"
    }
  }"

# Poll for result
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.text'
```

---

### 3.6 detect

Detect and locate objects in an image by label.

**Model**: `moondream` (18 GB VRAM)

**Parameters**

| Parameter | Type   | Required | Default | Description                           |
|-----------|--------|----------|---------|---------------------------------------|
| `image`   | string | Yes      | --      | Base64-encoded input image            |
| `object`  | string | Yes      | --      | Object label to detect (e.g. `"car"`) |

**Result Object**

```json
{
  "objects": [
    {"label": "car", "x_min": 0.12, "y_min": 0.34, "x_max": 0.56, "y_max": 0.78},
    {"label": "car", "x_min": 0.60, "y_min": 0.40, "x_max": 0.85, "y_max": 0.72}
  ]
}
```

Bounding box coordinates are normalized to [0, 1] relative to image dimensions.

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 18 GB     |
| Model load     | ~142 s    |
| Inference      | ~103 s    |
| Cold start     | ~245 s    |

**curl Example**

```bash
IMAGE_B64=$(base64 -w0 street.jpg)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"detect\",
    \"params\": {
      \"image\": \"$IMAGE_B64\",
      \"object\": \"car\"
    }
  }"

# Poll for result
curl -s http://localhost:8400/v1/jobs/{job_id} | jq '.result.objects'
```

---

### 3.7 transcribe

Transcribe speech audio to text.

**Model**: `whisper-large` (6 GB VRAM)

**Parameters**

| Parameter  | Type   | Required | Default | Description                                                |
|------------|--------|----------|---------|------------------------------------------------------------|
| `audio`    | string | Yes      | --      | Base64-encoded audio file (WAV, MP3, FLAC, etc.)           |
| `language` | string | No       | `"en"`  | Language code (e.g. `"en"`, `"es"`, `"fr"`, `"de"`, `"ja"`) |

**Result Object**

```json
{
  "text": "Hello, this is a test of the transcription system.",
  "language": "en"
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 6 GB      |
| Model load     | ~11.3 s   |
| Inference      | ~1.8 s    |
| Cold start     | ~13.1 s   |

**curl Example**

```bash
AUDIO_B64=$(base64 -w0 recording.wav)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"transcribe\",
    \"params\": {
      \"audio\": \"$AUDIO_B64\",
      \"language\": \"en\"
    }
  }"

# Poll for result
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.text'
```

---

### 3.8 tts-custom

Generate speech audio from text using built-in voices.

**Model**: `tts-custom` (4 GB VRAM)

**Parameters**

| Parameter     | Type   | Required | Default     | Description                              |
|---------------|--------|----------|-------------|------------------------------------------|
| `text`        | string | Yes      | --          | Text to speak                            |
| `speaker`     | string | No       | `"Aiden"`   | Built-in voice name                      |
| `language`    | string | No       | `"English"` | Output language                          |
| `temperature` | float  | No       | 0.9         | Sampling temperature (lower = more stable) |

**Result Object**

```json
{
  "format": "wav",
  "duration_seconds": 4.2,
  "data": "<base64-encoded WAV>"
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 4 GB      |
| Model load     | ~43 s     |
| Inference      | ~4 s      |
| Cold start     | ~47 s     |

**curl Example**

```bash
curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "type": "tts-custom",
    "params": {
      "text": "Hello! Welcome to the Arbiter text-to-speech system.",
      "speaker": "Aiden",
      "language": "English",
      "temperature": 0.8
    }
  }'

# Poll and decode
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.data' | base64 -d > speech.wav
```

---

### 3.9 tts-clone

Generate speech using a cloned voice from a reference audio sample.

**Model**: `tts-clone` (4 GB VRAM)

**Parameters**

| Parameter     | Type   | Required | Default     | Description                                                  |
|---------------|--------|----------|-------------|--------------------------------------------------------------|
| `text`        | string | Yes      | --          | Text to speak                                                |
| `ref_audio`   | string | Yes*     | --          | Base64-encoded reference audio of the voice to clone         |
| `ref_audio_file` | string | Yes* | --          | Alternative: file path or `ref:` reference (e.g., `"ref:abc123.wav"`) |
| `ref_text`    | string | No       | null        | Transcript of the reference audio (improves cloning quality) |
| `language`    | string | No       | `"English"` | Output language                                              |
| `temperature` | float  | No       | 0.9         | Sampling temperature                                         |

**Result Object**

```json
{
  "format": "wav",
  "duration_seconds": 5.1,
  "data": "<base64-encoded WAV>"
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 4 GB      |
| Model load     | ~43 s     |
| Inference      | ~4 s      |
| Cold start     | ~47 s     |

*Provide either `ref_audio` (base64) or `ref_audio_file` (path or ref), not both.

**curl Examples**

```bash
# Option 1: Base64 inline
REF_AUDIO_B64=$(base64 -w0 reference_voice.wav)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"tts-clone\",
    \"params\": {
      \"text\": \"This sentence will be spoken in the cloned voice.\",
      \"ref_audio\": \"$REF_AUDIO_B64\",
      \"ref_text\": \"This is the transcript of the reference audio clip.\",
      \"language\": \"English\",
      \"temperature\": 0.9
    }
  }"

# Option 2: Reference file (upload once, reuse forever)
curl -s -X POST http://localhost:8400/v1/refs -F file=@reference_voice.wav
# => {"ref_id": "a1b2c3d4e5f6.wav", ...}

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "type": "tts-clone",
    "params": {
      "text": "This sentence will be spoken in the cloned voice.",
      "ref_audio_file": "ref:a1b2c3d4e5f6.wav",
      "ref_text": "This is the transcript of the reference audio clip.",
      "language": "English",
      "temperature": 0.9
    }
  }'

# Poll and decode
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.data' | base64 -d > cloned_speech.wav
```

---

### 3.10 tts-design

Generate speech using a voice synthesized from a text description.

**Model**: `tts-design` (4 GB VRAM)

**Parameters**

| Parameter           | Type   | Required | Default                      | Description                          |
|---------------------|--------|----------|------------------------------|--------------------------------------|
| `text`              | string | Yes      | --                           | Text to speak                        |
| `voice_description` | string | No       | `"A clear neutral voice."`   | Natural language description of the desired voice characteristics |
| `language`          | string | No       | `"English"`                  | Output language                      |
| `temperature`       | float  | No       | 0.9                          | Sampling temperature                 |

**Result Object**

```json
{
  "format": "wav",
  "duration_seconds": 3.8,
  "data": "<base64-encoded WAV>"
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 4 GB      |
| Model load     | ~43 s     |
| Inference      | ~5 s      |
| Cold start     | ~48 s     |

**curl Example**

```bash
curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "type": "tts-design",
    "params": {
      "text": "Good morning! Here is your daily news briefing.",
      "voice_description": "A warm, deep male voice with a British accent. Calm and authoritative.",
      "language": "English",
      "temperature": 0.85
    }
  }'

# Poll and decode
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.data' | base64 -d > designed_voice.wav
```

---

### 3.11 talking-head

Generate a lip-synced talking head video from a portrait image and audio clip.

**Model**: `sonic` (5 GB VRAM)

**Parameters**

| Parameter       | Type   | Required | Default | Description                                               |
|-----------------|--------|----------|---------|-----------------------------------------------------------|
| `image`         | string | Yes      | --      | Base64-encoded portrait image (face clearly visible)      |
| `audio`         | string | Yes      | --      | Base64-encoded audio clip to lip-sync                     |
| `dynamic_scale` | float  | No       | 1.0     | Controls amount of head/face movement (higher = more)     |
| `seed`          | int    | No       | null    | Random seed for reproducibility                           |

**Result Object**

```json
{
  "format": "mp4",
  "duration_seconds": 8.5,
  "data": "<base64-encoded MP4 video>"
}
```

**Timing Estimates**

| Metric         | Value     |
|----------------|-----------|
| VRAM           | 5 GB      |
| Model load     | ~11 s     |
| Inference      | ~45 s     |
| Cold start     | ~56 s     |

**curl Example**

```bash
IMAGE_B64=$(base64 -w0 portrait.jpg)
AUDIO_B64=$(base64 -w0 speech.wav)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"talking-head\",
    \"params\": {
      \"image\": \"$IMAGE_B64\",
      \"audio\": \"$AUDIO_B64\",
      \"dynamic_scale\": 1.0
    }
  }"

# Poll and decode
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.data' | base64 -d > talking_head.mp4
```

---

### 3.12 video-generate

Generate a video from reference images and audio (text/audio-to-video).

**Model**: `ltx2` (55 GB VRAM)

**Parameters**

| Parameter    | Type     | Required | Default   | Description                                                |
|--------------|----------|----------|-----------|------------------------------------------------------------|
| `images`     | string[] | Yes      | --        | List of base64-encoded reference images                    |
| `audio`      | string   | Yes      | --        | Base64-encoded audio track                                 |
| `transcript` | string   | No       | null      | Text transcript to guide video content                     |
| `resolution` | string   | No       | `"large"` | Output resolution: `"small"`, `"medium"`, or `"large"`     |
| `fps`        | int      | No       | 24        | Frames per second                                          |
| `seed`       | int      | No       | 42        | Random seed for reproducibility                            |

**Result Object**

```json
{
  "format": "mp4",
  "duration_seconds": 12.0,
  "fps": 24,
  "data": "<base64-encoded MP4 video>"
}
```

**Timing Estimates**

| Metric         | Value      |
|----------------|------------|
| VRAM           | 55 GB      |
| Model load     | ~30 s      |
| Inference      | ~120 s     |
| Cold start     | ~150 s     |

**curl Example**

```bash
IMG1_B64=$(base64 -w0 frame1.jpg)
IMG2_B64=$(base64 -w0 frame2.jpg)
AUDIO_B64=$(base64 -w0 soundtrack.wav)

curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d "{
    \"type\": \"video-generate\",
    \"params\": {
      \"images\": [\"$IMG1_B64\", \"$IMG2_B64\"],
      \"audio\": \"$AUDIO_B64\",
      \"transcript\": \"A serene forest scene transitions to a mountain lake at sunrise.\",
      \"resolution\": \"large\",
      \"fps\": 24,
      \"seed\": 42
    }
  }"

# Poll and decode
curl -s http://localhost:8400/v1/jobs/{job_id} | jq -r '.result.data' | base64 -d > generated_video.mp4
```

---

### 3.13 vocal-stem

Separate an on-disk audio master into its vocal stem and normalize that stem
to a target integrated loudness with a true-peak ceiling. Used by the
mv-lipsync renderer's L1 stage; the returned `stats` loudness record is the
audited pre/post-LUFS evidence for downstream a2v levers.

Unlike `demucs` (base64 in, two stems back for remixing), `vocal-stem`
operates on an absolute file path on spark local disk and produces exactly one
normalized stem plus a stats record. The separation model is not negotiable:
anything but `htdemucs` is rejected.

**Model**: `vocal-stem` (8 GB VRAM; runs in a `venvs/demucs` subprocess)

**Parameters**

| Parameter      | Type   | Required | Default     | Description                                                        |
|----------------|--------|----------|-------------|--------------------------------------------------------------------|
| `audio_file`   | string | Yes      | --          | Absolute path to the audio master on spark local disk; must exist  |
| `model`        | string | No       | `"htdemucs"`| Separation model; only `htdemucs` is supported (anything else fails)|
| `target_lufs`  | float  | No       | `-14.0`     | Integrated-loudness target for `vocals_normalized.wav`             |
| `duration`     | float  | No       | null        | Optional hint for time estimation                                  |

**Result Object**

```json
{
  "format": "wav",
  "file": "vocals_normalized.wav",
  "vocals": "vocals.wav",
  "normalized": "vocals_normalized.wav",
  "stats": "stats.json",
  "samplerate": 44100,
  "duration_seconds": 183.2,
  "input_lufs": -22.4,
  "output_lufs": -14.0,
  "gain_db": 8.4,
  "peak_dbtp": -1.0,
  "model": "htdemucs",
  "seconds": 183.2
}
```

`output_dir` files: `vocals.wav` (raw stem), `vocals_normalized.wav`
(gain-matched to `target_lufs`, whole-stem ceiling attenuation applied so the
true peak never exceeds -1 dBTP), and `stats.json`
(`{input_lufs, output_lufs, gain_db, peak_dbtp, model, seconds}` — real
measured values, the actual applied gain, never assumed). `input_lufs` is the
loudness of the extracted vocal stem before normalization; `gain_db` is the
total applied gain including any ceiling attenuation, so
`output_lufs == input_lufs + gain_db` always holds.

**Timing Estimates**

| Metric         | Value                          |
|----------------|--------------------------------|
| VRAM           | 8 GB                           |
| Inference      | ~30 s for a 3-minute master    |
| Ceiling        | if the LUFS gain would push the true peak above -1 dBTP, the whole stem is attenuated to the ceiling and the recorded `output_lufs`/`gain_db` reflect that |

**curl Example**

```bash
curl -s -X POST http://localhost:8400/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "type": "vocal-stem",
    "params": {
      "audio_file": "/home/darren/video-runs/mv-lipsync/chatswood/audio_full.mp3",
      "target_lufs": -14.0
    }
  }'

curl -s http://localhost:8400/v1/jobs/{job_id} | jq '.result.stats'
```

---

### 3.14 ltx25-denoise1

Stage-1 LTX 2.5 denoise: decode an encoded latent+mux bundle to raw frames
(`result.mp4` in `output_dir`). Internal pipeline job type used by the
mv-lipsync renderer; listed here for its tuning parameters.

**Model**: `ltx25` (48 GB VRAM)

**Parameters**

| Parameter             | Type   | Required | Default | Description                                                              |
|-----------------------|--------|----------|---------|--------------------------------------------------------------------------|
| `encoded_file`        | string | Yes      | --      | Absolute path to the stage-0 encode bundle on spark local disk           |
| `audio_file`          | string | Yes      | --      | Absolute path to the audio track on spark local disk                     |
| `start_time`          | float  | No       | `0.0`   | Chunk start in seconds (audio mux slice offset)                          |
| `fps`                 | float  | No       | `25.0`  | Output frame rate                                                        |
| `num_inference_steps` | int    | No       | `30`    | Stage-1 diffusion steps                                                  |
| `a2v_guidance_scale`  | float  | No       | `3.0`   | Stage-1 audio-conditioning guidance scale; must be `>= 1.0` or the job fails with `InferenceError`. Forwarded verbatim to the ltx25-spark runner's `FastPipeline.run_denoise_gpu` — the A/B lever trading mouth fidelity against identity drift. |
| `stage1_guiding_keyframes` | bool | No | `false` | Opt-in. Must be a JSON boolean; `1`, `"true"`, and `null` are rejected. When `true`, after `load_denoise_input` the adapter converts only the stage-1 frame-0 `VideoConditionByLatentIndex` into `VideoConditionByKeyframeIndex(keyframes=same latent tensor, frame_idx=0, strength=same strength)`. Seed, images, audio, prompt contexts, and stage-2 inputs are unchanged. Stage 2 is still rebuilt from `images` by `combined_image_conditionings`, so this is not full official keyframe-interpolation equivalence. Absent or `false` keeps the historical path. |
| `generated_keyframes` | int | No | `0` | Opt-in interior slots. Must be a JSON integer in `[0, 8]`; booleans, floats, and `null` are rejected. When positive, after `load_denoise_input` the adapter appends one `VideoGeneratedKeyframeSlots` item to `stage_1_conditionings`. Positions match `evenly_spaced_keyframe_positions`: `torch.linspace(0, num_frames - 1, count + 2)` rounded, endpoints excluded. Existing stage-1 items, seed, images, audio, and prompt tensors are unchanged. Stage 2 still refines the upscaled stage-1 latent, matching the official two-stage path. `0` or absent does not import the slot type and leaves the bundle untouched. Do not set this together with `generated_keyframe_positions`. |
| `generated_keyframe_positions` | list[int] | No | `[]` | Explicit interior pixel frames instead of even spacing. Must be a JSON list of at most 8 strictly increasing non-negative integers. Endpoints (`0` and the last frame) are rejected when the bundle frame count is known. Empty leaves the historical path. |
| `stage2_drop_end_image` | bool | No | `false` | Opt-in. When true, after load the adapter removes non-zero-frame images from the bundle `images` list so stage 2 does not rebuild the end anchor. Stage-1 conditionings are left untouched. Must be a JSON boolean. False or absent leaves images unchanged. Do not set this together with `end_image_strength`. |
| `end_image_strength` | float | No | absent | Opt-in. When set to a JSON number in `(0, 1]`, after load the adapter sets that strength on stage-1 end keyframe conditionings and on non-zero-frame images used to rebuild stage 2. Frame 0 is unchanged. Absent leaves the encoded strength untouched. Booleans are rejected. |

---

## 4. Client Workflow

### Typical Polling Pattern

All Arbiter interactions follow the same three-step pattern: submit, poll, retrieve.

#### Python Example

```python
import base64
import time
import requests

ARBITER = "http://localhost:8400"

def run_job(job_type: str, params: dict, poll_interval: float = 1.0) -> dict:
    """Submit a job and poll until it completes. Returns the result dict."""

    # Step 1: Submit
    resp = requests.post(f"{ARBITER}/v1/jobs", json={
        "type": job_type,
        "params": params,
    })
    resp.raise_for_status()
    job = resp.json()
    job_id = job["job_id"]
    print(f"Submitted {job_type} job: {job_id} (est. {job['estimated_seconds']}s)")

    # Step 2: Poll
    while True:
        resp = requests.get(f"{ARBITER}/v1/jobs/{job_id}")
        resp.raise_for_status()
        status = resp.json()

        if status["status"] == "completed":
            print(f"Job completed in {status['finished_at'] - status['created_at']:.1f}s")
            return status["result"]

        if status["status"] == "failed":
            raise RuntimeError(f"Job failed: {status['error']}")

        if status["status"] == "cancelled":
            raise RuntimeError("Job was cancelled")

        time.sleep(poll_interval)


# --- Usage Examples ---

# Remove a background
result = run_job("background-remove", {"image_file": "/staged/photo.png"})


# Transcribe audio
with open("recording.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

result = run_job("transcribe", {"audio": audio_b64, "language": "en"})
print(result["text"])


# Caption an image
with open("photo.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

result = run_job("caption", {"image": image_b64, "length": "long"})
print(result["text"])
```

#### curl Polling Script

```bash
#!/usr/bin/env bash
# Usage: ./poll_job.sh <job_id>

JOB_ID="$1"
BASE="http://localhost:8400"

while true; do
  RESPONSE=$(curl -s "$BASE/v1/jobs/$JOB_ID")
  STATUS=$(echo "$RESPONSE" | jq -r '.status')

  case "$STATUS" in
    completed)
      echo "Job completed!"
      echo "$RESPONSE" | jq '.result'
      exit 0
      ;;
    failed)
      echo "Job failed: $(echo "$RESPONSE" | jq -r '.error')"
      exit 1
      ;;
    cancelled)
      echo "Job was cancelled."
      exit 1
      ;;
    *)
      echo "Status: $STATUS ..."
      sleep 1
      ;;
  esac
done
```

### Using Reference Files

For files reused across many jobs (e.g., a voice sample for TTS cloning), upload once and reference by ID:

```python
# Upload once
resp = requests.post(f"{ARBITER}/v1/refs", files={"file": open("voice.wav", "rb")})
ref_id = resp.json()["ref_id"]  # e.g., "a1b2c3d4e5f6.wav"

# Reuse in any number of jobs — no re-upload, no base64 encoding
for text in texts:
    run_job("tts-clone", {
        "text": text,
        "ref_audio_file": f"ref:{ref_id}",
        "ref_text": "Reference transcript",
    })

# Clean up when done
requests.delete(f"{ARBITER}/v1/refs/{ref_id}")
```

Every job type that accepts binary data supports `_file` params. For example:
- `image_file` for background-remove, caption, query, detect, talking-head
- `audio_file` for transcribe, talking-head
- `ref_audio_file` for tts-clone

All `_file` params accept either an absolute filesystem path or a `ref:` reference.

### Decoding Base64 Results

All binary results (images, audio, video) are returned as base64 strings in the `result.data` field.

**Python**

```python
import base64

raw_bytes = base64.b64decode(result["data"])
with open(f"output.{result['format']}", "wb") as f:
    f.write(raw_bytes)
```

**Bash**

```bash
curl -s http://localhost:8400/v1/jobs/{job_id} \
  | jq -r '.result.data' \
  | base64 -d > output.png
```

**JavaScript/Node.js**

```javascript
const result = await fetch(`http://localhost:8400/v1/jobs/${jobId}`).then(r => r.json());
const buffer = Buffer.from(result.result.data, 'base64');
require('fs').writeFileSync(`output.${result.result.format}`, buffer);
```

### Error Handling Best Practices

1. **Always check HTTP status codes.** A 202 on submit means accepted, not completed. A 4xx means your request was rejected before queueing.

2. **Handle all terminal states.** When polling, check for `completed`, `failed`, and `cancelled`. Do not assume a job will always succeed.

3. **Use estimated_seconds for adaptive polling.** The submit response includes an estimate. Use it to set your initial delay before the first poll:

   ```python
   estimated = submit_response["estimated_seconds"] or 5.0
   time.sleep(estimated * 0.8)  # Wait for 80% of the estimate, then start polling
   ```

4. **Set a timeout.** Do not poll forever. Set a reasonable maximum wait time based on the job type:

   ```python
   MAX_WAIT = estimated * 3  # Give it 3x the estimate
   start = time.time()
   while time.time() - start < MAX_WAIT:
       # ... poll ...
   else:
       # Cancel the job and handle the timeout
       requests.delete(f"{ARBITER}/v1/jobs/{job_id}")
   ```

5. **Cancel jobs you no longer need.** If the user navigates away or the result is no longer needed, cancel the job to free up the queue:

   ```python
   requests.delete(f"{ARBITER}/v1/jobs/{job_id}")
   ```

---

## 5. Model Memory & Scheduling

### Model Reference Table

All values are from calibration on NVIDIA Grace Blackwell (128 GB VRAM, 100 GB budget).

| Model           | VRAM (GB) | Load Time | Inference Time | Max Concurrent | Keep-Alive | Used By                              |
|-----------------|-----------|-----------|----------------|----------------|------------|--------------------------------------|
| `birefnet`      | 1         | 5.4 s     | 1 s            | 2              | 300 s      | background-remove                    |
| `moondream`     | 18        | 142 s     | 103 s          | 1              | 300 s      | caption, query, detect               |
| `whisper-large` | 6         | 11.3 s    | 1.8 s          | 1              | 120 s      | transcribe                           |
| `tts-custom`    | 4         | 43 s      | 4 s            | 1              | 300 s      | tts-custom                           |
| `tts-clone`     | 4         | 43 s      | 4 s            | 1              | 300 s      | tts-clone                            |
| `tts-design`    | 4         | 43 s      | 5 s            | 1              | 300 s      | tts-design                           |
| `sonic`         | 5         | 11 s      | 45 s           | 1              | 600 s      | talking-head                         |
| `vocal-stem`    | 8         | 3 s       | ~30 s          | 1              | 120 s      | vocal-stem                           |
|| `ltx2`          | 55        | 30 s      | 120 s          | 1              | 600 s      | video-generate                       |

Cloud video renderers are not available. Do not attempt MiniMax cloud or any other hosted video API. Local video is `ltx2` / `video-generate`, `minimax-h3-local` / `video-generate-h3`, and `minimax-fast-h3` / `video-generate-fast-h3`.

### SJF Scheduling

Arbiter uses Shortest Job First (SJF) scheduling to minimize average wait time. When a job is submitted, it receives a priority score:

```
priority = avg_inference_ms + (load_ms if model is not loaded else 0)
```

**Lower scores run first.** This means:

- A loaded `background-remove` job receives no cold-load penalty and can run before a cold video job.
- Jobs whose model is already in VRAM get a significant priority boost because the `load_ms` penalty is zero.
- Priorities are re-scored whenever a model is loaded or unloaded, so the queue adapts dynamically.

### Memory Management

The memory manager enforces a VRAM budget (default 100 GB) using LRU eviction:

1. **Loading**: When a job is scheduled, its model is loaded into VRAM if not already present. If there is not enough free VRAM, idle models are evicted oldest-first until space is available.

2. **Keep-alive**: After a model finishes its last job, it stays loaded for `keep_alive_seconds` (configurable per model). This avoids reloading for bursty workloads.

3. **Eviction**: When the keep-alive timer expires and no jobs are queued for that model, it is unloaded from VRAM. Models with active jobs are never evicted.

4. **Budget enforcement**: The total VRAM of all loaded models must not exceed `vram_budget_gb`. If a model cannot fit even after evicting all idle models, the job waits until enough VRAM is freed.

### GPU-idle hung-job watchdog

A background loop inside the arbiter process samples `nvidia-smi` utilization. High util is polled every 30s; when util is at or below 5% it polls every 5s. A kill requires **two** conditions at once, because an idle GPU on its own is not evidence of a hang — a healthy worker can spend minutes in CPU-only work or on LLMCache-served turns (photo-enhance's reference/climb phases do exactly this). If a **local** instance still has active jobs (not `loading`/`starting`, not remote) while GPU util stays continuously low for 180 seconds **and that worker has emitted no stdout/stderr for the same window**, the watchdog:

1. Snapshots the running jobs (id, type, model, params, `who`/`why`, PIDs) plus log paths.
2. Writes `/mnt/arbiter-store/output/gpu-idle-kills/<timestamp>-<job>.json`.
3. Kills the worker (same `Instance.Kill` path as the emergency guardian) and fails the jobs with `killed by gpu-idle-watchdog`.
4. POSTs the report to `http://10.0.0.44:8655/investigate` so the laptop hook opens an agentd3 investigation (`origin.kind=service`, `actor=arbiter-gpu-idle-watchdog`).

Each instance entry in the report carries `silent_for_seconds` (`-1` = the worker never emitted anything). While the GPU is idle but workers are still logging, the watchdog logs `GPU idle but workers still emitting progress; not killing` at most once a minute and keeps the idle clock running, so a worker that later goes quiet is killed one idle window after its last log line — not two.

Config lives under `gpu_idle` in `local/config.json`. Zero values mean the defaults above. Set `gpu_idle.disabled: true` to turn it off. Loading-stuck remains owned by the model health watchdog; this loop only fires when inference appears to be running.

### Tips for Client Developers

- **Batch similar jobs together.** Submit related caption, audio, or video-stage work together to reduce cold loads.

- **Expect cold-start delays.** The first job for a model after it has been evicted will take significantly longer (load time + inference time). Check the table above for load times. Subsequent jobs for the same model will be much faster.

- **Small jobs get priority.** If you need a quick `background-remove` (1 second) and a slow `video-generate` (2+ minutes), the background removal will almost always run first regardless of submission order.

- **Use `GET /v1/ps` to understand system state.** Before submitting a large batch, check which models are loaded and how much VRAM is free. This helps you estimate wait times.

- **Largest models dominate VRAM.** LTX2 video stages can occupy most of the budget; plan other GPU work accordingly.

---

## 6. Rate Limits & Quotas

**There are no rate limits.** Arbiter is designed for internal use on a dedicated GPU server.

- Submit as many jobs as you want. The queue is unbounded.
- Jobs are persisted in SQLite and survive server restarts. If Arbiter crashes or is restarted, all queued jobs will resume automatically. Jobs that were in the `running` or `scheduled` state at crash time are re-queued.
- There are no per-client quotas or authentication. Every request is treated equally.
- The only practical limit is GPU throughput: jobs are processed one at a time per model (except `birefnet` which allows 2 concurrent). Submitting more jobs just makes the queue longer.

### Local GPU model residency lock

The residency lock pins **one already-loaded local worker** for the selected
model until explicitly unlocked. It neither submits a fake job nor adds a
VRAM reservation. Other models can still use the remaining accounted
capacity. If the model is cold, the lock request returns HTTP 409; use the
existing controlled preload first. The lock cannot select a remote worker.

These three endpoints require a direct loopback socket and reject browser
Origin headers. Use the host's existing authenticated SSH access and call
the local Arbiter service, not the fleet's unauthenticated public listener.

- `PUT /v1/admin/models/{model_id}/residency` — lock an existing resident worker.
- `GET /v1/admin/models/{model_id}/residency` — inspect lock and real residency.
- `DELETE /v1/admin/models/{model_id}/residency` — explicitly unlock; wakes scheduling.

The result distinguishes `locked` (intent still held) from `resident` (the
locked worker still holds its existing accounted residency), includes the
exact instance and lock time, and records `lost_reason` after worker exit,
hard memory safety, watchdog recovery, or service shutdown. A lost lock
must be explicitly unlocked before locking another worker.
Routine keepalive, queue pressure, model swaps and reservations cannot
unload the locked worker. Routine reload, downscale, model removal and
admin unload-all reject the active lock; unlock first. Genuine hard host
memory safety and explicit service shutdown remain effective.

Locks are process-local, not a persistent GPU reservation. A daemon restart
necessarily destroys physical residency and clears these records; inspect
service logs for the shutdown/loss reason and explicitly acquire a new lock
once a worker has loaded. No automatic reload or job cancellation is
performed by the lock operation. Lock state is also displayed per model in
`GET /v1/ps`.
