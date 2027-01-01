# OPERATING.md — running the four-lane Muse Glimmer server

> **Status note (2026-12-30).** Most of this manual describes the v0.1 single-prompt server and predates
> the chat renderer. Production now runs four lanes on :8011 as the `systole-muse` user unit with the
> base Muse Glimmer 1.5 30B Unbound NVFP4 pack, built from `deploy/env.production`.
> The chat route renders `messages` with the pack's Muse template (`glimmer_chat.blood`: tools, reasoning
> effort, date, response_format, media placeholders) and parses tool calls; `/v1/models` reports the
> pack's `meta.name` (`Muse-Glimmer-1.5-30B-Unbound`). The measured record is `PERFORMANCE.md`.

Everything here is how the shipped server is actually started, addressed and tuned. Numbers are measured and
cross-referenced to `PERFORMANCE.md`, which is the record; this file is the manual.

## Start

```sh
export PATH=~/.blood/bin:$PATH
export LIBRARY_PATH=/tmp:${LIBRARY_PATH:-}
cd research/blood-inference-engine/prototype
BLOOD_GLIMMER_DEVICE=1 BLOOD_SERVE4_PORT=8477 blood run blood_inference.main --release
```

The pack loads in about 90 s (19 GB). The startup lines say what it armed, including the schedule in force
and whether the tokenizer loaded — a request may name its prompt as text only when it did.

Stop it with `pkill -9 -f "store-mai[n]/run"` (the bracket keeps the pattern from matching the killing shell).
A server left over from an earlier run holds the card's memory and makes the next start fail its allocation.

## Environment

| variable | default | what it does |
|---|---|---|
| `BLOOD_SERVE4_PORT` | 8477 | the port the four lanes serve on |
| `BLOOD_PACK` | `~/basalt/models/Amuse-Glummer-30B-v1-NVFP4.basalt` | the model pack |
| `BLOOD_GLIMMER_DEVICE` | unset | set to `1` to run on the card |
| `BLOOD_SCHED_TARGET_MS` | 72 | the delay a decoding lane may see between its own tokens while another prompt fills; the chunk rate is derived from it (`PERFORMANCE.md` §8.16) |
| `BLOOD_SCHED_DUTY` | unset | pins the chunk rate to one chunk every N steps instead of deriving it — the A/B spelling |
| `BLOOD_SCHED_PICK` | `least` | `least` (least recently served) or `most` (most remaining, the pre-§8.16 schedule) |

## Endpoints

- `GET /health` — `model`, `lanes_busy`, `lanes_free`, `last_step_ms`, and whether the tokenizer loaded.
- `GET /v1/models` — the one id, the pack's `meta.name` (`Muse-Glimmer-1.5-30B-Unbound`).
- `POST /v1/completions` — the plain route. The prompt is `tokens` (an array of ids) or `text` (a string;
  both is a 400).
- `POST /v1/chat/completions` — the chat route. The prompt is the `messages` array; each message's
  `content` is taken, roles are skipped, one newline between contents, and **no chat template is applied**
  (§8.20).

Parameters both routes read, parsed by the same code: `max_tokens` (default 16), `temperature` (default 0,
greedy), `seed` (default 1), `top_k` (default 0, off), `top_p` (default 1, off; a value outside (0, 1] is read
as off), `stop` (a string or an array of strings; the reply's text is cut at the earliest occurrence and the
occurrence is not sent), `stop_token_ids` (the reply ends the step one is drawn and that token is not in it),
`stream`.

Streaming is Server-Sent Events: one `data: {...}` frame a step, a `delta.content` the client renders
immediately, an incomplete UTF-8 character held back until the token that completes it, `TCP_NODELAY` on, and
`data: [DONE]` at the end (§8.15). A client that hangs up frees its lane in the step the write failed. A
streamed reply's first frame arrives at the first token, not the last.

## Limits, and what each refusal says

- Four lanes. A fifth concurrent request is `503` before it is parsed.
- Prompt plus `max_tokens` must fit the KV context of 262144 positions — `400` names the number.
- A request body over 16 MB is `413` before it is parsed. The largest honest prompt is about 2 MB.
- A stop that is not a string or an array of strings, a `messages` value that is not readable, a text prompt
  with no tokenizer: each is refused with the reason in the body, and every refusal is logged on the server.

## What to expect, measured

Four lanes share one read of the weights per step; a step is about 50 ms at short context. Fills are the cost:

| point | fill, one lane (four filling at once) | decode, mean gap a lane |
|---|---|---|
| 8K | 423.6–423.8 s | 82.6, 68.3, 52.7, 51.4 ms |
| 32K | 1801.7–1802.3 s | 59.8, 56.0, 55.5, 53.1 ms |
| 262K | hours — the measurement is in flight | see `PERFORMANCE.md` §8.11 for the bench number |

The shape of the operating point: **four lanes at 262K decode fine and fill for hours** (§8.17), which is why
a long context should be warmed once and kept, and why prefix reuse is the next thing worth building. While
one lane fills, the others decode at the rate `BLOOD_SCHED_TARGET_MS` holds them to.

## Not supported, said plainly

No roles or chat template on the chat route; no `n > 1`, `logprobs`, tool calls or `echo`; no keep-alive
connection reuse (one request a connection); no end-of-text id in the pack, so a reply without a stop always
ends at `length`; no request queueing (busy is a 503, not a wait); no prefix reuse yet. Each of these is
recorded with its section number in `PERFORMANCE.md`, which also says what was measured live and what is
bench-only.
