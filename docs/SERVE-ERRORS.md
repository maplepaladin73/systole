# Serving error contract and bad-input audit

This is the D5 audit note from `docs/DECODE-200.md`. It records the HTTP refusals the four-lane
server already makes, the bad-input floor they were exercised against, and the one
server-fatal overflow found during that work.

## Contract

`prototype/glimmer_serve4.blood` decides a request from its bytes (`decide4`) before touching a
lane or the GPU. Refusals are JSON bodies on connection-close HTTP/1.1 replies:

| status | when | body shape |
|---|---|---|
| `200 OK` | `/health`, `/v1/models`, and admitted `/v1/completions` or `/v1/chat/completions` requests | route-specific JSON (or SSE frames when `stream: true`) |
| `400 Bad Request` | incomplete head, missing/empty prompt, both `tokens` and `text`, unreadable message or tool value, zero rendered chat tokens, bad stop/token-id shape, prompt + `max_tokens` past the KV context, or invalid math field | `{"error":"..."}` |
| `404 Not Found` | unknown route or wrong method | `{"error":"no such route"}` |
| `413 Content Too Large` | declared `Content-Length` past 16 MiB | a JSON error naming the cap |
| `501 Not Implemented` | text request when the pack carried no tokenizer | a JSON error naming the tokenizer |
| `503 Service Unavailable` | all serving lanes are busy | a JSON error naming the lane limit |

The refusal checks are pure: the same `decide4` inputs are used by the CPU tests without a pack,
card, or socket. Oversized bodies are refused from the declared `Content-Length` before any body
byte is parsed. A malformed message, an undefined JSON string escape, a lone surrogate, and
non-UTF-8 message bytes share the unreadable-value 400 path.

## Bad-input coverage

The existing CPU suites cover missing prompt, empty token list, both prompt forms, chat without a
tokenizer, full server, bad stop shapes, nested tool schemas not shadowing `max_tokens`, oversized
declared bodies, streaming flags, and streaming usage options. The live bad-input probe recorded:

| probe | observed |
|---|---|
| `GET /nope` | 404 JSON, server stays healthy |
| empty `/v1/chat/completions` body or truncated `{` | 400 JSON |
| null message content / undefined escape | 400 JSON |
| oversized body declaration | 413 (CPU decision test) |
| full lane set | 503 (CPU decision test) |
| text request without a tokenizer | 501 (CPU decision test) |
| 60-digit `max_tokens` | **69-digit/60-digit integer escaped the parser as a trap** before this fix |

## Finding fixed here: integer overflow in JSON numbers

A `max_tokens` value beyond `u64` was multiplied without a bound in `json_u64`. In a release
build the trap terminated the service process; systemd restarted it, but the request was lost
and no 400 reached the client. The same unchecked loop existed in `json_u32_list` and could
trap on a huge token id or stop id.

The parsers now use a checked decimal accumulator. A `u64` value that would overflow returns
`None`; a token id above `u32` returns `None`; the decision path therefore produces its normal
response instead of trapping. A regression test asserts the parser returns no value for both
shapes, and a `decide4` test asserts the request gets a normal admission/400 result rather than
killing the process.

## Remaining D5 work

This audit is a floor, not proof of every failure mode: client disconnect mid-stream, worker
panic, injected GPU OOM/launch failure, sync/timeout policy, systemd restart semantics, and a
full bad-input host harness against live sockets remain open in `docs/DECODE-200.md` D5.
