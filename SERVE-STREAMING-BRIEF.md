# SERVE-STREAMING-BRIEF.md — what makes the model usable from a chat client

Researched against `prototype/glimmer_serve4.blood`, `glimmer_lanes.blood`, `glimmer_kv.blood`,
`glimmer_tokens.blood`, `vendor/net/net.c`. No code changed. Every item below is written against what the
tree actually contains, not against what a general inference server usually has.

## The concurrency primitive that exists, and what it excludes

**There is none that overlaps.** `vendor/net` is blocking only:

- `accept` is polled by setting `SO_RCVTIMEO` on the listener, so a quiet listener returns `EAGAIN` after the
  timeout rather than blocking forever;
- writes are `send` in a `MSG_NOSIGNAL` loop bounded by `SO_SNDTIMEO`, and a partial write is
  unretryable — the connection is treated as broken;
- there is no `O_NONBLOCK`, no `poll`/`select`, no `TCP_NODELAY`.

Blood does have `fork`, `scope` and `Channel`, but `cuda.Sys` is **process-wide and not `shareable`**, so no
worker process or thread can touch the card. The server is therefore **one task with one loop**, and
"concurrency" here means **interleaving four lanes inside one iteration**. Nothing may run at the same time.

That single fact decides the whole design: any item that assumes a request handler can block on a socket while
the engine decodes is impossible. Everything must be non-blocking-or-skip inside the one iteration.

## Where the token becomes visible

From `glimmer_lanes.blood`, `batch_step_duty`:

```
chunk?  ->  lane_action x4  (a.tok is final here, from LAST step's logits)
        ->  forward_looped_res4  (85.66 ms at 8192, 110.24 at 262144)
        ->  lane_apply  (a.tok only becomes visible in slots[i].out here)
```

**Flush at `lane_action`, not at `lane_apply`.** `lane_action` already holds the finished token, one step
earlier than `lane_apply` makes it visible, and flushing there costs nothing because the write is issued into
the socket buffer while the step runs. The chunk must stay **before** the take: chunking moves `pos`, and
`lane_action` reads at `at: s.pos`.

## Changes, in order

### glimmer_lanes.blood

```blood
pub fn lane_take(slots: [Slot]) -> [LaneAction; 4] needs { libm.Math }
pub fn lane_step(dev, p, g, kv0, kv1, w, lctx, r0..r3, plan: [LaneAction;4], move slots) -> Vec<Slot>
pub enum FinishReason { Running, Length, Stop, Abort }
pub struct LaneAction { tok, at, decode, park, last: bool, stop: bool }
```

`batch_step_duty` keeps its signature; `lane_take` and `lane_step` are its two halves pulled apart so the
server can write between them.

### glimmer_tokens.blood

`Tok.token_bytes`, `utf8_prefix_len`. `decode` is `from_utf8_lossy`, so a token carrying the first half of a
multi-byte character would stream a replacement character. Hold the tail back until it completes.

### glimmer_serve4.blood

```blood
pub enum Wire { Json, Sse { id, model, created, include_usage, completions } }
pub enum LanePhase { Idle, Opened, Prefilling, Decoding, Finishing, Broken }
pub struct OutQueue { buf, sent, max }
pub struct LaneIo { phase, fd, wire, q, detok, ... }
pub struct Detok { raw, sent }
pub fn sse_head / sse_frame / sse_end / chunk_json / usage_json / chat_json
pub fn detok_push
pub fn chat_messages / chat_render
pub fn out_push / drain_lane
```

### vendor/net/net.c

`bi_srv_nodelay` — one `setsockopt(..., TCP_NODELAY, ...)`. Without it a small SSE frame can sit in Nagle's
window and the client sees a stall that has nothing to do with the engine.

### The loop

```
drain_all -> admit_one(head+role frame) -> schedule_plan -> chunk -> lane_take
  -> flush_plan -> drain_all -> lane_step -> retire_finished
```

### Scheduler

`Pace` gains `waited: Vec<u64>` and `deadline`, plus `pace_tick` and `schedule_plan`; `PREFILL_HALF` chunks a
prefill when a decoding lane is owed a step; `n` is threaded through `kv_attend_devn` / `forward_prefill_n`
(the kernel already takes the width).

## Ordered task list

| id | change |
|---|---|
| C1 | `eos` / `finish` on `Slot`, stop on EOS |
| C2 | split `lane_take` / `lane_step` |
| C3 | `Tok.token_bytes`, `utf8_prefix_len` |
| C4 | `Detok` held-back tail |
| C5 | SSE and chunk JSON builders |
| C6 | `OutQueue`, `LaneIo`, `LanePhase` |
| C7 | `chat_messages`, `chat_render` (chat template -> prompt) |
| C8 | `/v1/chat/completions` route and `Wire` selection |
| C9 | serve4 loop in the order above |
| C10 | `TCP_NODELAY` |
| C11 | `Pace.waited` / `deadline` / `schedule_plan` |
| C12 | `n`-wide chunk |
| C13 | mid-stream failure frames |

**Smallest patch that makes the model usable:** C1, C3, C4, C5, C7, C8, the flush half of C9, C10 — about
450 lines and one `setsockopt`.

## What that buys, measured against the current step

At 8192, a 50-token prompt: first token at about **0.79 s** (50 x 12.45 ms prefill plus one step), then
**83.67 ms a token**. Today the first *byte* arrives at **2.16 s**, because the whole body is written at
completion. Streaming is the difference between a chat client that feels broken and one that feels slow.

## Credits

- vLLM `serving_chat.py` and `AsyncLLMEngine` (Apache-2.0): the SSE envelope shape, the
  `chat.completion.chunk` delta layout, and the frontend/engine seam that this design copies as
  `lane_take`/`lane_step`.
- SGLang detokenizer (Apache-2.0): holding back the incomplete UTF-8 tail rather than emitting replacement
  characters.
- llama.cpp `server` (MIT): the polled-accept single loop and the "send the head, then chunk the body" shape,
  which is what a blocking-fd server can actually do.
- Atlas (AGPL) was not read and contributes nothing here.
