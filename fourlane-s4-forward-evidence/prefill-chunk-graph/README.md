# prefill-chunk-graph — what a captured prefill chunk would have to pay (8.65)

CPU-only probe (port 8011 was serving, 25.7 GB used, so no GPU run was made).

## What was measured

`probe_launch_inventory.py` reads `prototype/glimmer_resident.blood` and counts the
GPU launches one batched eight-position prefill chunk (`forward_prefill`) issues,
from the current tree (after 8.64 moved the loop adapter onto the card):

- `layer_res8` costs **94 launches/layer** with `lora=false` (pass 0 + coda) and
  **127 launches/layer** with `lora=true` (the 16 core layers).
  The audit matches the source call by call: 32 `res_norm`, 16 `elem_add`, 8 `res_qk`,
  8 `res_copy`, 8 `res_gate`, 8 `elem_silu`, 5 `dev_matvec_into8` (one batched GEMM a
  projection), 8 `kv_put_dev`, 1 `kv_attend_dev8`, plus 9 LoRA launches (core only).
- 68 layer calls: 18 pass 0 + 16 core + 18 coda = **5,416 launches**.
- `forward_prefill`'s own: 8 token-row uploads + 8 embed norms + 16 snapshot copies +
  `loop_entry_l8` x1 + `loop_mixer_l8` x4 = **37 launches**.
- head: 25 launches for all eight positions, 4 for the last only.

**Total: 5,478 launches (head_all) or 5,457 (head_last) per chunk.**

## The price (stored measurements, no new GPU run)

- Batched chunk at 262144: **166.25655 ms** (`prefill-262k-phases-current.log`).
  That is **30.5 us of GPU work per launch** -- more than decode's 25.1 us/launch
  (43 ms / 1,711 launches, 8.56), where a replayed graph measured **0.996x**.
- Submission at the launch-count study's 1.603 us/launch
  (`elementwise-launch-cost.log`): **8.78 ms = 5.3%** of the batched chunk
  (10.3% of the 85.2 ms four-lane chunk).
- GPU busy in the stored nsys export of the prefill run (96,954 kernels over 2.316 s,
  pre-8.25 code, busy 94.68%): **idle 5.32%**, i.e. an upper bound of ~8.8 ms on
  anything a graph could recover. 111,283 runtime API calls, 3,804 sync events:
  the syncs are the host adapter 8.64 just removed.

Read: prefill's launches are longer than decode's, so the graph's own mechanism does
not get better -- but the 5.3% idle ceiling equals the 5.3% submission share, so a
graph is a *negative-by-construction* whose exact size still deserves the GPU probe.
It is not built: three capture prerequisites are still open in this tree.

## What still blocks capture (source audit)

- `kv_put_dev` / `kv_attend_dev8` take the position and span as launch arguments
  (`kv_attn_batch_m` has no `_pos` form; the l4 forms gained one in 8.55).
- `kv_span_groups(pos+1)` chooses the group count from the span, so the count is not
  constant across a chunk's eight positions at every depth.
- The rope tables (16 uploads/chunk) are host-built and position-indexed, and
  `bi_copy_h2d` syncs (capture-illegal); a captured chunk needs device-side rope.
- The token-row uploads (8/chunk) and the head's downloads stay eager, as in the
  decode replay (8.56): the prologue and head are outside the region.

Confirmed absent in the tree: `grep -n "batch_m_pos\|kv_put_l8\|kv_attn_b8"` matches
nothing; `kv_attn_batch_f/m` carry `npos` and `groups` as arguments.

## The probe's verdict, in one line

A prefill-chunk graph is expected to be a negative (per-launch GPU work 30.5 us vs
decode's 25.1 where the graph bought 0.996x), the ceiling is a measured 5.3% idle,
and the dynamic-position prerequisite for the single-lane/batch-8 KV forms is not
built. The GPU probe (`zz_graph_prefill.blood`) is specified below but not run here.

## GPU probe spec (for the next GPU window)

1. `zz_graph_prefill.blood`: warm `forward_prefill` once at 262144; time 10 eager
   chunks (`record=false`, head last); build the dynamic-pos KV forms; capture one
   chunk into a graph (prologue/head eager); replay 10 times; assert the replayed
   logits are bit-identical to eager (max_abs_diff 0.0), then print eager vs replay
   chunk ms. Gate on: parity 0.0, and `replay < eager - 1 ms`.
2. Prerequisite work before that gate: `kv_put_b8_pos` (a device-table position for
   the single-lane put) and `kv_attn_batch_m_pos`, a device-table `npos`/`groups`
   for the 8-position attention, plus a device-side rope table.
3. Commands: `BLOOD_PACK=... blood test zz_graph_prefill.blood --release --show-output`,
   then `zz_s6_prefill_parity`, `zz_s6_prefill_batch`, `zz_s5_262k`, the full 39 suite,
   `blood build blood_inference.main --release`.
