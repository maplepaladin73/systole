# D2 — GPU draft: porting the DFlash-2 drafter to systole kernels

Status: design brief, implementation-ready; no code in this file. Branch `d2/dflash-rebase`.
Scope: the target model is unchanged. The port replaces the *host* DFlash-2 drafter of
`prototype/glimmer_dflash.blood` (flag-gated by `BLOOD_SPEC_DRAFT`, default OFF) with a
card-resident block drafter (25 GPU kernels' worth of work, ~14 new exports), fed by residual
taps captured inside the three target forward schedules.

The oracle is basalt (the reference engine the pack's drafter was written for). Citations of the
form `basalt: src/...:line` are file:line in that checkout, repo-relative. Systole citations are
repo-relative paths with line numbers. All arithmetic below is in the systole naming: E = EMBED =
6656, H = HEAD_DIM = 128, nq = 32, nkv = 8, QD = 4096, KD = 1024, FF = 19968, B = DFLASH_BLOCK
= 16, cells = ring cells, V = VOCAB = 202048, Vpad = VOCAB_ROWS = 202112.

Conventions used in the equations: `norm_w(x, w, eps) = x * rsqrt(mean(x^2) + eps) * w` (the RMS
norm *with* a plain weight `w`; all drafter norms are plain, see §2); `[a:b]` is half-open.

---

## 1. Oracle semantics

The oracle is the DFlash-2 block drafter as basalt runs it. Weight list and geometry come from the
pack meta (`basalt: src/models/museglimmer/pack.cpp:108-132`) and are loaded in
`basalt: src/models/museglimmer/drafter_load.cpp:68-98`.

### 1.1 Taps (target residuals → context features)

Five taps, after target layers `kTapLayers = {1, 13, 25, 37, 49}`
(`basalt: include/basalt/models/museglimmer/model.hpp:41-42`). A tap fires on the *final* visit of
its layer only (the looped core visits layers twice):
`basalt: src/models/museglimmer/session_forward.cpp:334-337` (`if (kTapLayers[j] != l || !v.final)
continue`) and `basalt: src/models/museglimmer/prompt.cpp:396, 518`.

For a window or chunk of `n` rows whose residual after layer `kTapLayers[j]` is `X_j ∈ R^{n×E}`:

1. pack `a_j = X_j` to bf16 and `t_j = W^fc_j a_j` (NVFP4 `[E][E]`, f32 accumulate);
2. `d = t_0 + Σ_{j=1..4} t_j` (tap 0 writes the accumulator, later taps add: `basalt:
   src/models/museglimmer/drafter.cpp:16-25`);
3. `c = norm_w(d, hidden_norm, eps)` (`wg::norm_pack`, `basalt: .../drafter.cpp:32`);
4. commit `c` to the five drafter rings (§1.2).

The taps are *not* stored in the residual stream; they are a side read. `finish_taps`/
`saved_tap` (`basalt: .../drafter.cpp:49-58, 86-91`) exist only for the two-card split and are not
ported.

### 1.2 Ring commit (context rows → k/v in each layer's ring)

Each drafter layer `l` owns a k ring and a v ring `[cells][nkv][H]` in fp16, `cells = window +
64 = 2112` (`basalt: include/basalt/models/museglimmer/drafter.hpp:51-54`; 64 is `kBatchRows`, the
largest batch a committed chunk may carry).

For `n` rows at positions `pos0 .. pos0+n-1` (`cpos` rows of the context feature `c` from §1.1):

```
for l in 0..5:
    K = W_k[l] c        # [n][KD];  V = W_v[l] c   # [n][KD]
    for row r in 0..n-1:
        K[r] = rope(k_norm_l(K[r]), pos0 + r)      # k_norm [H] per head, rope NeoX, plain positions
        cell = (pos0 + r) % cells
        ring_k[l][cell] = f16(K[r]); ring_v[l][cell] = f16(V[r])   # v not normed, not rotated
note_commit(ds, pos0, n)
```

`basalt: src/models/museglimmer/drafter.cpp:28-34` (commit_rows), `basalt:
src/models/museglimmer/batch_draft.cpp:154-179` (batch_commit), `basalt: src/models/museglimmer/prompt.cpp`'s
`PromptPath::draft_commit` (`basalt: .../drafter.cpp:93-119`). `note_commit` is
`basalt: .../drafter.hpp:210-213`:

```
if (pos == 0 || pos > end || pos < from) from = pos
end = pos + n
```

`from` is the lowest committed position the ring still holds; `end` the one past the last. A jump
past `end`, a rewind below `from`, or position 0 resets `from` (stale cells are then out of guard).
`draft_reset(pos)` sets `from = end = pos` (`basalt: .../drafter.cpp:128-131`).

Commit happens after *every* target forward that produced rows: decode windows
(`basalt: src/models/museglimmer/session_decode.cpp:22, 117`), prompt chunks
(`basalt: src/models/museglimmer/session_prompt.cpp:42, 59, 65`), and the batched pass
(`basalt: .../session_decode.cpp:169`). Rejected draft positions are not rolled back; their rows
are real target rows and stay committed until overwritten (cells wrap at 2112).

### 1.3 Block forward

One block = `B = 16` rows at positions `pos0 .. pos0+15`: the anchor token at `pos0`, then
`B-1 = 15` mask tokens `mask_id = 201818` (`basalt: .../batch_draft.cpp:80-88`; the scaffolds's
`DFLASH_MASK`). Tokens are embedded with the model's `tok_embd` *plain* — no embedding norm, no
`* sqrt(E)` — `basalt: .../batch_draft.cpp:100` (`embed_tokens(..., false)`). Then five layers
(`block_layers`, `basalt: include/basalt/spec/dflash2_block.hpp:111-197`). Per layer `l`:

```
# ---- attention sublayer ------------------------------------------------
xn  = norm_w(x, attn_norm_l, eps)                            # f32 [B][H]
dyn = W_convA[l] xn                                          # bf16 GEMM [B][1664]; 4 slices of 416
qkv = W_{q,k,v}[l] conv2(xn, dyn, base_a_l)[0..832]          # [B][QD], [B][KD], [B][KD]
q,k,v = attn_qk_prepare(qkv, pos0)                           # per head: q_norm / k_norm, then rope
                                                             # q -> [B][nq][H];  k,v -> ring at (pos0+t)%cells
a = gqa_window_attn(q, ring_k[l], ring_v[l], pos0, B)        # non-causal sliding window, GQA 4:1
o = W_o[l] a                                                 # [B][E]
x = x + conv2(o, dyn, base_a_l)[2*416..832]                  # post-conv add (base_a[2E..4E])

# ---- FFN sublayer ------------------------------------------------------
xn  = norm_w(x, ffn_norm_l, eps)
dyn = W_convF[l] xn                                          # [B][1664], flat (4 slices)
h   = swiglu(W_gate conv2(xn, dyn, base_f_l)[0:2*416],
             W_up   conv2(...))                              # [B][FF]
o   = W_down[l] h                                            # [B][E]
x   = x + conv2(o, dyn, base_f_l)[2*416:4*416]
```

Details:

- **Two-tap grouped dynamic conv** `dyn_conv2` (`basalt: include/basalt/kernels/dense_ops.hpp:124-130`,
  kernel `basalt: src/kernels/cuda/dense_ops_attn_prep.cuh:181-200`): for rows `t` of a block
  (group `g = c/16`, 416 groups, `dyn` row stride 1664), with `seg_first` the segment's first row:

  ```
  out[t][c] = (base[0][c] + dyn[t][0*416 + g]) * x[t][c]
            + (t > seg_first ? (base[1][c] + dyn[t][1*416 + g]) * x[t-1][c] : 0)
  ```

  `base` per conv is `[2][E]`. The projection `W_convA` yields four 416-wide slices in one row:
  `[pre tap0 | pre tap1 | post tap0 | post tap1]`, and `base_a` is `[4E]` in the same order —
  pre-conv uses slices 0-1 and `base_a[0:2E]`, post-conv slices 2-3 and `base_a[2E:4E]`
  (`basalt: include/basalt/spec/dflash2_block.hpp:138-146, 172-179`; `dyn_conv2_add` is the
  `x += conv2(...)` form).
- **QK norm and rope** (`attn_qk_prepare`, `basalt: include/basalt/kernels/dense_ops.hpp:47-53`):
  each q head and k head is RMS-normed with `q_norm_l` / `k_norm_l` (`[H]`, plain weight) at
  `eps`, then rotated NeoX-style (pairs `i` and `i + 64`) at position `pos0 + t`, base
  `rope_base = 500000` (`dflash.rope.freq_base`; plain positions, no m-RoPE). `v` is neither
  normed nor rotated. `q` is not pre-scaled; the attention applies `1/sqrt(H) = 1/sqrt(128)`.
- **Attention** (`gqa_window_attn` with `block=false`, `basalt: include/basalt/kernels/gqa_attn.hpp:117-125`;
  the drafter's call `basalt: include/basalt/spec/dflash2_block.hpp:147-167`): row `t` at position
  `p = pos0 + t` attends positions `q ∈ [ max(min_pos, p - window + 1), pos0 + B )`, *not* causal
  (the block's own rows above `t` are attendable too: `hi = pos0 + B`). `window = 2048`.
  `min_pos = clamp(ds.from, 0, pos0)`. Cell = `q % cells`. GQA: query head `h` reads kv head
  `h / 4`. Softmax in f32 over the fp16 k/v cache; output `[B][nq][H]` f32.
- **Final norm + head**: after the five layers, `hn = norm_w(x, norm, eps)` (the pack's
  `dflash.norm.weight`) and `logits = W_out hn` with the *target model's* head `G_OUTPUT`
  (`[Vpad][E]` NVFP4), **plain rows** — before the model's `OUT_MULT` and `LOGIT_CAP`
  (`basalt: .../batch_draft.cpp:114-120`; `basalt: .../dflash2_block.hpp:205-224`). The block
  is a mask drafter: row `t` (`t >= 1`, a mask token at position `pos0 + t`) predicts the token
  **at** position `pos0 + t`; the oracle's head rows are the block's `d.x + E` (rows 1..B-1) and
  its verify window puts the anchor at `pos` and `draft[0]` at `pos + 1`. The lane therefore
  anchors the block at `first` (its stored-logits token) at `pos0 = slots.pos`: `draft[0] =
  first` and head row `t` gives `draft[t]` for `t = 1..15` (the scaffold previously walked head
  rows 0..14 with the anchor at the previous token, which shifted every draft one position; fixed).
- The drafter has no embedding table and no head of its own.

### 1.4 Selector walk (candidate scoring)

Head rows `1 .. n` with `n = min(max_k - 1, B - 1)` (the block offers up to `B-1` drafts,
positions `pos0+1 .. pos0+B-1`; row 0 is the anchor itself and is skipped):

1. `row_logprobs` over each row's head logits (`V = 202048`, chunked):
   `lse = logsumexp_v(logits[t][v])`, `lp[t][v] = logits[t][v] - lse`; keep the top-16
   `(id, lp)` per row (`basalt: include/basalt/kernels/logprobs.hpp:26-36`,
   `basalt: include/basalt/kernels/dense_ops.hpp:159-163`).
2. selector projection: `sel[t] = W_sel hn[t]` (bf16 `[rank=256][E]`, f32 h; one bf16 GEMM,
   `basalt: .../batch_draft.cpp:121-127`).
3. chain: `prev = anchor`; for `t = 0..n-1`, among the 16 candidates `cand` of row `t`:

   ```
   v = Σ_{r=0..255} round_f32( f32(pred[prev][r]) * sel[t][r] ) * f32(succ[cand][r])   # bf16 tables
   score = 1.0 * lp[t][cand] + 1.0 * v                     # candidate_score; us=cs=1
   pick = argmax score  (temperature <= 0) or softmax draw at temperature
   conf[t] = softmax(score)[pick] at T=1                   # recorded share
   prev = pick
   ```

   (`basalt: src/kernels/cuda/dense_ops_candidates.cuh:20-47`; `candidate_path`,
   `basalt: include/basalt/kernels/dense_ops.hpp:152-163`). `pred`/`succ` are bf16
   `[V][256]`; only the 16 candidate rows (plus `pred[prev]`) are read per step.
4. outputs: `ids[0..n-1]`, `conf[0..n-1]`; the caller prepends its own `draft[0]` (the lane's
   stored-logits token), so the full draft is `draft[0]` + `ids[0..n-1]` (`basalt:
   .../drafter.cpp:140-167`).

`candidate_path` may use `SelectorRows` shortlists or a `pairs` precompute; neither is required
for the port (the tables are read on the card).

---

## 2. Scaffold vs oracle delta

Current host implementation: `prototype/glimmer_dflash.blood` (1286 lines), wired in
`prototype/glimmer_lanes.blood` behind `BLOOD_SPEC_DRAFT` (`spec_draft_on()`,
`prototype/glimmer_timing.blood:596-597`; call sites `glimmer_lanes.blood:834, 1450, 1957`).

| # | Aspect | Scaffold now | Oracle | Action |
|---|---|---|---|---|
| 1 | Taps | One anchor row, taken from the anchor's *embedding* (`tap = xh[0..EMBED]`, `glimmer_dflash.blood:1046`) | Residual after layers 1, 13, 25, 37, 49 (`model.hpp:41-42`, `session_forward.cpp:334-337`) | Stage 1 |
| 2 | Tap projection | `dev_product64` over all 5 fc in one row, download + host f32 sum (`:1050-1062`) | bf16 pack + 5 GEMMs summed on card (tap 0 writes, rest add) | Stage 2 |
| 3 | Commit | Only the anchor feature, 1 row, once per propose, before the block (`:1063-1097`); no commit of target rows afterwards | Every row of every target forward (window/chunk/step), committed after the forward, `note_commit` tracks `from`/`end` | Stage 2 |
| 4 | Ring | Stage 1 host f32 ring (`DflashHostRing`, `Vec<f32>` `[5][2064][1024]`, k and v, per-cell `pos` tags, 84.6 MB/lane host, zero card) — kept only as the reference `dflash_propose`; the card `DflashRing` (fp16, 2112 cells, `from`/`end`) is the stage-2 path | Card fp16 `[5][2112][8][128]` k and v; 43.25 MB/lane; `cells = window + kBatchRows = 2112`; guards by `from`/`end`/`min_pos` | Stage 2 (done) |
| 5 | Attention bounds | Host loop, `ok = p != EMPTY && p + WINDOW > row_pos && p < row_pos + WINDOW` (`:790-870`) | `[max(min_pos, p - window + 1), pos0 + B)`, `min_pos = clamp(from, 0, pos0)`; ring `cap = 2112` | Stage 2/3 |
| 6 | Norms | Applies `centre(w) = 1 + w` to `attn_norm`, `ffn_norm` (`post_attention_norm`), `q_norm`, `k_norm`, `hidden_norm`, `final_norm` (`:550-556`, `:589-601`, `:625-628`) | All drafter norms loaded plain, no `+1` (`drafter_load.cpp:73-88`: `f32_of_bf16`; pack stats: `hidden_norm` mean +0.34, `norm` mean +0.50, `attn_norm` mean +0.03, `q_norm` mean +0.93) | **Fixed**: `centre` removed, plain as stored |
| 7 | QK norm | Host `rms` with `q_norm`/`k_norm` per head, then `rope_head` (`:1122-1143`) | `attn_qk_prepare`: weighted RMS (`q_norm`, `k_norm`) + NeoX rope, writes ring fp16 | Stage 3 |
| 8 | Blocks | Host pure-Blood `rms`, `conv_delta`, `dflash_conv`, `dflash_attend`, `sel_project`, `topk`, `sel_edge` (~3.8 s/propose on CPU; prompt/window smoke tests only accept 1 token/verify) | Per-layer GPU kernels | Stage 3/4 |
| 9 | Selector | Host f32 tables `[V][256]` (414 MB host), `sel_edge` over the full vocab per candidate (`:944-970`), O(topk·V·rank) | bf16 tables read on the card; candidate rows only (16/row); `candidate_path` walk | Stage 4 |
| 10 | Head | `dev_product64` over `G_OUTPUT` rows=16 in one call (`:1229-1232`); then host topk over Vpad | Head plain rows, `row_logprobs` over `V` (pad ignored), on-card top-16 + logsumexp | Stage 4 |
| 11 | Arithmetic | Host f32 activations; NVFP4 p64 for weights (f16 activation scratch) | bf16 activations on tensor cores (bf16 GEMM reads f32→bf16 rounded rows) | Accept parity target, not bitwise (see §5.6) |
| 12 | Conv | `conv_delta` transposed `c[m*rows+t]`; `dflash_conv` tap condition `t % 16 >= tap` (`:761-787`) | `dyn` row-major `[R][1664]`; tap condition `t > seg_first` (equal for 16-row blocks) | Keep layout row-major; `seg_first` for batched blocks |
| 13 | Ring rollback | None | None — `note_commit` keeps rejected-window rows; next commit overwrites | Match oracle |
| 14 | Timing budget | Host ring and host selector not in the card budget; `DFLASH_SCRATCH_BYTES = 734_003_200` and 4 GiB headroom rule (`:457-464`) | Ring + selector are card memory | Stage 2 budget arm |

---

## 3. Stage 1 — tap capture plumbing in Blood

Goal: every target forward that can precede a propose records the five tap residuals on the
card, ordered with the forward, with zero cost when the flag is off. No ring/commit in this
slice.

### 3.1 Where taps fire in the three looped schedules

Loop shape (`CORE_START = 18`, `CORE_END = 34`, `CORE_LEN = 16`, `LOOP_PASSES = 2`):
pass 0 runs `l = 0 .. pass0_end` (through the core, `kv0`, not final); the core loop runs
`l = 18 + i` (`i = 0..16`, `kv1`, final visit); the coda runs `l = 34 .. 51` (`kv0`). So:

- layer 1 and 13: pass 0 only (final there);
- layer 25: core loop only (`l = 18 + 7`), the final visit — a tap hooked in pass 0 would fire
  too early;
- layers 37 and 49: coda only.

The oracle fires a tap only on the final visit (`session_forward.cpp:334-337`), so the hook must
be placed at the loop body *for the pass that is final*: in the pass-0 loop after the layer call,
`if l == 1 || l == 13`; in the core loop after `layer_res*(..., l = CORE_START + i, ...)`,
`if l == 25`; in the coda loop, `if l == 37 || l == 49`. Each forward entry point has exactly
these three loops:

| Forward | pass 0 | core | coda | residual buffer |
|---|---|---|---|---|
| `forward_looped_res4` (`prototype/glimmer_resident.blood:1654`) | L1752 | L1819 | L1868 | `r0..r3.resid`, one row per lane |
| `forward_prefill` (8 positions) (`glimmer_resident.blood:2922`) | L3033 | L3127 | L3198 | `r0..r7.resid` (8 positions of one lane) |
| `forward_prefill64` (≤64 rows) (`prototype/glimmer_prefill64.blood:708`) | core/coda loops in the same shape | | | `r64.resid` rows `[0..rows)` |
| `forward_looped_res` / `forward_looped_res_l8` (single-lane / 8-lane steps) | `glimmer_resident.blood:3759, 3868, 3944` | | | per-token loop / 8 lanes |

`layer_res4`/`layer_res8`/`layer_res64` return after the layer's residual add, so a hook in the
loop reads the final residual directly (the same `x.x` the oracle taps at
`session_forward.cpp:336`).

### 3.2 Tap buffer and layout

One device scratch, not per-Res:

```
pub struct DraftTaps {
    live: bool,       // false when BLOOD_SPEC_DRAFT is off or the lane is not speculating
    rows: u64,        // rows captured this call (0 when nothing captured)
    cap: u64,         // rows the buffer holds: 64 (prefill64), 8 (prefill), 8 (l8), 4 (res4)
    buf: cuda.Buffer, // [5][cap][EMBED] f32, tap-major so each fc reads rows contiguous
}
```

Tap `j`'s rows are `buf + j * cap * EMBED * 4`, `[cap][EMBED]` f32: the same layout the fc GEMM
(`[E][E]` per tap, tokens = rows) wants. Sizes: per row 5 × 6656 × 4 = 133,120 B; `cap = 8`:
1,064,960 B (1.02 MiB); `cap = 16`: 2,129,920 B; `cap = 64`: 8,519,680 B (8.13 MiB); `cap = 4`
(res4): 532,480 B. Allocate once per server next to the other scratch; free with it.

Capture per hook = one stream-ordered D2D copy of `rows × EMBED × 4` bytes:

- `forward_prefill64`: `cuda.Gpu.copy(taps.slot(j), r64.resid, rows * EMBED * 4)` — rows
  `0..rows-1` correspond to positions `pos .. pos+rows-1` (the caller's `pos`).
- `forward_prefill`: 8 rows `r0..r7` → either 8 `cuda.Gpu.copy` calls into
  `taps.slot(j) + i*EMBED*4`, or one small kernel `dflash_tap_gather8(dst, s0..s7, n)` (1 launch
  instead of 8; 20 lines of CUDA; optional in this slice).
- `forward_looped_res4`: each lane `i` has one row → `taps.slot(j)` is `[4][E]` (lane-major in
  the row dimension): four copies from `r{i}.resid`.
- `forward_looped_res` / `_l8`: per-token loop / 8 lanes, same capt.

Cost: per tap layer a copy of `rows·E·4` B = 26.6 KB/row; per 8-row verify 5 × 8 × 26.6 KB =
1.06 MB (≈ 2 µs at 0.5 TB/s), stream-ordered, no host sync. `cuda.Gpu.copy` (shim `bi_copy`)
is the engine's existing primitive, no new kernel needed.

### 3.3 Flag gating (zero overhead when off)

Resolve `dflash_on = spec_draft_on()` once per call (the `glimmer_lanes.blood:598/1270/1777`
style), and pass `mut taps: DraftTaps` to each forward. When `!taps.live` the hooks are one
predictable branch per layer visit (`if taps.live && l == TAP_LAYER`) and nothing is allocated,
uploaded, copied or launched. Gate arm: the flag-off call graph and launch count must equal
main's — the source-scanning arm 4 (`zz_r2d_draft.blood`) is the model; extend it to assert no
`cuda.Gpu` call is added under a `taps.live` guard unless the guard is present, and compare a
captured launch list with the flag off/on (GPU gate below).

### 3.4 Signature changes and call sites

Add `mut taps: DraftTaps` (last-position, optional default `DraftTaps.empty()`) to:

- `forward_prefill` (`glimmer_resident.blood:2922`)
- `forward_prefill64` (`glimmer_prefill64.blood:708`)
- `forward_looped_res4` (`glimmer_resident.blood:1654`)
- `forward_looped_res` (`glimmer_resident.blood:3613`) and `forward_looped_res_l8` — the
  single-lane serve path (`prototype/glimmer_serve.blood:51, 62`) and the 8-lane step path

Call sites (create/own `DraftTaps` in the schedule, pass it to the forward):

- prompt chunks (`glimmer_lanes.blood:735, 744, 752`, `1370, 1379, 1385`, `1877, 1886, 1892`);
- verify (`884, 904`; `1492, 1509`; `1999, 2016`); `forward_prefill` for `W ≤ 8` and
  `forward_prefill64` for the wider chunk;
- steps: `1017` (res4), `1622, 1650, 1664` (l8 + 2×res4 halves), `2161, 2168, 2206, 2222,
  2235, 2251, 2268, 2280` (16-lane path);
- `glimmer_serve.blood:51, 62` (single-lane serve prompt + decode).

Per-call the schedule knows `(lane, pos0, rows)`; Stage 2 uses that to call the commit after the
forward. With `BLOOD_SPEC_FOLD=on` (merged on main, PR #112/#113; not in this branch's base) the
interleaved step is skipped for verify-ready lanes, so folded iterations commit only the verify
rows; non-folded lanes, prompt chunks and steps commit their rows as above. Nothing in the tap
contract depends on the fold.

### 3.5 Gates

CPU (pure, `zz` style):

- `DraftTaps.empty()` allocates nothing; `taps.live == false` under flag off; sizes and slot
  offsets fit `cap` at every `j`; `cap` values (4/8/16/64) cover every schedule's `rows`.
- source assertions: taps hooks appear only behind `taps.live`, flag-off code path unchanged.

GPU (on the serving host window, after the CPU gate):

- **g-tap**: run a 16-token prompt and a 4-row step with the hooks on; download
  `taps.slot(j)[0..rows]` for each `j` and compare against a reference forward that downloads
  `r.resid` at the five layers (test-only path), lane/row-exact, f32 bitwise. This pins the
  layer-25 final-visit rule: the pass-0 value must differ and the core value must match.
- **g-off**: with `BLOOD_SPEC_DRAFT` unset, a captured launch list (or nsys trace) of each of
  the five forwards shows no extra copy/kernel and no new allocation.
- **g-first-propose**: after a prompt chunk, `slot.park_tok/park_pos` and the row index of the
  tap that is the anchor (the lane's last accepted token, `pos + take - 1`) are consistent with
  the chunk's positions; after a step row, the step's row is in `taps` for the next propose.

---

## 4. Stage 2 — ring update

### 4.1 What the ring is (implemented)

Stage 1's host f32 ring (`DflashHostRing`, `glimmer_dflash.blood`, 2064 cells, per-cell `pos`
tags) is kept unchanged as the reference propose's ring; stage 2 adds the card ring that the
schedule commits into:

```
pub struct DflashRing {                  // one per lane, card memory
    live: bool,
    cells: u64,                          // 2112 = DFLASH_WINDOW + 64
    from: u64, end: u64,                 // note_commit state (no per-cell pos tags)
    k: cuda.Buffer,                      // [5][cells][8][128] fp16
    v: cuda.Buffer,                      // [5][cells][8][128] fp16
}
```

- `cells = window + kBatchRows = 2048 + 64 = 2112`. The oracle's rule
  (`drafter.hpp:51`, `draft_ring_cells`): the ring must hold `window` context rows *and* the
  rows a commit of up to 64 rows or a block of 16 writes without overwriting context the block
  still reads. With 2064 (window + 16) a block's own 16 rows overwrite positions
  `E - W - 1 .. E - W + 14` that the same block's window `[E - W + 1, ..)` still needs
  (E = position past the last committed row). 2112 is the minimum that is safe at 64-row chunk
  commits.
- fp16, as the oracle (`uint16_t*`), k and v, `[cells][8][128]` per layer, cell index
  `p % cells`; V is copied without norm/rope. One lane: two buffers of
  `5 · 2112 · 8 · 128 · 2 = 21,626,880 B` each = `43,253,760 B` (41.25 MiB) for the k+v pair
  (`dflash_ring_bytes()`); 4 lanes `173,015,040 B` (165 MiB); 8 lanes `346,030,080 B`; 16 lanes
  `692,060,160 B`. (Stage 1 host f32 ring: 4 lanes 338.5 MB host, zero card.)
- `from`/`end` replace the cell tags: `dflash_note_commit(from, end, pos, n) -> (from, end)` is
  pure and exactly the oracle's `note_commit` (`drafter.hpp:210-213`): if `pos == 0`, `pos > end`
  (a gap/fresh sequence) or `pos < from` (a rewind), `from = pos`; then `end = pos + n`. The
  attention floor is `dflash_min_pos(from, pos0) = clamp(from, 0, pos0)` (a u64 min). `ring.pos`
  is dropped (saves `5·2064·8 B` per lane and the per-cell checks).
- The ring is allocated lazily on a lane's first commit under the flag (`dflash_commit_lane`,
  `glimmer_dflash.blood`) and freed when the lane's slot retires (`dflash_ring_free` in
  `glimmer_serve4.blood`; a no-op on the empty ring, which is `dflash_ring_empty()`'s default on
  every `Slot`). With the flag off nothing allocates or launches: every schedule call site is
  inside `if dflash_on` / `if dflash_on && width <= CHUNK64`, and the helpers start with
  `if taps.live && ...`.
- One stream order: `target forward → tap copies (Stage 1) → commit kernels → propose`.
  Commit runs after every forward (prompt chunk, verify window, step rows), before any propose
  that reads those rows; rejected positions are not rolled back (oracle behaviour). The schedule
  call sites are `dflash_chunk_commit` and `dflash_step_commit` in `glimmer_lanes.blood` (the
  chunk helper uses `pos0 + rows - take` for the suffix-captured rows; the step helper uses
  `slots[li].pos` for the lane's row and skips parked/empty lanes).

### 4.2 Commit kernels (Stage 2 slice)

For a forward's `n` rows at `pos0` (`n ≤ 64`, schedule knows `(lane, pos0, n)`), on the card:

1. `fc_sum`: for tap `j = 0..4`, `t_j = W^fc_j · pack(X_j)` with `W^fc_j` NVFP4 `[E][E]`;
   `d = t_0 + Σ t_j` f32 `[n][E]` — **reuse `gemm_nvfp4_p64`** (5 launches, tokens = n ≤ 64)
   plus `elem_add64` between (5 more) or one fused kernel (`dflash_fc_sum`, §5).
2. `hidden_norm`: `c = norm_w(d, hidden_norm, eps)` — **reuse `res_norm64`**
   (shim `bi_res_norm64`, `shim.c:18007`; plain weight pointer, eps bits) or a small new
   kernel if the 64-row entry cannot take a woff into a standalone norm buffer (verify).
3. per layer `l = 0..4`: `K = W_k[l] c`, `V = W_v[l] c` — **reuse `gemm_nvfp4_p64`** (5×2
   launches, tokens = n) — then **new `dflash_ring_put`** (one launch per layer): for each row
   `r` (pos `pos0 + r`): `k = rope(k_norm_l(K[r]), pos0+r)`, write `f16(k)` and `f16(V[r])` to
   `ring.k[l][cell]`, `ring.v[l][cell]`, `cell = (pos0+r) % cells`. Grid `(n, nkv=8)`, 128
   threads per block (one thread per head dim; warp/smem reduction over 128), 2 heads' work
   (k and v) per block; smem 128 f32 (512 B) for the reduction; regs ~20.
   `note_commit(ring, pos0, n)` is host scalar work in the schedule.
4. 4-lane / 8-lane steps: the four (or eight) lanes share the weight read. Either
   `gemm_nvfp4_w4a16` / `w8a16` with the lanes' tap rows as the x/y pointer sets (one launch
   per k and v per layer, all lanes) or gather rows into `[4 or 8][E]` and one `p64` (tokens =
   4/8); then `dflash_ring_put` per lane (rows carry distinct lane ring bases and positions).
   Weight read for a commit = 5 layers × 2 × 1024×6656×9/16 B = 38.3 MB, ~0.06 ms.

As implemented, the commit path is exactly steps 1-3 above and is shared by every schedule
site: `dflash_commit` (`glimmer_dflash.blood`) runs per tap `j` `dev_product64` (the fc GEMM)
+ `elem_add64` into `r.m`, `res_norm64(r.normed, r.m, w.card_norms, 0, EMBED, n, eps)` for the
context feature `c`, then per layer `l` two `dev_product64`s (K into `r.attn`, V into `r.q`)
and one `cuda.Gpu.dflash_ring_put` launch, then `dflash_note_commit` on the host. The card norms
(`hidden_norm`, `k_norm[0..5]`) are uploaded lazily once (`dflash_norms_card`) from the same
host array the oracle uses (`dflash_commit_host`, pure-Blood f32 path `dflash_host_product` +
`rms` + hand-rolled RoPE), so the gate compares only the kernel's arithmetic and the fp16 store.
Not fused yet (a `dflash_fc_sum` kernel is Stage 6 work); the 5 fc + 10 kv products reuse
`gemm_nvfp4_p64`/`dev_product64` as planned.

Budget update (Stage 2 gate, `zz_r2d_draft.blood` arm 3 and `zz_r2d_ring.blood` CPU arm 3):
`dflash_budget_ok(card, main_nvfp4, kv_pair_lane, lanes, comfy, taps_cap)` /
`dflash_headroom(...)` now charge the rings (`dflash_ring_bytes() * lanes`) and the tap scratch
(`draft_taps_bytes(taps_cap)`) explicitly beside `dflash_nvfp4_bytes()` and
`DFLASH_SCRATCH_BYTES`. Numbers on the 32 GiB budget model, 4 lanes: main 15,668,011,008 B + 4 KV
pairs 4 × 1,338,605,568 B + dflash NVFP4 1,437,696,000 B + rings 173,015,040 B + taps 8,519,680 B
(cap 64) + `DFLASH_SCRATCH_BYTES` 734,003,200 B + comfy 1,395,864,372 B = 24,771,531,572 B,
headroom **9,588,206,796 B** (≥ 4 GiB). The cap-2048 alternative (272,629,760 B taps) leaves
9,324,096,716 B, i.e. costs 264,110,080 B more — still ≥ 4 GiB on paper, but see §7 #14 for the
live-VRAM reading that decides against it. At 16 lanes the rule already fails before D2: the
extra 16 KV pairs dominate, and D2 adds 692,060,160 B of rings + 8,519,680 B of taps on top
(the arm asserts `!dflash_budget_ok(..., 16, ...)` and headroom 0). The GPU arm repeats the
check against the driver's own total (33,670,758,400 B) and gets 8,899,226,828 B of headroom
at 4 lanes.

### 4.3 Gates

`prototype/zz_r2d_ring.blood` (CPU arms run anywhere; GPU arms under a card window with the
pack):

- **r2d ring cpu 1** — `dflash_note_commit` truth table: pos 0 (from 0), pos == end (grow only),
  pos inside `[from, end]` (rewrite, from stays), a gap / jump past end (from = pos), wrap
  (end 2160 > 2112 cells), rewind below from (from = pos), and `dflash_min_pos` clamps
  (`from > pos0` → `pos0`, else `from`).
- **r2d ring cpu 2** — ring arithmetic: cells 2112 = window 2048 + 64, cell 4096 B, layer
  8,650,752 B, lane 43,253,760 B, k/v buffer 21,626,880 B, layer-major/cell/head/dim offsets,
  wrap at exactly 2112 and that every 64-row block at any pos fits, taps cap 64 = 8,519,680 B,
  `draft_taps_take`.
- **r2d ring cpu 3** — budget (above): 4-lane pass with rings + cap-64 taps and headroom
  printed; cap-2048 alternative headroom; 16-lane fail; a deliberately over-full card fails.
- **r2d ring cpu 4** — source-level flag-off assertion: one commit path, `dflash_ring_new()`
  only in its definition + `dflash_commit_lane`, the schedule never names
  `dflash_commit`/`dflash_ring_new`/`dflash_ring_put`, the `if dflash_on {` (21) and
  `if dflash_on && width <= CHUNK64` (3) counts, 9 chunk + 12 step commit call sites, and the
  suffix-capture lines of `draft_taps_capture_rows`.
- **r2d ring g-ring** (GPU) — `dflash_commit` on synthetic taps: a 16-row chunk at pos 0, a
  64-row chunk at pos 64, a step row at pos 128, a 64-row chunk at pos 2032, a real wrap chunk
  at pos 2096 (cells 2096..2111 and 0..47), then a jump (4096) and a rewind (100); after each,
  download the ring cells' fp16 k and v and compare against `dflash_commit_host` of §1.2.
  Tolerance (stated): the p64 GEMMs round their f32 activations to f16 and the store rounds
  to fp16, so the difference from the f32 oracle is rounding only; the gate asserts relative
  (L2) error ≤ 1% of the oracle norm and max abs diff ≤ 0.05 per k and v, and reports the
  bit-exact fraction. Measured over 209 rows × 5 layers: k `rel_rms` 3.0e-4, max abs 0.0058
  (55% bits exact); v `rel_rms` 2.9e-4, max abs 0.0173 (56% bits exact). Also checks
  `from`/`end` after each commit (0→16, 64→128, 64→129, 2032→2096, 2032→2160, 4096→4112,
  100→116).
- **r2d ring g-attn-context** (GPU) — a real 16-row prompt chunk's taps captured by
  `forward_prefill64` (full main group on card + `dev_load_dflash`, golden loop weights) →
  `dflash_commit` → ring k/v vs `dflash_commit_host` on the downloaded taps, `from/end` 0→16.
  Measured: k `rel_rms` 2.6e-4, max abs 0.0051 (64% bits exact); v `rel_rms` 2.9e-4, max abs
  0.0166 (56% bits exact). (Full attention-over-the-ring parity belongs to Stage 3's propose
  gate; this arm pins the context-feature → ring path on live taps.)
- **r2d ring g-budget** (GPU) — allocates four `dflash_ring_new()` rings on the card (checks
  live/cells/from/end/k/v sizes, the live free-memory delta and prints it), frees them, and
  runs `dflash_budget_ok`/`dflash_headroom` against the card's own reported total at 4 lanes
  (pass, headroom ≥ 4 GiB printed) and 16 lanes (fail). On the 5090 the driver reports
  33,670,758,400 B total (31.36 GiB, less than the 32 GiB = 34,359,738,368 B the budget arm's
  round number assumes): the 4-lane headroom there is 8,899,226,828 B, still ≥ 4 GiB; live
  free memory printed before/after the four rings was 25,094,651,904 B → 24,880,742,400 B.

Commands: `blood test zz_r2d_ring.blood --release -k "r2d ring cpu"` on CPU;
`blood test zz_r2d_ring.blood --release --show-output -k "r2d ring"` in a GPU window with the
serving host's seat stopped and the pack set. Stage 1's `zz_r2d_taps` CPU arms, `zz_r2d_draft`
arms and `zz_s34_spec` CPU arms stay green.

## 5. Stage 3 — GPU kernel inventory

### 5.1 Existing exports reused

All exports are in `prototype/vendor/cuda/shim.c`; bindings are `extern fn` declarations plus
`Gpu` wrappers in `prototype/vendor/cuda/cuda.blood`. Kernel source is one string literal
`BI_KERNEL_SRC` (`shim.c:676`), compiled once by NVRTC as a single translation unit
(`shim.c:11375-11393`); each kernel is resolved with `cu_fn(&fn, mod, "name")`
(e.g. `shim.c:11635` for `gemm_nvfp4_p64`) and launched through `launch(g_kernel_x, grid,
1, 1, block, 1, 1, smem, stream, args, 0)` (e.g. `shim.c:15155`). A new kernel is: source in
`BI_KERNEL_SRC`, a `static void * g_kernel_name`, `cu_fn` in the init block, a `bi_name(...)`
export that resolves `resolve()` handles and size-checks, a `fn` declaration and a wrapper in
`cuda.blood`, then the Blood call. Keep argument lists short — a 16-arg w8a16 launch failed
with `CUDA_ERROR_INVALID_VALUE` (`shim.c:15470-15474`); pass pointers and a small options
block rather than more than ~13 scalars.

| Export | Shape / limit | Reuse for |
|---|---|---|
| `bi_gemm_nvfp4_p64` (`shim.c:15038`) | NVFP4 `[rows][cols]` weights, f32 x `[tokens][cols]` → f32 y `[tokens][rows]`, **tokens 1..64** (`shim.c:15042-15045`), f16 activation scratch, auto split-K | every NVFP4 product: 5 fc, k/v commit (tokens = n), block q/k/v/o, gate/up/down, head (tokens = 16); one weight read per call |
| `bi_gemm_nvfp4_w4a16` (`shim.c:15366`) | 4 single-row x/y pointer sets, NVFP4 weights, one weight read | 4-lane step commits (k, v) if lanes are batched; needs contiguous per-lane rows |
| `bi_gemm_nvfp4_k4` (`shim.c:14895`) / `w8a16` (`shim.c:15495`) | 4/8 activations one read, M=16 MMA | 4/8-lane commit alternative |
| `bi_gemm_nvfp4_m` / `_tma` (`shim.c:14608, 14766`) | 8 separate activations | not needed by the drafter (rows are batched in one x tensor) |
| `bi_gemm_nvfp4_a4` (`shim.c:15218`) | fp4 activations, cols % 128, tokens unbounded | not for draft: activations are f32/bf16, tokens ≤ 64 |
| `bi_res_norm64` (`shim.c:18007`) | f32 rows, weight, woff, n, rows, eps | `hidden_norm`, pre-attn/pre-FFN norms, final norm |
| `bi_elem_add64` (`shim.c:18044`), `bi_elem_silu64` | f32 rows | fc sum adds; swiglu (`elem_silu(s, gate, up, FF, rows)`) |
| `bi_res_qk64` (`shim.c:18159`) | q/k norm + rope for the model (no norm-weight pointer: model norms folded) | **not** the draft q/k norm (weights are plain, cannot fold into NVFP4 quantised weights without changing values); use new `dflash_qk_prepare` |
| `bi_kv_put_b64` (`shim.c:18322`) | writes rows into the *model* cache (`[cells][2][256]`-class formats) | not the draft ring (8×128 fp16 cells = 2048 B/cell); new `dflash_ring_put` |
| `bi_kv_attn_batch_h32` (`shim.c:13397`) | model attention: 32 q / 2 kv, hd 256, causal, fp4/int16 cache | not the drafter (8 kv heads, hd 128, non-causal window, fp16) — as the scaffold's header says (`glimmer_dflash.blood:42-45`) |
| `bi_embd_dequant` (`shim.c:15951`), `embd_gpu_rows` (`glimmer_prefill64.blood:634`) | embedding rows on card | the block's 16 token embeddings (plain `tok_embd`) |
| `bi_res_norm` / `bi_elem_add` / `bi_copy` | f32/scalar/vector | small pieces; `cuda.Gpu.copy` = `bi_copy` for the Stage-1 tap captures |

### 5.2 New kernels (Stage 3-4)

Grid/block/smem/regs are estimates for sm_120a; no kernel exists yet. All are NVRTC kernels in
`BI_KERNEL_SRC`.

| Kernel (export) | Math | Shapes | Grid × block | smem / regs | Gate |
|---|---|---|---|---|---|
| `dflash_fc_sum` (`bi_dflash_fc_sum`) — optional, else 5 p64 + 5 add | `d[r][c] = Σ_j (W^fc_j x_j[r])[c]` | x `[5][n][E]` f32, W NVFP4 `[5][E][E]`, out `[n][E]` f32, n ≤ 64 | `(E/64, splitK)` blocks × 256 thr; or n rows × E/64 | weight tile 64×64 bf16 ×2 = 16 KB; ~64 regs | g-fc vs 5 p64 |
| `dflash_ring_put` (`bi_dflash_ring_put`) | row `r`: `k = rope(norm_w(K[r], k_norm_l), pos0+r)`, store f16 k, f16 v at `cell=(pos0+r)%cells` | K,V `[n][8][128]` f32, ring k/v `[5][cells][8][128]` u16, positions scalar or `[n]`, n ≤ 64 | `(n, 8)` blocks × 128 thr (one head per block; one thread per dim) | 512 B reduction; ~20 regs | g-ring |
| `dflash_bf16_gemm` (`bi_dflash_bf16_gemm`) | `y = W_bf16 x`, f32 accumulate | W bf16 `[N][K]`, K = E (or 6656), N = 1664 (conv) or 256 (selector), x `[n][K]` f32 → y `[n][N]` f32; n ≤ 64 | `(ceil(N/64), splitK)` × 256 thr, mma `m16n8k16` bf16 | 64×64 bf16 ×2 stages = 16 KB; ~80 regs | g-bf16 vs reference |
| `dflash_conv2` (`bi_dflash_conv2`) | `out[t][c] = (base0[c]+dyn[t][g]) x[t][c] + (t>seg0 ? (base1[c]+dyn[t][416+g]) x[t-1][c] : 0)`, g = c/16; mode 0 replace, 1 add | x,out `[n][E]` f32; dyn `[n][1664]` f32; base `[2][E]` f32; seg first row | `(ceil(E/256), n)` × 256 thr (1 channel/thread; or 4 channels/thr) | none (L1 only); ~24 regs | g-conv vs host |
| `dflash_qk_prepare` (`bi_dflash_qk_prepare`) | per head: weighted RMS (q_norm/k_norm [128], eps) then NeoX rope (theta 500000) at row pos; q → f32 `[n][32][128]`, k → f16 ring cell (with v) | q,k,v `[n][nq or nkv][128]` f32; cos/sin per row `[n][64]` f32 computed in kernel from pos; ring base; n ≤ 64 | `(n, nq+nkv)` blocks × 128 thr; q heads write f32, k heads write ring cell | 512 B; ~16 regs | g-qk vs host |
| `dflash_attn` (`bi_dflash_attn`) | non-causal sliding-window GQA: `q[32][128] f32 × k/v ring fp16 [cells][8][128]`, q range `[max(min_pos, p-2047), pos0+n)`, cell `q%cells`, scale `1/√128`, softmax f32, out f32 `[n][32][128]` | n ≤ 16, window 2048, cells 2112, nkv 8 | `(n, 8)` blocks × 128 thr (4 warps: one warp per q head of the GQA group; online softmax over ≤2112 positions) | q 4×128 f32 = 2 KB + k/v staging 2×256 B; ~48 regs | g-attn vs golden |
| `dflash_row_topk` (`bi_dflash_row_topk`) | per row: `lse = logsumexp_v(logits)` over `V = 202048`, top-16 by logit, `lp = logit - lse` | logits `[15][Vpad]` f32 (head rows), out ids `[15][16]` i32, lp `[15][16]` f32 (or kLogprobStride rows) | `(15)` blocks × 1024 thr (V/1024 = 198 elems per thread; block max/sum; smem top-16 merge) | 1-2 KB; ~24 regs | g-topk vs host topk |
| `dflash_selector_walk` (`bi_dflash_selector_walk`) | for t=0..n-1: `v = Σ_r round_f32(f32(pred[prev][r])·h[t][r])·f32(succ[cand][r])` over rank 256 for the 16 candidates; `score = lp + v`; argmax (T≤0) or softmax draw; `conf` = softmax share at T=1; `prev = pick` | lp `[15][16]`, ids `[15][16]`, h (sel hidden) `[15][256]` f32, pred/succ bf16 `[V][256]`, anchor id; out ids `[15]`, conf `[15]` | 1 block × 256 thr (warp per candidate dot; sequential rows) | pred row 512 B + 16×succ rows 8 KB in smem; ~32 regs | g-walk vs host chain |
| `dflash_tap_gather8` (`bi_dflash_tap_gather8`) — optional | 8 Res rows → `[8][E]` f32 | n = E | 8×ceil(E/256) blocks × 256 thr | none; ~12 regs | g-off launch count |

### 5.3 Per-propose sequence and shape notes

1. `fc_sum` (5×E×E NVFP4, n = rows ≤ 64) → `hidden_norm` (res_norm64).
2. commit: 5 layers × (`k` p64, `v` p64, `ring_put`).
3. per layer: `res_norm64` → `bf16_gemm` (conv_a, [1664][6656]) → `conv2` → p64 q/k/v
   (3 launches, tokens = 16) → `qk_prepare` (q and k+ring) → `attn` → p64 o → `conv2` add →
   `res_norm64` → `bf16_gemm` (conv_f) → `conv2` → p64 gate, p64 up → `elem_silu64` → p64 down
   → `conv2` add.
4. `res_norm64` (final) → p64 head (G_OUTPUT, rows = Vpad, tokens = 16) → `row_topk` →
   `bf16_gemm` (sel_hidden [256][6656], n=15) → `selector_walk`.
5. `note_commit` host scalars; `draft[0]` = `first` (the lane's stored-logits token), block
   `ids` fill the rest.

GEMM row limits to respect: `p64` tokens 1..64 (a 64-row prompt chunk commits in one call;
16-row block fits; 4/8-lane steps batch or use `w4a16`/`w8a16`), rows arbitrary (tile 128),
cols % 16. `bf16_gemm` N/K multiples of 16/64; n ≤ 64. `attn` n ≤ 16 (grid y); for a 64-row
commit the ring is written in chunks, the block is always 16.

Launch count: ~120 per propose (11 fc + 1 norm + 15 commit + 5×18 block + 5 tail); at ~3-4 µs
host-side per launch that is ~0.4-0.5 ms, inside the budget; fusion (FusedGlue: pre-conv into
product input, post-conv into residual add, `fc_sum` fused) is the Stage 6 lever, not needed
for the first parity.

### 5.4 Memory residency decision

| Item | Bytes | Where |
|---|---|---|
| dflash NVFP4 groups: 5 draft blocks (q,k,v,o + FFN gate/up/down ×5) 1,313,095,680 B + 5 fc 124,600,320 B | 1,437,696,000 (1.339 GiB) | card, uploaded once (`dev_load_dflash`, `glimmer_device.blood`) |
| `dflash.fc.<j>` ×5 (in the above) | 124,600,320 B (included) | card |
| bf16/f32 groups: conv projections `attn_conv`/`ffn_conv` ×10 222,044,160 B; `selector.hidden` 3,407,872 B; `selector.pred`+`succ` 206,897,152 B; norms 162,304 B; f32 scales 160 B | 432,511,488 raw (2× as host f32 ≈ 865 MB) | **host f32 in Stage 2** (`dflash_host_load`); card in Stage 4 (conv GEMM, selector tables 210.3 MB) |
| rings fp16, one lane `[5][2112][8][128]` k+v | 43,253,760 (41.25 MiB); 4 lanes 173,015,040 (165 MiB); 16 lanes 692,060,160 | card, lazily at a lane's first commit (`dflash_commit_lane`), freed at slot retirement |
| `DraftTaps` scratch, cap 64 suffix capture `[5][64][6656]` f32 | 8,519,680 (8.125 MiB) | card, once per schedule (Stage 1, threaded per call) |
| host f32 selector copies (scaffold) | ~414 MB | **drop** once the card tables exist (keep only for a CPU dev gate) |

Weights total `dflash_weights_bytes() = 1,870,207,648 B` (1.742 GiB): NVFP4 1,437,696,000 +
bf16 432,511,488 + f32 160. Stage 2's card budget (`dflash_budget_ok`, `dflash_headroom`)
charges the NVFP4 groups + rings + tap scratch; the 4-lane total is 24,771,531,572 B of
34,359,738,368 B → **9,588,206,796 B headroom** (≥ 4 GiB rule = 4,294,967,296 B; against the
driver-reported 33,670,758,400 B it is 8,899,226,828 B); the conv
bf16 (222,044,160 B) and selector tables (210.3 MB) go on card in Stage 4 and are not yet
charged, so the 4-lane headroom after Stage 4 is ~9.16 GB minus whatever stays host. The
`draft_taps` cap decision (§7 #14) keeps the scratch at 8,519,680 B instead of 272,629,760 B.

### 5.5 Cost budget

Per-propose weight reads (one read each because tokens = 16 in one p64 call):
block NVFP4 products + conv bf16 + fc − selector tables ≈ 1.66 GB; plus the target head
G_OUTPUT 202112×6656×9/16 = 756 MB; selector tables and `sel_hidden` read ≈ 3.4 MB (candidate
rows only, negligible) → **≈ 2.42 GB per propose** (the pack's 1.87 GB headline includes the
206.9 MB pred/succ which the walk does not stream). At 0.5-1.0 TB/s: 2.4-4.8 ms; at the
engine's measured ~0.65 TB/s (the p64 family's effective read rate) ≈ 3.7 ms; add ~0.5 ms
launch/host and ≤ 0.4 ms attention/conv/topk → **propose p ≈ 4.5-5.5 ms** on the 5090.
Target p ≤ 5 ms.

Window envelope with the merged fold (`BLOOD_SPEC_FOLD=on` on main, PR #112/#113; skip the
interleaved step, tokens per verify window = a = `spec_toks/spec_runs`, includes draft[0]):
per-lane rate `= a / (V + p + H)`, V = 21.5 ms (W=8 verify), H ≈ 2.5 ms
(`docs/DECODE-BREAKDOWN.md:215-243`). With p = 5 ms: a = 5 → 172 tok/s, a = 6 → 207,
a = 7 → 241, a = 8 → 276. So 200 tok/s at W=8 needs a ≥ 6/8 (75 % of verified rows — the
study's 75 % node acceptance at `--spec 16`, `docs/SPEC-DRAFT-STUDY.md` §0) and gives p ≤ 6 ms
at a = 6, p ≤ 11 ms at a = 7. These are per-lane; multi-lane aggregate multiplies by lanes at
the same p (weight reads shared? no — per propose; each lane's propose is its own read; Stage 6
can batch lanes' proposals when they draft in the same window). Launch budget: ≤ ~130 launches
per propose.

**Measured after the Stage 5/perf pass** (`zz_d2time.blood`, warm loop, 16-row block on a
config with a short ring window): propose **5.68 ms** (was 7.48 ms). Sub-stages: block 5 layers
4.24 ms = p64 products ~2.1 + attention 0.86 + conv bf16 0.34 (two calls) + conv2/norm/topk
~0.9; head product 1.15 ms; selector GEMM 0.033 ms; embed+norm 0.07; row_logprobs 0.047;
candidate walk + download 0.061. The two changes that got there: split-K on the bf16 conv and
selector GEMMs (the 26-block and 4-block grids were latency-bound: conv 0.19 -> 0.034 ms,
selector 0.235 -> 0.033 ms; `DFLASH_CONV_SPLIT=6`, `DFLASH_SEL_SPLIT=8`, the shim zeros y
before the split-K atomicAdd), and the full-window tap cap (section 7 #14).

### 5.6 Parity definition (gates)

Acceptance parity, not bitwise: the engine's NVFP4 GEMMs (p64: f16 activations, fp32
accumulate, split-K partial order) differ from basalt's bf16-activation window GEMMs; fp16 ring
stores differ from f32. Gate: greedy output token-identical to the non-spec arm at the two
prompts of `zz_r2d_draft.blood` g1/g2, acceptance `a` within 0.5 % of basalt's at `--spec 16`
(75 % node acceptance baseline), and per-row selector argmax agreement ≥ 99 % over a fixed
prompt. Any disagreement is triaged against §7 (norms, rope base, fc orientation).

---

## 6. Staged PR plan

Each slice: flag default OFF, CPU gate + GPU gate in its own `zz_d2_*.blood`, no change to the
flag-off call graph (arm-4-style source assertions), budget arm green, docs updated.
Merge criterion: gates pass on the serving host window; a slice that leaves code dormant still
needs its GPU gate.

| Slice | Content | Files touched | Flag | CPU gate | GPU gate | Merge criterion |
|---|---|---|---|---|---|---|
| **1. Taps** (recommended first) | `DraftTaps`; hooks in pass0/core/coda of the five forward entry points; `mu taps` parameter; call sites pass `taps.live = dflash_on` | `glimmer_resident.blood`, `glimmer_prefill64.blood`, `glimmer_lanes.blood`, `glimmer_serve.blood`, `glimmer_shapes.blood` (caps), new `zz_d2_taps.blood` | none (same `BLOOD_SPEC_DRAFT`; hooks gated by `taps.live`) | buffer sizes/offsets; flag-off source arm; layer-25 final-visit assert on the schedule | g-tap (5 layers × 16 rows, bitwise vs reference resid), g-off launch list | taps bitwise; flag-off unchanged; no budget change |
| **2. Ring + commit** | card fp16 ring 2112 cells + `from/end`; `dflash_ring_put`, `dflash_fc_sum` (or p64+add), hidden_norm via `res_norm64`; `note_commit` in schedules; budget arm adds ring | `glimmer_dflash.blood` (ring struct), new kernels in `vendor/cuda/shim.c`/`cuda.blood`, `glimmer_device.blood`, schedules, `zz_r2d_draft.blood` (budget) | flag on switches commit | §1.2 reference vectors; note_commit truth table; budget arithmetic | g-ring (commit + wrap + skipped-commit), g-budget | ring matches reference at fp16; `from/end` exact; 4-lane headroom ≥ 4 GiB |
| **3. Block kernels** | `dflash_bf16_gemm`, `dflash_conv2`, `dflash_qk_prepare`, `dflash_attn`, swiglu via `elem_silu64`, p64 products; block forward in Blood on card | shim/`cuda.blood`, `glimmer_dflash.blood` (new `dflash_block_gpu`), new `zz_d2_block.blood` | flag on | shape/offset asserts | per-kernel unit arms (bf16 gemm, conv2, qk norm+rope, attention vs host golden), 16-row block parity vs host scaffold | each kernel within gate tolerances; full block logits match host scaffold within 1e-3 rel |
| **4. Selector + head** | `dflash_row_topk`, `dflash_sel_hidden` (bf16 gemm), `dflash_selector_walk`; card pred/succ/sel_hidden; head p64 rows=16 | shim/`cuda.blood`, `glimmer_dflash.blood`, `glimmer_device.blood` (upload), budget | flag on | top-16/lse reference, walk truth table (incl. pad candidates, anchor not in candidates) | g-walk ids/conf vs host; head rows before OUT_MULT/LOGIT_CAP; candidate-row read count | ids equal; conf within 1e-5; no host f32 tables on the hot path |
| **5. Wire propose** | replace host `dflash_propose` body with the GPU path; three lane arms; drop host ring/selector in the flag-on path; `draft[0]` = `first` unchanged | `glimmer_dflash.blood`, `glimmer_lanes.blood` (`:834, 1450, 1957`), `zz_r2d_draft.blood` g1/g2 | flag on | source assertions (no host loops under flag-on) | g1 token-identical (flag off vs on with spec), g2 spec vs non-spec token-identical, acceptance log vs basalt; latency p50 | a within 0.5 % of basalt; p ≤ 5 ms; g1/g2 lossless |
| **6. Fusion + perf** | fuse `fc_sum`; FusedGlue-style pre/post conv; batch lanes' proposals; launch count ≤ 130; remove dead host scaffold code | shim/`cuda.blood`, `glimmer_dflash.blood` | flag on | launch-list arm | nsys trace, tok/s at W=8/W=16, folded and unfolded | p50 p ≤ 5 ms; 200 tok/s envelope at W=8 with fold on |
| **7. Budget re-arm** | re-run 4/16-lane budgets with ring + selector + taps at W=16; document 262k OOM history and the `cells=2112` rule; rebase onto main's fold | `zz_r2d_draft.blood`, `docs/SPEC-DRAFT-STUDY.md`, this file | — | budget arithmetic | g-budget at 4 and 16 lanes, W=16 prompt | headroom ≥ 4 GiB at shipped configurations |

---

## 7. Risks and open questions

1. **Norms are plain, not centred** (§2 #6) — **settled and fixed**. The scaffold applied
   `1 + w` to all six draft norm vectors; the pack's stats (`hidden_norm` mean 0.34, `norm`
   0.50, `attn_norm` 0.03, `q_norm` 0.93) and the converter (`checkpoint_museglimmer_drafter.py`:
   "BF16 as stored (plain RMS norm weights)") and the oracle (`drafter_load.cpp:73-88`,
   `f32_of_bf16`, no `centre`) all agree the weights are plain. The host scaffold now loads them
   plain; `dflash_norms_card` and the card block kernels take them plain too.
2. **Rope base and table convention.** `dflash.rope.freq_base` = 500000 in the pack meta, plain
   positions, pairs `(i, i+64)`. The engine's `rope_table`/`rope_upload` (used by the main
   model) must be checked against the oracle's `RopeSpec` — the scaffolds' `rope_head`
   (`glimmer_dflash.blood:972-985`) claims the engine's table, so this is expected to match,
   but the fp32 table precision and the `theta^(-2i/rot)` ordering are a golden to pin.
3. **`dflash.fc.<j>` orientation.** Stored `[E][E]` NVFP4; the scaffold header flags the
   orientation as "to double-check" (`glimmer_dflash.blood:49-52`). `gemm_nvfp4_p64` computes
   `y[t][r] = Σ_c W[r][c] x[t][c]`; confirm the pack's row/col order against a known token
   (the study's anchor) before Stage 2.
4. **No bf16-weight GEMM exists.** The 10 conv projections and the selector hidden are bf16
   weights; the engine's GEMMs are NVFP4 (w4a16/p64/tma/a4) or f32 (`bi_sgemm`). Options: new
   `bi_dflash_bf16_gemm` (recommended; mma bf16, 16 KB smem), or convert bf16→f16 at upload and
   add an f16-weight variant, or dequantise to f32 and use `bi_sgemm` (2× memory, 2× read).
   Confirm `mma.m16n8k16` bf16 is available to NVRTC at sm_120a without extra flags (the shim
   compiles with its existing arch list; `shim.c:11375-11405`).
5. **Selector table residency.** 210.3 MB on the card (bf16) vs 414 MB host f32 copies. The
   card is the right home (candidate rows only, no per-propose transfer); keep the f32 copies
   only for CPU gates. `SelectorRows` shortlists from basalt are a later optimisation if the
   tables become hot in L2 at 16 rows.
6. **Ring fp16 vs f32 (settled: fp16).** Oracle is fp16 (`uint16_t`); the stage-1 scaffold's
   host ring is f32. Stage 2's card ring is fp16 (`DflashRing`, 43,253,760 B/lane vs 86.5 MB f32)
   and the gate shows the kernel's fp16 store differs from the f32 oracle only by fp16
   rounding (bit-exact fraction and worst rel printed by `g-ring`). f32 would double ring
   bytes and the attention reads — treat as a fallback, not the default.
7. **GEMM row-count limits and the 4-lane batch.** p64 tokens ≤ 64; a 64-row prompt chunk
   commits in one call but a 4-lane step's rows are four separate buffers (gather into
   `[4][E]` for one p64, or `w4a16` with four x/y pointers — the same weight read). `qk` and
   `attn` kernels are indexed by rows, n ≤ 16 for a block (grid y); a chunk commit's ring put
   handles n ≤ 64 in one launch (grid (n, 8)).
8. **Ring commit concurrency and capture.** The schedules run on one stream per process; taps
   and commit are stream-ordered after the forward. The step path can be CUDA-graph captured
   (`glimmer_resident.blood:1904-1915`): tap copies (Stage 1) inside the captured region are
   fine (static pointers), but `note_commit`/ring `from/end` updates must be done by the host
   after replay with the replay's known `(pos0, rows)`; verify a captured replay does not skip
   the commit. 4-lane commits must not assume lanes share positions (`slots[i].pos` differ).
   The step commit reads `slots[li].pos` **before** `lane_apply` advances it, i.e. the position
   the step row was forwarded at; a change that moves the commit after `lane_apply` must use
   `pos - 1` or reuse the action's position.
9. **`draft[0]` and the fold.** The block proposes `draft[0] = first` (stored-logits token) and
   `ids[0..]`; the verify's take may be 1..W. With `BLOOD_SPEC_FOLD=on` (main only; rebase
   pending) the interleaved step is skipped and the next verify's `draft[0]` is again the stored
   logits token; tap rows then come only from verify windows (plus prompt chunks). Rebase the
   branch onto main before Stage 5 so the schedule assertions are written against the folded
   arms; the tap/commit contract is unchanged.
10. **W=16 / 262k OOM history.** The W=16 speculation at 262k context previously hit the card
    budget (headroom + verify scratch), which is why the shipped fold gates on acceptance and
    the budget arm enforces ≥ 4 GiB. The drafter adds 0.38 GB (4 lanes: rings + selector) and
    0.7 GB at 16 lanes; any W or lane-count change must re-run the budget arm, and the ring
    stays context-independent (`cells = 2112`), so only the verify scratch and rings scale.
11. **Launch count and host overhead.** ~120 launches per propose; at high tok/s the host
    submission path may matter more than kernel time. Stage 6 fuses; until then measure host-side
    propose time separately from device time.
12. **Selector draw for sampling lanes.** The oracle's `candidate_path` can draw from
    softmax(score/T). The port starts greedy (T ≤ 0) as the scaffold does; sampling lanes keep
    `draft[0]` = their own draw and `spec_accept_s` remains lossless, but extra block drafts are
    greedy proposals. If sample acceptance parity is required, add the `CandidateDraw` path
    (per-lane seed/temperature) in Stage 6.
13. **Loop off is the production setting (settled in Stage 1).** `loop_enabled()` is false in
    production, so each forward's pass-0 loop runs `l = 0 .. N_LAYER` (52) and the
    `if looping { ... }` core/coda blocks never execute. The pass-0 hook predicate
    `draft_tap_pass0(l, looping)` (`glimmer_dflash.blood`) returns true for `l == 1 || l == 13`
    always, and for `l == 25 || l == 37 || l == 49` when `!looping`; the core (`l == 25`) and
    coda (`l == 37 || l == 49`) hooks stay inside `if looping`. All five forwards
    (`forward_prefill64`, `forward_prefill`, `forward_looped_res4`, `forward_looped_res`,
    `forward_looped_res_l8`) use the predicate, with `taps.live` the outermost guard. Settled:
    with the loop off every tap layer's final visit is in pass 0 and captures there; with it on
    the split is pass 0 (1, 13) / core (25) / coda (37, 49). The `zz_r2d_taps` CPU arm 4 pins
    the predicate and the source counts.
14. **Wide prompt chunks vs taps (settled: cap 2048, full-window commit — D2 perf pass).**
    Production `BLOOD_PREFILL_CHUNK` defaults to 2048 (`CHUNK_WIDE`). The first served runs
    kept `DFLASH_TAPS_CAP = 64` (8,519,680 B) with suffix capture: a prompt chunk captured
    only its last `min(rows, 64)` rows, so after a 4k prompt the drafter's 2048-position ring
    held 64 prompt positions plus the decode rows, and served acceptance sat at 4.4-5.2
    tokens a verify instead of the reference's ~5.75 (the drafter could not see the context
    it was drafting from). The cap is now **2048 rows** (5 x 2048 x 6656 x 4 =
    272,629,760 B, once per schedule): a 2048-row prompt chunk captures every row and
    `dflash_chunk_commit` walks the chunk in `DFLASH_TAP_COMMIT_ROWS` (64) row pieces, one
    `dflash_commit` call each, so the ring window is fully populated — the basalt drafter's
    block-window attention over the 2048 ring. Budget: 4-lane headroom at cap 2048 is
    9,324,096,716 B (still >= 4 GiB; `zz_r2d_draft` arm 3 and `zz_r2d_ring` cpu 3 pin the
    arithmetic; the cap-64 alternative is 264,110,080 B smaller). The +264 MB is well inside
    the seat's measured ~8.9 GiB free (idle seat, 262k/4 lanes). (The instrumented prefill
    runs of that pass said inside noise, but the clean path disagreed: see section 8.1 --
    the prompt commit's launch rate, not the 0.63 ms per piece, cost ~0.9-1.3 s at 9-12k
    tokens until the suffix + wide commit landed.) The generic suffix-capture path
    (`draft_taps_capture_rows` with a source offset, `draft_taps_take` at
    `pos0 + rows - take`) stays and is what a chunk wider than the cap (e.g.
    `BLOOD_PREFILL_CHUNK=4096`) still uses. Served result: acceptance 4.43-5.25 -> **7.0**
    tokens a verify at 893/3111/11991 prompt tokens, single stream 188-198 tok/s (section 8).

---

## 8. Stage 5 wiring and the first served A/B (2027-01-01)

The drafter is wired in the three verify arms (`dflash_propose_card`, the card block, the
shared `Pace.dflash_card`), the tap scratch and host bf16 weights load beside the taps at
schedule init, and the card ring commits prompt chunks (full window, section 7 #14) and verify
rows (`dflash_step_commit`). Two perf fixes rode with it: split-K on the dflash bf16 conv and
selector GEMMs (conv 0.19 -> 0.034 ms, selector 0.235 -> 0.033 ms; shim zeroes y before the
split-K atomicAdd) and the cap-2048 taps.

Timing probe (`zz_d2time.blood`, warm, block 16 rows) at a 16-position ring window (the
probe's earlier state) and at the served 2048-position window:

| propose sub-stage | 16-pos window | 2048-pos window |
|---|---|---|
| block, 5 layers | 4.24 ms | 11.75 ms |
| `dflash_attn` x1 (of 5) | 0.172 ms | **1.123 ms** |
| head product (202112x6656, 15 rows) | 1.152 ms | 1.160 ms |
| selector GEMM / row_lp / walk | 0.033 / 0.047 / 0.061 ms | same |
| **warm propose total** | **5.68 ms** | **13.24 ms** |

The drafter's attention over a full window is now the single biggest propose cost (5.6 of
13.2 ms): the kernel loops the 2048 positions serially per (row, kv head) block, one dot and
one online-softmax update at a time, with no pipelining of the loads. That is the next kernel
target (vector 8-byte k/v loads per lane with the dims kept contiguous, unroll 4 positions,
cheap ring wrap instead of `p % cells`).

Served A/B, one stop-seat window, single stream, natural prose prompts of 893 / 3111 / 11991
tokens, gen 64 greedy, prod env (fold on, W8A16 verify, ALWAYS/FEED, gate 2) on the 4-lane
server, `tok/s` = the in-lane decode rate (`lane 0: 64 tokens ...`), acceptance = accepted /
verifies:

| config | a @893 | a @3111 | a @11991 | tok/s @893 | @3111 | @11991 |
|---|---|---|---|---|---|---|
| base (prod n-gram) | 4.69 | 4.69 | 4.69 | 195.8 | 176.9 | 178.3 |
| DFlash K=W=8, cap 64 (pre-fix) | 4.43 | 5.25 | 5.17 | 137.0 | 165.8 | 161.3 |
| DFlash K=W=8, cap 2048 | 7.0 | 7.0 | 7.0 | 198.5 | 188.5 | 187.1 |
| DFlash K=W=12, cap 2048 | 10.5 | 9.0 | 9.0 | 212.8 | 185.6 | 183.1 |
| DFlash K=W=16, cap 2048 | **12.6** | **10.5** | **10.5** | **242.7** | **208.9** | **210.2** |
| DFlash K=W=16, final (8.1) | **12.6** | **10.5** | **12.6** | **275.4** | **261.2** | **310.5** |

DFlash K=W=16 at cap 2048 is the first configuration over the 200 tok/s target at 4k and 16k
context on this prompt class, and 243 at 1k. Per-verify cycle from the same logs: 64 tokens /
(verifies * cycle) + one plain step -> ~48 ms at W=16 (6 verifies + 17.9 ms first step at 4k),
~46.7 ms at W=12, ~35.8-37.7 ms at W=8; the verify chunk cost is nearly flat from W=8 to W=16
(p64 is weight-bound) while acceptance rises 7.0 -> 10.5, which is why the wider window wins.

Prefill (instrumented dev run, `prompt tok/s`): base 3278 / 3363 / 3179, d8 3315 / 3345 / 3212,
d12 3303 / 3341 / 3162, d16 3278 / 3327 / 3193 at ~1k / ~3k / ~12k prompt tokens: the full
window commits are inside the run noise (the instrumented dev prefill is lower than the seat's
uninstrumented number; the seat baseline check is a separate non-instrumented run).

Gates on this branch: `zz_r2d_draft.blood` g2 token-identical spec vs eager at 2100 and 4200
prompt tokens with K=W=8 and FOLD on under the new cap and split-K; `zz_r2d_taps`/`zz_r2d_ring`/
`zz_r2d_draft` CPU arms updated for cap 2048 (budget numbers, commit loop, source counts).

### 8.1 The prompt commit on the clean path (attn rewrite + wide commit)

The tables above were measured with timing off (the `tok/s` columns) except the prefill
line, which was instrumented. A clean prefill probe (same prompts, no timing flags) then
showed a real regression: d16 8.8k-token prompt 2.60 s vs base 1.70 s, 12k 3.67 s vs 2.34 s.
Attribution: the timing buckets put `dflash_chunk_commit` at 17.6 ms per 2048-row chunk
(0.63 ms per 64-row piece); a host-timing-only run showed the commit's host wall at 11 ms
per chunk; skipping the tap capture changed nothing (2.60 s again). The remaining ~0.9 s at
9k tokens is the per-launch cost of the 960 tiny commit kernels (30 per 64-row piece) queued
into a busy stream: ~0.1-0.2 ms per launch when tiny kernels sit behind a chunk's work.

Three changes:

- **Suffix commit** (`DFLASH_WINDOW_KEEP` = 2048, `keep_from` in `dflash_chunk_commit`): only
  the newest 2048 prompt positions can be read by a following propose (the block window
  starts at `pos0 - 2047`), so prompt rows older than `plen - 2048` skip the ring commit; the
  ring's `from` becomes the first kept row, which is exactly the window floor. Caveat: the
  prefix pool does not carry the drafter ring, so a prefix-cache hit starts the ring at
  `taken` and the block window is shorter for that request (lossless, slightly lower
  acceptance; the ring hook belongs to the D4a prompt-cache work).
- **Wide commit** (`dflash_commit_wide`, `dflash_commit_lane_wide`, `dev_gemm_a4_wide`,
  `bi_dflash_ring_put_wide`): the window commits through the a4 GEMMs in ~36 launches for up
  to 2048 rows (`copy_flat64`, `a4_quantize`, `gemm_nvfp4_a4`, `elem_add64`, `res_norm64`, a
  wide `dflash_ring_put`) instead of 32 pieces of 30 launches. `dflash_chunk_commit` takes
  `wide_ok` and dispatches: a wide prompt chunk with > 64 kept rows uses the wide path, the
  tail/verify sets (64-row scratch, `n <= 64`) keep the piecewise path. The ring kernel's
  grid is `n` x 8 blocks, so the wide form is the same kernel with a 2048 bound.
- **`dflash_attn` rewrite**: 4 dims a lane (`float4` q/out, `uint2` 8-byte k/v loads per
  position), 4 positions per outer iteration, a 12-way interleaved `__shfl_xor_sync`
  butterfly for the dot, and the ring cell carried incrementally (`cell = c0 + 4 >= cells ?
  c0 + 4 - cells : c0 + 4`, seeded at `lo % cells`) instead of `p % cells` per position; f32
  online softmax in the oracle's order. Probe: 5 x 1.12 ms -> 5 x ~0.2 ms; propose 13.2 ->
  ~8 ms.

Clean verification (dev window, prod env, `BLOOD_PREFIX_POOL=1` in the window for VRAM, 4
lanes, natural prose; base = prod n-gram):

| probe (clean, `prompt tok/s` / in-lane `tok/s`) | base | DFlash d16 final |
|---|---|---|
| prefill 895 tokens | 3340 | 3390 |
| prefill 3114 | 4277 | 4289 |
| prefill 11993 | 5178 | 5269 |
| decode 893 (gen 64) | 193.0 | **275.4** |
| decode 3111 | 176.6 | **261.2** |
| decode 11991 | 178.3 | **310.5** |

Gates: `zz_r2d_block` g-attn / g-qk-prep / g-conv2 / g-bf16-gemm passed with the rewritten
kernel; `zz_r2d_draft` g2 token-identical at plen 2100 (9 verifies, 16 accepted) and 4200
(9, 15) at K=W=16 with the wide commit; CPU arms (flag-off call graph, budget, ring cells)
passed; `quick_eval` 24 @conc 2 concurrency 23/24 in 218 s (only `logic/zebra`, the 3072-cap
question, as before).

Next: fold into main, flip the seat env and re-measure the seat A/B + `quick_eval`.

### 8.2 Template default, the seat deployment, and the W sweep (2027-01-01, after #120)

The A/B tables in section 8 and 8.1 were measured at 05:52-05:56 on a build that predates
#120 (the branch was rebased on main at 06:08 and rebuilt at 06:10, which is the binary the
06:20 window and the seat run). #120 set the chat template default to `reasoning strength:
medium` (it was `xhigh`), so the rendered prompt changed and with it the drafter's
acceptance: acceptance is a property of the text being continued.

The same request body with and without a top-level `reasoning_effort` field, live seat
(`BLOOD_SPEC_DRAFT=1`, K=W=16, natural 1k probe, gen 64 greedy):

| prompt reasoning strength | acceptance a/verify | in-lane tok/s |
|---|---|---|
| xhigh | 12.6 | 338.7 |
| medium (current default) | 5.73 | 156.1 |
| low | 3.71 | 101.4 |

The section 8 rows therefore describe the `xhigh` prompt class, not the current default.
Under the current default:

- dev window (chunk 1024, `BLOOD_PREFIX_POOL=1`, 4-lane server, natural prose): base n-gram
  K=W=8 103.6 / 54.4 / 73.5 in-lane (a 2.35 / 1.33 / 1.90) vs DFlash K=16 165.8 / 122.0 /
  130.8 (a 7.0 / 4.92 / 5.25) at 893 / 3111 / 11991 prompt tokens.
- seat W sweep (natural 1k probe, gen 64 greedy, in-lane tok/s): W=16 154.3, W=12 156.9,
  W=10 158.9, W=8 **175.4**, W=6 167.8, W=4 122.9; base n-gram (K=W=8, no draft) 103.5. With
  the lower acceptance the 16-row verify (p64 path) costs more than the extra accepted tokens
  repay, so the seat runs K=W=8 again.
- seat, goal bench (`bench_speeds3.py`: filler prompts, gen 64, engine `tok_per_s` field):
  W=16 119.1 / 159.8 / 156.1, W=8 **141.1 / 171.1 / 169.8** at prompt ~1.1k / 3.8k / 14.7k
  tokens, against the 2026-12-30 eager baseline 50.5 / 48.6 / 48.5; prefill 3424 / 4319 /
  5445 prompt tok/s (the >= 5k @16k prefill target holds).
- `quick_eval` 24 @conc 4, max 3072, seed 20261225 on the seat: 23/24 in 82 s (only
  `synthetic:logic/zebra`, at the 3072 cap, as before).

Seat deployment: #111 merged (e8cdc76), #123 flipped `deploy/env.production` to
`BLOOD_SPEC_DRAFT=1` at K=W=16, #124 sets K=W=8 after the sweep. VRAM: the drafter adds
1.43 GB of draft groups, 260 MB of tap scratch and 41 MB of ring per active lane, so the
seat needs ~2 GB of free VRAM beyond the eager seat (the shared card had 7.7 GB held by an
unrelated process, released through its `/free` endpoint before the flip). At the current
default prompt class the seat is at 141-171 tok/s; the 200 tok/s target is still open and the
next levers are acceptance (D2-5 tree / p-min) and the verify + propose cycle cost (D1b
elementwise/head, propose overlap).

The `xhigh`-class rows are a useful upper bound on what a higher-acceptance prompt class
buys: the same code at 12.6 a verify is at 338.7 tok/s in-lane on the seat.
