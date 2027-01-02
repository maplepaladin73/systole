# Performance: what a token costs, what was measured, what is next

This file is the measurement record for `systole`. Every number below was produced on the RTX 5090
in this machine (`the host`, 170 multiprocessors, 1.79 TB/s of GDDR7) by a test in `prototype/` or by
the served HTTP path, and every entry names the test or the run that produced it. Numbers without a
source do not belong in this file.

The engine reads Amuse-Glummer-30B-v1-NVFP4 (19.3 GB on disk, SHA `24cf16df…`). The trunk is looped:
one token walks the same weight bytes more than once, so the pack is read once per token, not once
per layer-pass.

## 1. Where a token's time goes today

`glimmer.measure where a resident token's time goes`, one lane, resident path:

| phase | measured |
|---|---|
| one 34-layer pass | 10.03 ms |
| the entry | 0.104 ms |
| the core (16 layers) | 6.637 ms |
| the coda (18 layers) | 5.290 ms |
| the head | 0.698 ms |
| the products | 18.0 GB at 1.03 TB/s |
| a token, recorder draining | 22.9 ms |

The products are the whole story: 18.0 GB of weight bytes at 1.03 TB/s is 17.5 ms, and 1.03 TB/s is
**58 % of the card's 1.79 TB/s peak**. Everything else in the engine — attention, norms, the head,
the gate, the sampling — together costs a few milliseconds.

What the card loop costs, and what serving adds around it:

| path | per token |
|---|---|
| one token of the resident loop, card side (`glimmer.the resident loop lands where the host loop lands…`) | 18.34 ms |
| the same token's host reference path | 11.96 ms |
| served decode over HTTP, lane 0, both arms (16 tokens after a 5-token prompt) | 22.0–23.6 ms |
| the first served request, including one-time weight page-in and the prefill | 107–112 ms |
| **four lanes at 262144 positions, one token step** (`glimmer.one token step at 262144, four lanes, timed whole`) | **114.4 ms** — 34.9 tokens a second across the four lanes |
| the same step at 262144 with one lane, before the four-lane path existed | 993 ms |
| a prefill position at 262144, four lanes | 110.4 ms |

The last three rows are what §8 is about: four sequences at full 262144 context on one 5090, which is the
shape this engine is built for and the one the single-lane rows above do not answer. They are 114.4 ms a
step for all four lanes together -- the four lanes share one read of the weights -- against 993 ms the same
step cost a single lane before that path existed.

The served decode is `engine_tok_per_s` inverted, not `ms / max_new`: `ms` covers the whole request,
so dividing it by sixteen charges the prefill and the one-time ~90 ms first-call cost to every token.
Served decode at 22.6 ms against a resident loop at 18.34 ms leaves **~4.3 ms per token of
orchestration** around the loop — the logits download, the host `pick`, and a synchronisation per
step. That is 19 % of a token rather than the majority; the weight traffic below is the majority.

## 2. Attention: the full-capacity blocker, and its fix

Measured before the split, at the real capacities a served lane uses
(`fourlane-attn-depth-evidence-1798289915643625501`, test SHA `185d923b…`):

| pass | measured |
|---|---|
| global layer, 262144 positions, 16 cap-derived groups | 13.055 ms |
| windowed layer, 2048-position ring, 1 group | 1.095 ms |
| served mix, 17 global + 51 windowed | **277.8 ms/token** of attention alone |

That is a hard ceiling of ~3.6 tok/s before a single weight byte is read, which is why the split came
first. The partial launch is `(groups × 2)` blocks of 512 threads against 170 multiprocessors, so
sixteen groups put 32 blocks in front of the card and leave it idle.

Group sweep at full capacity (`fourlane-attn-groups-evidence-1798290280002735100`, test SHA
`33641e9d…`), median of five timed calls, one warm-up, global 262144 positions:

| groups | median |
|---|---|
| 16 | 13.073 ms |
| 32 | 6.463 ms |
| 64 | 3.181 ms |
| 128 | 1.606 ms |
| **170** | **1.218 ms** |
| 256 | 1.586 ms |
| 384 | 1.598 ms |
| 512 | 1.616 ms |
| 768 | 1.446 ms |
| 1024 | 1.551 ms |

170 is the minimum and it is exactly one wave; 171 is the first count that needs two, and the curve
says so. Windowed ring, 2048 positions:

| groups | median |
|---|---|
| 1 | 1.097 ms |
| 2 | 560 µs |
| 4 | 284 µs |
| 8 | 147 µs |
| 16 | 78 µs |
| 32 | 45 µs |
| **64** | **32 µs** |
| 128 | 36 µs |
| 256 | 60 µs |
| 512 | 104 µs |

Numerical cost of the repartition, same run: max drift ≤ 2.0e-4 against the sixteen-group result at
full depth, mean 4.3e-5–5.4e-5, and ≤ 2.4e-5 on the ring. The split only changes the order the
partial maxima and sums fold in.

With the split, the same served mix is **17 × 1.218 + 51 × 0.0316 = 22.3 ms/token** of attention at
full capacity — **12.5× less**, and no longer the ceiling. That figure is a full-capacity
projection built from the two component measurements above, not a served 262144-position request;
the served four-lane run is still ahead (see §5).

## 3. Short contexts: the count has to follow the span

A cache is built for the deepest pass it will ever serve, so it carries 170 groups even when only a
few dozen positions are live. `s2 short-context attention policy sweep` measured three policies at
each depth — the card-derived count, the count production ran before the split, and the span table's
count — median of five calls, same cache, same query:

| layer | live positions | card-derived | pre-split | span table |
|---|---|---|---|---|
| global | 64 | 26.700 µs (170) | 13.506 µs (16) | **13.486 µs (16)** |
| global | 700 | 32.641 µs (170) | 28.304 µs (16) | **20.259 µs (32)** |
| global | 2048 | 35.767 µs (170) | 59.312 µs (16) | **26.721 µs (64)** |
| windowed | 64 | 20.529 µs (64) | 40.597 µs (1) | **15.970 µs (16)** |
| windowed | 700 | 24.005 µs (64) | 379.168 µs (1) | **24.146 µs (32)** |

So the one-wave count is the right count only at depth: at 64 live positions it costs twice the
pre-split pass, because the combine folds 170 partials of which 106 are empty. The engine therefore
picks the count per pass from the span table in `kv_span_groups`, capped by the count the lane's
partial buffer was sized for:

| span | groups |
|---|---|
| ≤ 8 | 2 |
| ≤ 128 | 16 |
| < 1024 | 32 |
| ≤ 2048 | 64 |
| ≤ 4096 | `ceil(span / 32)` |
| ≤ 12288 | 129 |
| beyond | the count the cache was built with |

Every entry is the fastest of the three measured policies at that depth, and the sweep asserts the
table wins or ties at each one (`SPLIT_SPAN_TABLE` in `s2 attention split geometry and parity`).

## 4. What the repartition costs numerically

| check | measured |
|---|---|
| six positions, global, old geometry vs split | **0.0** (bit-identical) |
| six positions, windowed | 1.19e-7 |
| 4000 positions, global, 16 groups vs 170 | 2.61e-8 |
| 4000 positions, windowed, 1 group vs 64 | 9.69e-8 |
| same-partition control, both depths | **0.0** |

The six-position global case is bit-identical for a structural reason, not by luck: both partitions
give every live group one position, so the sums fold in the same order. The long-context test
(`s2 attention split parity at long context`) is the one that can see a reordering, and a third cache
built with the same split pins that the difference is the partition and not the allocator.

## 5. Served path, lane 0, this increment

`fourlane-s2-http-ab.py`, fresh server per arm, prompt `[954, 7963, 323, 11698, 373]`, 16 tokens,
temperature 0, seed 1, pack SHA `24cf16df…`:

| arm | tokens | engine ms | startup | memory after boot |
|---|---|---|---|---|
| pre-change base | `[13796, 26, 13796, 373, 5711, 393, 290, 427, 161580, 47214, 26, 589, 427, 161580, 47214, 373]` | 473.24 | 11.0 s | 18148 MiB |
| split + span table | identical | 468.07 | 12.0 s | 18156 MiB |

Both arms answered the same request twice with identical tokens, and both closed port 8477. The
1.1 % gain is what this change should show at 21 live positions: the split is aimed at full
capacity, and at short context the count is back to 16 groups.

## 6. Bottlenecks, in the order they cost time

1. **Weight bandwidth.** 18.0 GB per token at 1.03 TB/s, 17.5 ms of every token, at any context.
   The card's peak is 1.79 TB/s, so the headroom here is ~7 ms/token if the GEMV can be pushed to
   75 %. This is the largest single lever left and it is not an attention problem.
2. **Served-path overhead.** 22.6 ms served decode against an 18.34 ms resident loop: ~4.3 ms/token
   of host work and synchronisation per step. It needs measuring and cutting, not a kernel, and it is
   the second lever after bandwidth.
3. **Attention at full capacity** was 277.8 ms/token and is now a 22.3 ms projection. Remaining cost
   is the windowed path (51 × 32 µs ≈ 1.6 ms) plus 17 × 1.2 ms of global passes.
4. **One lane at a time.** Attention is issued per lane, and each lane owns one partial buffer
   (`32 × groups × 130 × 4` bytes, 2.83 MB at 170 groups). Four concurrent 262144-position lanes
   need that buffer per lane in flight, and a scheduler that keeps four lanes' passes in the same
   wave. This is the next construction step, not a tuning step. The weight read for four lanes at
   once now exists (`gemv_nvfp4_k4m`, 2.05x), so what is left here is the step that uses it.
5. **No scheduler, no chunked prefill.** A prompt is one synchronous pass, so a long prompt blocks
   the other lanes and there is no batching to amortise the weight read across lanes.

## 7. Four lanes through one read of the weights

The four-lane step's whole premise is that a weight byte read once can serve four sequences, so the
token cost of the products divides by four. The first attempt at that, `gemv_nvfp4_l4`, kept the
one-row-per-warp shape and gave each lane its own column of the activation: it read the whole
activation vector once per row, four columns wide, which is 320 KB a row and about 5 GB a pass. It
measured **289 GB/s** and 637 us for four columns, so four lanes bought ~11 % a lane instead of 4x.
Reading harder cannot fix a vector read once per row; the read has to happen once per block.

`gemv_nvfp4_k4m` transposes the ownership. A lane owns one group of sixteen columns and keeps that
group's sixteen activations **for all four lanes** in registers -- 64 floats -- then walks `rows_per`
rows. The codes are the only per-row traffic: 8 bytes a lane, 256 bytes a warp, one coalesced
request. A row's sum still runs over all 1248 groups, so a block covers all of them: `warps`
warps, each taking 32 groups a time and looping over the group windows (39 windows of 32 groups for
19968 columns), with the per-warp partials rejoined through shared memory by four threads in fixed
warp order.

| shape | one pass (1 lane) | four passes (4 lanes, today) | `k4m` (4 lanes) | per-lane cost |
|---|---|---|---|---|
| 16384 x 19968, 184 MB | 177 us at 1.04 TB/s | 710 us | **346 us** at 8 warps, 16 rows | 86.5 us, **2.05x better** |

Measured on the same tensor as every other GEMV number here, 10 reps after a warm pass, and the
k4m result is bit-identical to the four separate passes when a row fits one group window and within
4.8e-7 of them when it needs three.

Two things had to be built and one had to be thrown away, in this order:

- **A windowed write was wrong and looked right.** With one block per 32 groups, several blocks write
  the same row, so the first version had them all store `y[r]`, which races. The 512-column parity
  test -- one window -- passed at 0.0, and the timing was believable, so only a parity run at 19968
  columns caught it. The fix is the shared-memory join above, which is also what keeps the result
  independent of scheduling: atomic adds into `y` would have made a token depend on which block
  arrived first.
- **A test read the wrong buffer and blamed the kernel.** The parity test ran four single-lane
  passes first, each uploading its own activation into lane 0's buffer, so the four-lane call read
  the fourth activation on lane 0 and the comparison failed by a whole sequence. The kernel was
  correct; the test was not.
- **Warps and rows want to be small.** 16 warps of 512 threads is the wrong shape: it is one block an
  SM and 16 warps of latency hiding over a 184 MB stream. 8 warps with 16 rows measured 346 us
  against 527 us at 16 warps, and 13 warps -- which divides 39 windows exactly and so wastes no lane
  -- measured 456 us, so a tight window count is worth less than occupancy here.

What this is worth on a token: the products are 17.5 ms of a 22.6 ms token, and 2.05x on them is
about 8.5 ms, so a four-lane decode step should land near 13.6 ms/token/lane before any other work.
It is not the 4x the arithmetic suggests, and the gap is measured rather than guessed: the tail window
(1248 groups is 2.4 passes of 512), the register cost of 64 activation floats a thread, and the
twenty shuffles a row that the reduction needs are all still in the way.

## 8. Four lanes through the whole loop

`gemv_nvfp4_k4m` splits a four-lane step's products (section 7). A step is more than products, so the
layer and then the schedule were split next.

`layer_res4` is `layer_res` with the five projections a layer reads issued once for four activations:
`q|gate|k|v`, the attention output projection, and the ffn's gate, up and down. Everything else stays
per lane -- the rotation table, which is a different position per lane; the KV ring writes; attention,
which attends over its own length per lane; the residual, the normed results, every intermediate, and
the LoRA rank buffers. The order of operations inside the layer is the one-lane order exactly, because
the parity test is against exactly that.

| one layer, four lanes against four single-lane layers | |
|---|---|
| per step, worst disagreement | **8.1e-6** on residuals of magnitude 6.7 to 86.9 |
| the same comparison after six chained steps | **0.063** on one lane |

The second row is not a regression, and it is the more useful number. A chained comparison lets the
int8 KV cell be the amplifier: two runs that differ by 1e-5 in a key land on opposite sides of the same
quantization boundary, and the attention that reads that key moves by a quantization step rather than
by 1e-5. Measured rather than assumed -- the same four lanes disagree by 8.1e-6 at every one of six
steps and by 0.063 after all six. So the parity test compares per step, and the end-to-end test asks
the question that actually matters: does the model predict the same token.

`forward_looped_res4` is the whole schedule for four lanes: pass 0, the entry, sixteen core steps with
a mixer before steps 1, 5, 9 and 13, the coda, and the head. Shared: the schedule and every weight
read. Per lane: the token row, the positions, the two KV streams, the residual, the rotation table, and
the entry and mixer results, which are host arithmetic and run a lane at a time because that is the
code the one-lane path runs.

| four lanes through the loop against four single-lane runs | |
|---|---|
| argmax, four lanes | **13796 / 24 / 323 / 323** -- all four equal to the single-lane prediction |
| worst logit difference | 2.4e-5 / 0.049 / 0.156 / 0.096, on logits that reach +/-18.0 |

Those are not the numbers this section first carried, and both parts of that first version were wrong:
the logits do not stop at +/-3.92 (the cap is twenty) and the comparison was reading cells no lane had
written. Section 8.5 is the audit: what the merge costs a layer, what the chain does to that, and the
state each number was measured in. The comparison is a chain, and it is the int8 KV cell that amplifies:
two runs that differ by a few 1e-6 in a key eventually land on opposite sides of the same quantization
boundary, and the attention that reads that key moves by a quantization step.

Two bugs this found, both in the launcher rather than in the kernel:

- **One launch covers 2048 blocks.** `MAX_GRID` is 2048 and `rows_per` 16, so one `k4m` call reaches
  32768 rows. The output projection is 202112 rows -- 12632 tiles -- so the four-lane head returned
  `SizeMismatch` and the four-lane forward failed at its last step, after 52 layers had passed. The
  kernel now takes the row it starts at (`row_base`) and the launcher walks the tensor in grid-sized
  chunks: 40000 rows over two launches is **bit-identical** (worst 0.0) to the four single-lane passes.
- **A comparison after chained steps blames the merge for the cache's rounding**, as above: six steps
  of a per-step 8.1e-6 became 0.063 on one lane and looked like that lane's bug. The kernel was right
  and the harness was wrong, which is the second time in this work that a test accused the kernel.

### 8.1 What a full-context layer costs, and the split that decides it

Four lanes of 262144 fits on the card, measured rather than budgeted: the two streams a lane needs are
1841528832 + 566624256 bytes, so 9.63 GB against 18.4 GB of weights, and the allocation agrees with the
arithmetic to the byte.

The first full-context layer measured 53 ms for four lanes, and four single lanes cost the same, so the
merge was not the problem: attention is per-lane work. The cause was the split. `kv_attn_partial` runs
one block a position group and two blocks a group (one a KV head), so a group size of 16384 across
262144 positions is 16 groups and 32 blocks on a card with 170 SMs, each block walking 16384 positions
one at a time: 10 GB/s and five sixths of the card idle.

| group | groups | blocks | full-span layer | read rate |
|---|---|---|---|---|
| 16384 | 16 | 32 | 53.1 ms | 10 GB/s |
| 4096 | 64 | 128 | 13.5 ms | 41 GB/s |
| 2048 | 128 | 256 | **7.2 ms** | 77 GB/s |
| 1024 | 256 | 512 | 7.1 ms | 78 GB/s |
| 512 | 512 | 1024 | 7.1 ms | 78 GB/s |
| 256 | 1024 | 2048 | 6.9 ms | 80 GB/s |
| 128 | 2048 | 4096 | 7.9 ms | 70 GB/s |

So the plateau was about 7 ms and the split stopped being the limit at 2048; past 256 groups the extra
blocks cost more than they buy. 553 MB in 6 ms of attention (the layer's five weight reads were the other
~1 ms) was **92 GB/s**, which was not the memory system but the kernel's per-position dot: one position an
iteration, all 32 lanes on its 128 dimensions, five shuffles to reduce it, then a second walk over every
position for the value pass with one dependent load in flight.

Two changes, both measured on the full-span layer at 262144 with four lanes:

| change | full-span layer | token step at 262144 |
| --- | --- | --- |
| one position a shuffle, one load in flight (before) | 7.196 ms | 176.2 ms |
| four positions a shuffle: 8 lanes a position, 16 dims a lane, 3 shuffles | 5.655 ms | 146.6 ms |
| and the value pass four positions an iteration, four loads in flight | **3.853 ms** | **115.6 ms** |

Folding four positions into one reduction is the trick FlashAttention's own head-dimension tiling and
llama.cpp's `mul_mat` inner loops use for the same reason: the reduction, not the multiply, is what a
short key row wastes. Lanes 0..7 now read one position's row, 8..15 the next, so sixteen bytes a lane still
fill one 128-byte segment and nothing about the layout changed. The value pass needs no reduction at all,
so its fix was only to stop walking one position at a time: each is an independent load and a serial walk
leaves the warp waiting on one at a time.

### 8.1a What the attention kernel's occupancy actually is, and two things it refuses

The wave query now prints the kernel's own attributes rather than leaving them to be inferred from `occ`:

```
systole: kv wave groups=170 sms=170 occ=2 heads=2 regs=50 shared=32768
```

Fifty registers a thread and 32 KB of shared. Sixty-five thousand registers an SM over 512 threads a block
allows **two blocks an SM, 32 warps of the 64 it could hold** -- so the kernel runs at half occupancy and
the shared sixteen-by-sixteen score tile is not the ceiling, the registers are. That is consistent with
§8.2: half the warps, each waiting on a load per position.

The obvious lever is to ask the compiler for more blocks and let it cap registers. Measured on the whole
token step at 262144, four lanes:

| `__launch_bounds__` | registers | one token step |
| --- | --- | --- |
| `(512)`, uncapped | 50 | **114.4 ms** |
| `(512, 4)` | 32, spilling | 116.1 ms |
| `(512, 3)` | 42, spilling | 125.4 ms |

Both caps are worse. The extra warps do not hide what the spills cost, and the three-block cap is worse
than the four-block one, which says the cost is not monotonic in the cap and is not worth searching. This
is the same lesson `shim.c` already records against the GEMV kernel, where forcing 32 registers cost 185 us
against 178, arrived at again on a different kernel.

It also settles the fused value pass. Its sixteen per-lane accumulators would be added to a kernel already
at 50 registers, so it would buy one walk per chunk and pay for it with the occupancy the kernel cannot
spare.

The shape change that looked like the way out -- eight query dims a lane, sixteen lanes a position, so a
lane keeps eight query floats instead of sixteen and the kernel might reach a third block -- was built and
measured too, and it is the worst of the four:

| shape | one token step at 262144 |
| --- | --- |
| eight lanes a position, sixteen dims a lane, three shuffles (shipped) | **114.4 ms** |
| sixteen lanes a position, eight dims a lane, four shuffles | 139.3 ms |

Twenty-two per cent worse. Halving the live query does not pay for doubling the reduction per position,
which says the reduction and not the register count was doing the work all along -- the same thing the
first four-position fold said from the other side. Two positions a warp is the wrong direction; the
shipped four is not a compromise made for registers.

So the register ceiling stands at 50 with two blocks a multiprocessor, and every lever tried against it --
three caps and a shape -- is measured and refused. What is left is not a knob: it is a different kernel,
one that does not keep a query in registers at all.

### 8.2 Is a full-span layer reading at the card's rate, or still arithmetic?

The same layer at four spans answers that, and the answer is arithmetic. The groups are chosen from `cap`,
so they stay at 256 and every group simply reads a shorter run:

| span, four lanes | full-span layer | cells |
| --- | --- | --- |
| 262144 | 3720 us | 537 MB |
| 131072 | 2325 us | 268 MB |
| 65536 | 1626 us | 134 MB |
| 32768 | 1278 us | 67 MB |

Eight times the cells costs 2.9 times the time. Fit a line through it and a full-span layer is ~0.87 ms of
fixed cost -- its five weight reads -- plus **11 ns a position**, which is 180 GB/s marginal at 2048 bytes a
position for the four lanes. A card that streams at over a terabyte a second is not the limit here: each
position is a load whose result the next instruction needs, and at 2.5 GHz the warp issues about six per
cent of what the schedulers could take.

So the two things this section used to promise need correcting:

- **The cells are not read twice.** A cell is 512 bytes -- 128 keys and 128 values for each of two KV
  heads -- and a `kvh` block reads its own 256 bytes of it in two halves. Folding the value pass into the
  score loop would not halve the traffic. What it would remove is the second walk's dependent loads, its
  index arithmetic and the shared-memory round trip for the scores; the online rescale it needs is already
  there per chunk, so it stays a fair next step, on latency rather than on bytes.
- **The split optimum moved.** The 2048-positions-a-group answer was measured against a kernel three times
  slower per position. With the cheaper kernel the full-span sweep is 2048 -> 3845 us (256 blocks), 1024 ->
  **3726 us** (512 blocks), 512 -> 3887, 256 -> 4102, 128 -> 5325: 1024 is now the best, worth 125 us a
  layer and 2 ms a token. Past that the extra blocks cost more than they buy. `kv_new_four_lane` ships 1024
  and 64, and the measured token step at 262144 is **113.4 ms** -- 3720 us a full-span layer, 983 us a
  windowed one.
position an iteration, all 32 lanes on its 128 dimensions, five shuffles to reduce it -- and the next
paragraph is what folding four positions into a shuffle did about it.

The windowed layers want a different answer, and get one: 1768 us a layer at group 256 (8 blocks) and
1055 us at group 64 (32 blocks), against 2.1 MB a lane of cells -- so those 1055 us are the layer's five
weight reads, ~0.9 ms at 1 TB/s, and the attention in them is ~0.15 ms.

One correction to a number that was computed here before: the core is sixteen layers each wearing its
own adapter step, not sixteen iterations of the whole core. A token is therefore 68 layer calls -- 34 in
pass 0, 16 in the core, 18 in the coda -- of which **17 attend the whole span** (8 + 4 + 5) and 51 read a
2048 window. At 262144 that is 17 x 3.85 + 51 x 0.98 = **115.6 ms a token step** for four lanes, of which
47 ms is full-span attention, 65 ms is the same layers' weight reads and splits, and 50 ms is the windowed
layers -- nearly all of it weight reads, which is the part the fourth lane already divided by four. At short context the same step is ~14 ms, which is section 7's number.

Both figures are measured through the shipped path, not only through the sweep: `kv_new_four_lane` takes
2048 positions a group on the full-span layers and 64 on the windowed ones, and the four lanes then
report **3.720 ms** and **0.983 ms** a layer, **113.4 ms** a token step at 262144 -- against 146.6 ms
before the attention changes, 212.5 ms at the earlier 2048/256 and 993 ms at the single-lane knob of 16384.
The window group alone was 36 ms of the 176.2 ms: 51 layers x 0.71 ms.

### 8.3 The whole token step, measured rather than added up

Every number so far is a layer. `forward_looped_res4` at 262144 with four lanes, one warm-up pass and
then one timed pass, is the figure a served four-lane step would have:

| | |
| --- | --- |
| one token step, four lanes at 262144 | **114.5 ms** |
| so | 8.73 steps a second, **34.9 tokens a second across the four lanes** |

Its own phase record splits the step: pass 0, all 34 layers, **49.6 ms**; the entry, 1.2 ms; the core's 16
adapter-stepped layers, **31.2 ms**; the coda's 18, **28.3 ms**; the head, 1.6 ms. Those sum to 111.9 ms
against 114.5 ms measured, so 2.6 ms -- 2.3 per cent -- is launch and host gaps, which is the room left in
running the step as one queued stream rather than a wait a layer.

The phases also say the per-layer arithmetic above is a guide and not a prediction: 49.6 ms for pass 0 is
below the 55.4 ms that 8 full-span and 26 windowed layers add to, and the coda's 28.3 ms is below its 31.4,
while the core's 31.2 ms is above its 26.7. What a layer costs depends on what the layer before it left in
L2, and only a whole step measures the whole step.

### 8.4 Prefill, and why 262144 cannot be filled at speed

The same call, eight new positions handed to it at once instead of one, at 262144:

| prefill, four lanes | |
| --- | --- |
| eight positions | 883 ms |
| a position | **110.4 ms** |
| so | 36.2 tokens a second |
| filling 262144 this way | 8.0 hours worst case, 4.0 with the average position at half the span |

At full context prefill and decode cost the same, because each new position crosses the same 17 full-span
layers and attends nearly the whole span; the only thing the eight positions share is the launch, and that
is 2.3 per cent of a step. The consequence matters more than the number: a 262144-position cache cannot be
filled from empty at this rate. It has to be built while spans are short, or the 17 full-span layers have
to cost less per position, and nothing done to decode touches this. This is the one part of the budget
where the full-span layers rather than the 51 windowed ones decide what is affordable.

### 8.4a The next bottleneck, and it is prefill batching

Eight positions cost 883 ms against 114.4 ms for one, so prefill is not sharing anything: each position
walks all 68 layer calls on its own activation, and the 18.0 GB of weights is read again for each of them.
That is the same waste the four-lane path removed in the decode direction, one axis over. Four sequences
share one read of the weights; eight positions of one sequence share nothing.

The mechanism is already there and pointed the wrong way. `gemv_nvfp4_k4m` reads the weights once and
multiplies four activation vectors; `layer_res4` hands it the four lanes' residuals. A prefill position
wants the same kernel with eight positions of the *same* lane, and the cache writes want those eight
positions serialised the way `kv_put` already does per position. Until that exists, a 262144-position cache
costs hours to build (§8.4) for a reason that has nothing to do with the span -- 8x the weight traffic, not
8x the attention.

So the ordering of what is left is: batch prefill positions through one weight read first, because it is
worth up to 8x on the one path that now dominates wall-clock -- that is done, and measured in §8.4b; then,
if the attention kernel is to get a third block a multiprocessor, it needs a design that keeps no query in
registers at all -- four shuffles over two positions and three caps over the shipped shape have all been
measured and all lost.

### 8.4b Eight positions through one read of the weights, measured

§8.4a asked for the mirror of §7 on the other axis: four *lanes* already share one read of the
weights, so eight consecutive *positions* of one lane should share one too. This is that.

`gemv_nvfp4_k8m` in `vendor/cuda/shim.c` is `gemv_nvfp4_k4m` with eight activation vectors instead of four:
`rows_per` 16, eight warps, the same chunked-grid walk over `row_base` that walks a tensor taller than
`MAX_GRID * rows_per` rows -- the output head is 202112 rows and one launch does not reach them -- and the
same join of a row's group windows through shared memory in fixed warp order. `layer_res8` hands it the
eight positions' residuals and keeps everything that cannot be shared in position order: the rotation, the
norm, the gate, the adapter step, and the cell write, so position j attends cells 0 to j and nothing else.
`forward_prefill` walks the loop's 68 layer calls once for all eight, 34 in pass 0, 16 core layers each
wearing its own adapter step, 18 in the coda.

The kernel first, on the 184 MB `16384 x 19968` tensor the four-lane test uses (`-k "eight positions
through one pass"`):

| eight columns of 184 MB of codes and scales | | |
| --- | --- | --- |
| eight single-lane passes | 1452 us | 126.7 GB/s |
| `k8m rows 16 / warps 8` | **727 us** | **253.1 GB/s** |
| `k8m rows 8 / warps 8` | 837 us | 219.9 GB/s |
| `k8m rows 32 / warps 8` | 731 us | 251.7 GB/s |

**1.99x**, 90 us a position against 181. The four-lane kernel reads the same tensor in 347 us, so eight
columns cost 2.1x what four cost: per column the wider reduction is free, which is the thing that could
have gone wrong and did not. Parity with the host reference is **4.8e-7** at 512 columns and **4.5e-7**
across five group windows at 19968, so the seven extra sums a row do not move a term either.

Thirteen warps is refused, and it is not a slow number: a 416-thread block of this kernel does not launch
at all. A hundred and twenty-eight activation floats a lane put it past the register file, so eight warps
is the ceiling and the shape sweep is over `rows_per` instead -- the same ceiling §8.1a found on the
attention kernel, arrived at from the kernel that has only a weight read to spend it on.

Then the whole batch, at 262144, one warm-up pass and one timed pass, both prefills in the same run on the
same cache (`-k "timed whole"`):

| prefill, eight positions at 262144 | | |
| --- | --- | --- |
| four lanes, a position at a time | 884 ms | 110.5 ms a position |
| one lane, eight positions batched | **224.6 ms** | **28.1 ms a position** |
| | | **3.94x** |
| so | 35.6 tokens a second | |
| filling 262144 this way | 2.0 hours worst case | 1.0 with the average position at half the span |

Its phases: pass 0 **98.9 ms** for 34 layer calls, the entry 2.4 ms, the core's 16 adapter-stepped layers
**61.0 ms**, the coda's 18 **56.6 ms**, the head 0.7 ms -- 219.5 ms against 224.6 ms measured, so 5.1 ms,
2.3 per cent, is launch and host gaps, the same share the single step carries.

Read against §8.2's fit of ~0.87 ms of fixed cost a layer -- its five weight reads -- the 18.0 GB this batch
reads once is about **59 ms of the 224.6 ms, a quarter**. The other three quarters are the eight positions'
own attention and their own norms, gates and adapter steps, which the batch does not share and only
accidentally amortises: eight adjacent positions read nearly the same cells, so the cache absorbs most of
what eight separate passes would have paid, and 160 ms is what that leaves instead of 400. Making that
sharing explicit is the next lever and not this one -- one attention launch over eight query rows, with the
cell writes still serialised per position, which would read each cell once a block rather than eight times
and take the batch's 544 attention launches down to 68 of the 1088 it makes.

What the arithmetic costs is recorded rather than asserted away. Eight positions in one call against eight
single-position calls, compared per position, each arm on caches of its own, `-k "eight positions
prefilled in one call"`:

| position | worst logit difference | of logits to | argmax |
| --- | --- | --- | --- |
| 0 | 1.22e-5 | 13.6 | same |
| 1 | 9.95e-6 | 19.1 | same |
| 2 | 8.34e-6 | 20.0 | same |
| 3 | 8.23e-6 | 19.6 | same |
| 4 | 2.43e-5 | 18.5 | same |
| 5 | 0.049 | 17.4 | same |
| 6 | 0.055 | 18.5 | same |
| 7 | 0.103 | 18.0 | same |

Eight of eight predictions equal, and the flat-then-step shape is the int8 cell, not the kernel: a residual
that differs by 1e-5 at a leaf crosses a quantization boundary in one code of one cell, the attention that
reads that cell then differs by a whole quantization step rather than by 1e-5, and every later position
inherits it. That is the amplification §8 measures as 8.1e-6 a step becoming 0.063 after six.
Positions 0 to 4 are the arithmetic parity of answering eight columns in one pass; positions 5 to 7 are
that first crossing. The test asserts 8/8 and bounds the worst at 0.15 -- wide enough for a crossing to
land a position earlier, narrow enough that a wrong rotation, a shifted window or a cell written out of
order, any of which moves a logit by order one, fails.

The `-k "four lanes"` filter also picks one measurement probe, `prototype/zz_s4_fourlane_lanes.blood`.
That file is the lane-isolation and position-split check behind section 8.5, it passes, and it is not one
of the seven shipped four-lane tests.

### 8.5 What the four-lane path's numerical agreement actually is

Section 8 asserted the argmax and left four logit differences unexplained. The audit behind this
subsection separates the merge's own arithmetic from everything a chained comparison does around it. It
found one defect, in the harness rather than in the kernel, and the growth law the unexplained numbers
came from.

**First, the comparison itself.** Four lanes in one cache against four single-lane caches can only be
compared if the two sides split positions the same way: a different group count over the same keys is a
different reduction order, and a test that conflates the two measures nothing. Both sides of every test
here are built with `kv_new_sized` at the same capacity, ring and group size -- `(4, 64, KV_RING,
KV_GROUP)` against four `(1, 64, KV_RING, KV_GROUP)` -- and `prototype/zz_s4_fourlane_lanes.blood` walks
all fifty-two layers of each side to check it: layers whose geometry differs, **0**, with 16384-key groups
everywhere, one group per position pass, a 2048-key window and a 2048 ring. The same file checks lane
ownership rather than assuming it: a pattern written per lane at a known position and read back per lane
matches an independent reimplementation of `kv_put`'s quantiser to **0.0**, and two lanes' cells for the
same probe differ by at least **58.98**, so a lane reading its neighbour's cells could not hide inside any
figure below. One lane in a four-lane cache with three parked neighbours agrees with a lane in a one-lane
cache to **0.0**, a sequence run through all four lanes is bit-identical in each (**0.0** between lanes),
and giving that lane three live neighbours instead of parked ones costs it **2.4e-5** -- the merge's
reduction, nothing else. Log: `fourlane-s4-forward-evidence/fourlane-cache-geometry.log` and
`fourlane-lane-separation.log`.

**One layer, both sides from the same state.** Each probed layer starts from the same normed embedding row
on both sides, the sixteen positions its attention can read are written on both sides, and the four lanes
sit at 0, 3, 7 and 11:

| four lanes through one layer against four single-lane layers | |
|---|---|
| worst residual difference, layers 0, 17, 18, 19, 20 and 33 | **1.9e-6 to 6.7e-6** |
| residuals those layers reach | +/-14.0 to +/-41.3 |
| so, in ulp of f32 at that magnitude | 1 to 2 |

The figure is the same at position 11 as at position 0, which rules out the four things that are position
or lane dependent: each lane's rotation table, the per-lane KV caches, the cell addressing, and the lane
index. A lane reading another lane's cells, or a rotation table for the wrong position, would be orders of
magnitude above this. What is left is `gemv_nvfp4_k4m` -- 32-key windows per warp, joined over warps in a
fixed order -- against `gemv_nvfp4_k`, which reduces lane-strided over groups and then through a shuffle
tree: the same f32 products, summed in two orders. There is nothing to fix at that size, and forcing bit
equality would mean giving up the four-lane reduction. Test: `-k 'four lanes through one layer compute'`.

**Chained, that seed grows, and this is what section 8 was looking at.** Pass 0, thirty-four layers, four
lanes at 0/3/7/11, the residual difference after each layer:

| after | lane 0, pos 0 | lane 1, pos 3 | lane 2, pos 7 | lane 3, pos 11 |
|---|---|---|---|---|
| layer 0 | 1.9e-6 | 2.9e-6 | 2.9e-6 | 3.3e-6 |
| layer 18 | 1.2e-4 | 1.2e-4 | 2.7e-5 | 3.4e-5 |
| layer 19 | 1.2e-4 | 1.2e-4 | 4.3e-5 | **2.4e-3** |
| layer 33 | 1.2e-4 | 1.8e-4 | 5.2e-4 | **0.125** |

Lane 3 is the one that runs away, and it starts at layer 19, where the first of its int8 KV cells rounds
the other way: 383 of the 6656 cell words that lane writes across the fifty-two layers differ between the
two paths, and the first differing layer is 19. Lanes 0, 1 and 2 write identical cells across the whole
pass. From that layer the difference grows by 52 over fourteen layers, 1.32 a layer, which is the loop's
conditioning and not a rate the merge sets. A token passes sixty-eight layer calls, so this is the
mechanism by which a 1-ulp seed becomes a logit, and it applies to any two runs of this engine that differ
at all -- including two runs of the single-lane path on different hardware. The committed test prints this
table; the cell count is in `fourlane-s4-forward-evidence/fourlane-growth-probe.log`.

**End to end, the answer depends on what the lanes read, so the state is part of the number.** Sixteen
tokens, all four lanes at position 11, each on an eleven-token context its own path wrote:

| state the lanes read | steps where all four argmax agreed | worst logit difference | logits reach |
|---|---|---|---|
| written by the path that reads it, eleven tokens a lane | **16 of 16** | **0.247** | +/-18.4 |
| nothing but their own sequence, all four at position 0 | 15 of 16 | 0.19 | +/-19.0 |
| a synthetic sawtooth in every layer, lanes at 0/3/7/11 | **0 of 16** | 14.63 | +/-19.0 |

The first row is the state a served lane is in and it is the claim: sixteen tokens, every step agreeing on
all four lanes, a worst logit difference of a quarter of a logit on a range of eighteen. Tests:
`-k 'four lanes predict sixteen tokens'` for the first row
(`fourlane-s4-forward-evidence/fourlane-parity-sixteen-tokens.log`), the audit's probe logs for the other
two (`fourlane-steps-aligned.log` and `fourlane-steps-synthetic.log`). The one
step that differs in the second row swapped two candidates 0.19 apart, which a logit difference of 0.19
cannot separate.

The third row is why the number has to be quoted with its state. A sawtooth prefill -- the same key vector
in every head, every layer, every lane, stepped by a constant per position -- makes the twelve keys in a
lane's context very nearly collinear, so the softmax over positions is nearly tied and which position wins
is decided by ulps. The merge's per-layer cost there is still 1.9e-6 to 6.7e-6; the logits part by 14.6.
That is the state's conditioning, not the merge's arithmetic, and no forward produces that state. It also
means a comparison that reads a degenerate context measures the context.

**The harness defect.** Section 8's table reported 0.043 / 0.298 / 0.314 / 1.36 "on logits capped at
+/-3.92". The cap is twenty -- `LOGIT_CAP` is 20 and `res_softcap` is `cap * tanh(x / cap)` -- and the
logits reach +/-18.0 to +/-19.0 in these runs. And the comparison started every lane on unwritten cells: a
lane beginning at position 11 read eleven cells per layer that no pass had written, so part of the
difference it reported as the merge's was two allocations' contents differing. With each lane's context
written by the path that reads it, the same five-token comparison gives 2.4e-5 / 0.049 / 0.156 / 0.096
with the argmax equal on all four lanes, against 0.024 / 0.359 / 0.391 / 1.298 before -- that is
`fourlane-s4-forward-evidence/fourlane-parity-five-tokens.log` against
`fourlane-baseline-before-context.log`. The test now writes the context first and asserts the bound as
well as the prediction.

**What is not claimed.** Sixteen tokens is the length that was measured. Nothing here says the argmax
agrees at thirty-two or at five hundred, and the residue of this audit is that the parity question for a
long decode is open: what the numbers above establish is that the merge costs one reduction order a layer,
that the loop amplifies any such difference through the int8 KV cell, and that on the states a forward
actually produces four lanes and four single lanes predict the same token for sixteen of them.

The three four-lane tests that carry this section -- `-k 'four lanes through one layer compute'`,
`-k 'four lanes through the loop predict'` and `-k 'four lanes predict sixteen tokens'` -- pass in one
run, with the tables above printed in it:
`fourlane-s4-forward-evidence/fourlane-parity-suite.log`.

### 8.6 One attention launch over eight prefill positions, measured

Section 8.4b left the batch's attention as its largest remaining term and named the lever: one launch
over eight query rows, with the cell writes still serialised per position. This is that, and it is worth
**12.6 per cent of the batch** -- not because there are fewer launches: the launch and host gaps the batch
carries are 5.1 ms of its 224.7 (section 8.4b), so the launch count at its best could have moved a sixth
of the 28.3 ms that moved. Where the rest came from is in the grid.

**What changed.** `kv_attn_partial` takes the positions of one batch as a third grid dimension, so its
grid is (position, group, KV head) and block `b` answers position `npos + b - 1` from its own query row,
one of eight the kernel now takes. The partial a block writes is still (head, group, 130 floats); it is
just addressed with the position in front, so `kv_attn_combine` folds a position's groups into that
position's output exactly as it did, and its grid is thirty-two blocks a position. Both kernels take the
batch width, and a batch of one *is* the launch it was -- grid (1, groups, 2), then thirty-two blocks --
so the decode path's geometry, its reduction order and its arithmetic are untouched. The eight positions'
partials live in a buffer of their own (`part8`), not in a wider `part`, so a single-position pass still
allocates one position's partials and not eight.

**The batch is the fastest grid dimension, and that is where the time came from.** Blocks are dispatched
in `x + gridDim.x * (y + gridDim.y * z)` order, so with the batch in `x` the eight blocks answering one
group of eight consecutive positions are resident together: one group's cells are read from memory once
between them instead of once each. Putting the batch in `z` would have put all of position 0's blocks
ahead of all of position 1's and kept the eight full reads, which is the version that would have
measured the launch count and nothing else. The measured saving per layer says the same thing: 28.3 ms
over the batch's 17 full-span layers is 1.66 ms a layer, and eight sequential reads of a layer's 537 MB
of cells (§8.2) is not 1.66 ms of anything but cache.

**The ring decides where it may be used, and that is not a tuning choice.** A windowed layer's ring holds
exactly its window. Past the ring, every position's window is the *whole* ring, so the seven positions
written after position `j` land in the slots its seven oldest keys occupy: position `j` then attends
seven positions it must not see and misses seven it must. That is a different model, not a rounding, and
no ordering of the writes repairs it, because any later write collides with every earlier position's
window. So past the ring, and only there, a windowed layer keeps the interleaved write-then-attend order
it had. `kv_batch_ok` is what decides, and it refuses a second case: the group count is chosen from the
live span, so a batch whose eight spans would split into different counts cannot be one launch either.

For a linear layer the hoist is exact and needs no argument: position `j` reads `[0, npos_j)`, every
later write lands at or past `npos_j`, and the eight writes are still made in position order. That is
why the parity below moves no digit.

**Launches, counted.** One eight-position prefill is 68 layer calls, 17 of which attend the whole span.

| what it launches | before | after, below the ring | after, at 262144 |
|---|---|---|---|
| cell writes, `kv_put` | 544 | 544 | 544 |
| attention launches, a position | 544 | **68** | 425 |
| attention kernels, partial plus combine | 1088 | **136** | 850 |
| kernels in total | 1632 | **680** | 1394 |

At 262144 the batch starts at position 262136, so the ring has long wrapped and 51 of the 68 calls take
the interleaved path: 17 x 1 + 51 x 8 attention launches. A prefill that has not yet filled the ring --
the first 2048 positions, and every prefill of a fresh cache -- takes one launch on all 68, which is the
8x this section was asked for. Below the ring that is 544 launches and 1088 kernels down to 68 and 136.

**The batch, timed.** One warm-up pass and one timed pass, both prefills on the same cache in the same
run (`-k "timed whole"`), two runs of each state on this host in this session:

| prefill, eight positions at 262144 | before | after |
|---|---|---|
| eight positions, one lane, batched | 224.7 / 224.7 ms | **196.5 / 196.4 ms** |
| a position | 28.09 / 28.08 ms | **24.57 / 24.55 ms** |
| against the four-lane arm, 110.7 / 110.6 ms a position | 3.94x | **4.52x** |
| so, tokens a second | 35.6 | **40.7** |
| filling 262144 this way | 2.0 hours worst case | **1.77**, 0.89 with the average position at half the span |

Its phases, before to after: pass 0, 34 layer calls, 98.98 to **85.62 ms**; the entry 2.37 to 2.37; the
core's 16 adapter-stepped layers 60.92 to **54.27**; the coda's 18 56.64 to **48.39**; the head 0.74 to
0.72. Those sum to 219.7 against 224.7 measured before and 191.4 against 196.5 after, so 5.1 and 5.2 ms
-- 2.3 and 2.6 per cent -- are still launch and host gaps. The change is worth 28.3 ms of the 32.5 the
measured total moved, and it is worth it in the eighteen layers that do not read a ring: pass 0's 8
full-span layers and the coda's 5 are 13.4 ms of pass 0's and 8.2 ms of the coda's.

**What it cost the decode path, measured rather than asserted.** The kernel takes eight query pointers
whether or not the batch uses them, and the query select is three registers it did not have:

| the attention kernel | registers | blocks an SM | one token step at 262144 |
|---|---|---|---|
| before (§8.1a, `fourlane-s4-forward-evidence/regress-s2-split-k8.log`) | 50 | 2 | 114.4 ms |
| after (`fourlane-s4-forward-evidence/prefill-attn-batch-suite.log`) | **53** | **2** | 115.0 ms |

Two blocks a multiprocessor is where §8.1a says the ceiling is and 53 does not move it -- 65536 / (512 x
2) is 64 registers a thread. The 0.53 per cent on a decode step was measured by taking the whole change
out and putting it back on this host in this session, not read across sessions: 114465 and 114334 us
before, 115039 and 115017 us after, and the prefill numbers above are from those same four runs. Three
registers buy 3.5 ms a prefill position and cost 0.6 ms a decode step; that is taken, and this is the
paragraph to read if it ever has to be untaken, because the query pointers are where the registers went.

**Parity, and why it did not move.** The batched path is what the eight-position parity test runs, all 68
calls of it, since it starts at position 0. It reports the numbers §8.4b recorded, to the digit -- 1.22e-5,
9.95e-6, 8.34e-6, 8.23e-6, 2.43e-5, 0.049, 0.055, 0.103, eight of eight argmax equal, worst 0.1026 -- and
that is the claim rather than a coincidence: a position's partials, its group split and the fold over them
are the ones it had a launch to itself. The 0.15 bound and the 8/8 assertion are §8.4b's, unchanged, and
§8.5's account of what eight positions' agreement is and is not stands unaltered. The seven `four lanes`
tests, both `s2 attention split` tests, the sixteen-token test at 16 of 16 and the three S1b scratch tests
pass in the run behind the two logs below.

**What was not built.** The windowed layers' launches past the ring could be had by keeping the seven
slots about to be clobbered aside and resolving each read against them, which puts a branch in the inner
loop of every windowed block. A windowed layer is 2.1 MB of cells and §8.2 measures ~0.15 ms of attention
in it, so the ceiling on that work is a few milliseconds of a 196 ms batch, and it trades a measured 12.6
per cent for an unmeasured one. It is not built, and the ring above is the reason the shipped path does
not need it.

Logs: `fourlane-s4-forward-evidence/prefill-attn-batch-before.log` and `prefill-attn-batch-after.log`,
two timed runs each, same host and same session; `prefill-attn-batch-suite.log` for the tests and for the
kernel attribute line behind the register table; and `regress-s2-split-k8.log` for the fifty registers
this section's fifty-three grew from.

### 8.7 Four lane slots on one schedule, measured

The four-lane forward has no inactive lane: every call writes all four lanes, at the position each one is
given. A server therefore cannot batch "whichever requests are ready" by leaving the other lanes out.
`prototype/glimmer_lanes.blood` is the schedule that fits that shape.

- `Slot` is one request: its prompt, how much of it has been read, the position it writes next, the last
  position it wrote, the tokens generated so far, and its next-token logits.
- `batch_step` runs at most one eight-position prefill chunk — the slot with the most prompt left, through
  `forward_prefill` — and then one four-lane step in which every slot writes exactly one position: its next
  prompt position, its next generated token, or a **replay of the last position it wrote** when its request
  has nothing left to do. The replay is idempotent: same token, same cells attended, same arithmetic, and
  the cell it overwrites already held that result. A lane with nothing to do therefore cannot change what it
  later sees, and it costs only the lane share of a weight read the other lanes were making anyway.
- A prompt with fewer than eight positions left is finished a position at a time in the step. Nothing is
  padded and no token is duplicated to fill a batch.

Measured on the 5090 by `prototype/zz_s7_lane_engine.blood`:

| check | result |
|---|---|
| four requests, prompts of 20 / 11 / 3 / 5 positions, decode 4 / 3 / 1 / 2 tokens | argmax agreed **10 of 10** against each request run alone on its own cache through the single-lane path |
| worst final logit difference | 0.111 (lanes 0.111 / 0.094 / 0.046 / 0.083), inside the 0.156 bound of §8.5 |
| lane parks | 7 of 8 steps: the shortest request finished first and replayed while the others ran, and still answered what it answered alone |
| one slot admitted mid flight, after another was retired | agreed **3 of 3**, worst 0.073, with lanes 1-3 holding positions 14 / 4 / 7 at the moment of admission |
| **the replay across a ring wrap**, at production window geometry: a 2058-position request through a 2048-cell window, with lanes 2 and 3 empty and parked for the whole run | agreed **3 of 3 and 2 of 2**, worst final difference 0.105 and 0.182, long lane ended at 2061 |

The ring wrap was the question worth asking: a windowed layer writes `pos % cap`, so a replay of position
`p` writes the cell that position `p - cap` will later be read from. The test above crosses that boundary
with two lanes parked throughout, and both parked lanes still answer what they answer alone, which is the
measurement the design needed.

**A ceiling found on the way, worth recording.** The first version of this test failed with CUDA error tag
`-3`, and neither memory nor the cache geometry was the cause: `BI_MAX_BUFFERS` in `vendor/cuda/shim.c` is
4096, `BI_ERR_REGISTRY_FULL` is `-3`, and **buffers are never freed**. A test that allocates a reference
cache per request (52 layers x 2 buffers x 4 lanes = 416 a cache) exhausts the table long before the card
runs out of memory — the run that failed was at 16.2 GB of 32.6 GB. The fix is not a bigger table: it is
that lanes are **reused**, which is what a server does anyway and what the test now does. `zz_s7b_probe.blood`
records which geometries allocate, so the next person does not pay for this diagnosis twice.

What this does not claim yet. The transport is unchanged: `serve` still answers one request at a time on a
single cache, so the schedule above is the engine a four-slot server needs, not yet a server with four
sockets. A chunk of eight positions at 262144 costs about 197 ms (§8.4b), and while it runs the decoding
lanes wait, so chunked prefill is interleaved with steps but not yet sliced finer than a chunk. Prefix
reuse, preemption and a step measured with lanes at 8K, 32K and 262144 at once are all still open.

### 8.8 Four lanes served, measured

`glimmer_serve4.blood` is the server the schedule in §8.7 was built for, and `BLOOD_SERVE4_PORT` selects it
from the same binary. One listener, one connection a lane, one `batch_step` an iteration.

Three things it has to get right without threads or a non-blocking accept, and how it does:

- **Admission without stalling the lanes.** `net.set_timeout` on the listener's fd turns `accept` into a poll:
  200 ms when no lane is busy, 5 ms while lanes are in flight, so the wait for a new request never becomes
  the thing the batch is waiting for.
- **One request a lane.** A slot holds the request, the lane's connection fd, when it was admitted and when
  its prompt finished; `-1` is a lane nobody owns.
- **Retirement in completion order.** After each step, every lane whose request is finished writes its
  completion JSON, closes its own connection and is freed for the next admission — while the other lanes keep
  stepping.

Measured on the 5090, four clients launched 150 ms apart (`tools/lanes_client.py`, log
`fourlane-s4-forward-evidence/serve4-four-concurrent.log`):

| observation | value |
|---|---|
| lanes busy at admission | **4 of 4** (`/health` at t = 0.7 to 2.8 s) |
| retirement order | lane 0 (6 tokens, 3.12 s), lane 3 (8, 3.41 s), lane 2 (4, 4.56 s), lane 1 (10, 5.25 s) |
| step time with four lanes and a 200-token prompt chunking in flight | 168 to 174 ms |
| step time with one or two lanes decoding, prompts done | **56.4 to 56.8 ms** |
| KV allocated at four lanes of 262144 | full 7 366 115 328 B + core-only 2 266 497 024 B = **9.63 GB**, beside 19 GB of weights |

The 56.8 ms is the number worth keeping. It is a step at *short* context, where attention is cheap, so it
says the distance to the ~10.6 ms weight-read roofline is not attention: it is the per-layer passes and the
host work inside them, the same loss §8 measured at 262144. Two measurements at opposite ends of the context
range now agree on the cause.

**Head of line, and it is real.** Lane 0 answered six tokens over 3.12 s because lane 1's 200-token prompt was
chunking at the same time: a chunk of eight positions is indivisible here, so four short lanes behind one long
prompt move at the long one's pace. Reported per lane as 5.8 against 17.0 tok/s. The fix is smaller chunks or
a prefill duty cycle, and it is not built.

What is not claimed: responses are written when a request completes, not streamed; there is still no
tokenizer, so a client sends token ids; there is no preemption and no prefix reuse; and a polled accept adds
up to 5 ms of admission latency per iteration.

Credits: a polled accept loop and a connection a request is the shape of llama.cpp's server loop and vLLM's
asyncio frontend (Apache-2.0); the admission and retirement policy is the continuous batching of §8.7.

### 8.9 The weight-read kernel at 14% of peak: 253 to 407 GB/s, and prefill to 22.01 ms a position

§8.4b left the projection at 253 827 MB/s on a card that sustains about 1 790 GB/s: 14% of peak, with rows
8, 16 and 32 all landing inside four microseconds of each other, which said the row tiling was not the
limit. It was not. It was occupancy, and the arithmetic is short.

**The diagnosis, from the kernel's own register count.** `ptxas` for sm_120 puts `gemv_nvfp4_k8m` at **167
registers, 0 spills**: 256 threads x 167 is past the register file for two blocks, so the kernel holds **one
block a multiprocessor, eight warps**. `gemv_nvfp4_k4m` is 80 registers and holds sixteen warps. Measured
rate tracks in-flight bytes and nothing else: k8m 8 warps x 288 B = 2 304 B at 253 827 MB/s; k4m 16 x 288 =
4 608 B at 528 000 MB/s. Doubling what is in flight doubles the rate -- 2.08x measured against 2.00x
predicted. Little's law on the card's latency confirms the shape of the loss: 1 360 warps x 288 B = 383 KB
in flight at 254 GB/s is about 1.51 us of exposed latency, and 4700 cycles a warp-iteration across roughly
322 warp-instructions a lane-row is 15 cycles of stall each, 13% of issue. The weight traffic itself is only
103 to 109 us of the 725. So the ceiling was never bytes; it was warps, and warps were registers.

**The kernel.** `gemv_nvfp4_k8v` in `vendor/cuda/shim.c`, beside the old one and not replacing it until it
won: **four positions a pass** instead of eight, so a lane holds 64 activation floats rather than 128;
branch-free exact UE4M3; `float4` activation loads, 32 vector loads where the old kernel issued 128 scalar
ones. Result: **96 registers, 0 spills, two blocks a multiprocessor, sixteen warps, two rows in flight** --
9 216 B, four times the old kernel. It is still one read of the weights serving eight positions, because the
two four-position passes of a tile happen in the same block.

**Measured** on the same 184 025 088-byte tensor, 4 repetitions an arm, same run, log
`fourlane-s4-forward-evidence/prefill-k8v-occupancy.log`:

| arm | time | rate | of peak |
|---|---|---|---|
| eight single-lane passes | 1456 us | 126 390 MB/s | 7% |
| `k8m` rows 16 / warps 8 (before) | **726 us** | 253 478 MB/s | 14% |
| `k8m` rows 32 / warps 8 | 732 us | 251 400 MB/s | 14% |
| `k8m` rows 8 / warps 8 | 837 us | 219 862 MB/s | 12% |
| `k8v` rows 16 / warps 8 (after) | **457 us** | 402 680 MB/s | 23% |
| `k8v` rows 32 / warps 8 | 452 us | 407 135 MB/s | 23% |
| `k8v` rows 8 / warps 8 | 461 us | 399 186 MB/s | 22% |

Rows 16 is what the engine calls: the three shapes are inside 9 us of each other, so the shared partial
table depth is not worth trading against the larger footprint of 32.

**It is correct, and the test that says so tests the kernel that ships.** The eight-positions-against-eight-
single-passes agreement test now drives `k8v`: worst **4.4703484e-7** against an independent dequantising
reference, the same order as the 4.7683716e-7 the replaced kernel scored. One caller changed
(`dev_matvec_into8` in `glimmer_resident.blood`); the signature is the old one's, so nothing else moved.

**End to end, one eight-position prefill at 262144, A/B by kernel alone** (log
`fourlane-s4-forward-evidence/prefill-k8v-batch.log`):

| | before | after |
|---|---|---|
| batched prefill, 8 positions | 196 548 us | **176 056 us** |
| ms a position | 24.55 | **22.01** |
| against the unbatched arm (110.94 ms a position) | 4.52x | **5.04x** |
| pass 0 | 85.62 ms | 75.48 ms |
| core | 54.27 ms | 49.45 ms |
| coda | 48.39 ms | 42.95 ms |
| decode step at 262144, four lanes | 115 005 us | 115 005 us |

The decode row is the honest part of the table: **decode did not move**, because a four-lane step reads the
weights through `gemv_nvfp4_k4m`, which is 80 registers and already holds sixteen warps. This kernel is a
prefill lever, not a decode one. The projection fell by 1.59x and the batch by 1.12x, which is the same
fraction §8.4b's sweep predicted: 28.7 ms of a 196.5 ms batch was never the projection, and still is not.

**What is left in this kernel.** 407 GB/s is 23% of peak, not 100%. The fourfold increase in what is in
flight bought 1.59x, not 4x, so the remaining loss is no longer in-flight bytes: it is the 32 sectors a warp
load touches to use 128 B of the 1024 it fetches, which is L1/L2 work at a fixed cost a pass. Getting past
that needs the activation staged once in shared memory for the whole block rather than gathered per warp,
which is what llama.cpp's `mul_mat_q` does and what §8.4a's shape sweep could not reach at 128 floats a
lane. At 64 floats a lane the block has the registers for it now. Not built, and not claimed.

### 8.10 Text, not token ids: the tokenizer the pack was already carrying

Every measurement in this document was made with `{"tokens": [954, 7963, 323]}` because the engine had no
tokenizer. The pack had one the whole time, and the index says so without opening a weight:

| section | bytes | what it is |
|---|---|---|
| `tokenizer/vocab.json` | 4 442 420 | 202 048 token texts |
| `tokenizer/merges.txt` | 5 431 037 | 439 802 merges |
| `tokenizer/token_type.json` | 606 144 | 200 000 normal, 2 048 control |
| `tokenizer/chat_template.jinja` | 17 035 | not read here |
| `tokenizer/tokenizer.json` | 703 | the spec: `"model": "gpt2"`, bos 200 000, eos 200 001, pad 200 018, and the GPT-4o pretokenizer pattern |

`glimmer_tokens.blood` loads those two tables and nothing else: 202 048 token texts in one arena, and the
439 802 merges hashed by packed id pair so `encode` costs one lookup a candidate pair. Ids 0 to 255 are the
256 GPT-2 byte symbols in order, which makes the byte-to-codepoint map closed form rather than a table.

Measured, four tests, all passing (`--release`, log `fourlane-s4-forward-evidence/tokenizer-tables.log`):

| test | result |
|---|---|
| tables match what the pack states | 202 049 token offsets, 439 802 merges, 256 byte symbols |
| decode of a known id list | `[954, 7963, 323]` -> `"The capital of"`, the fixture `glimmer_parity.blood` has used all along |
| encode then decode, plain ASCII | all 23 cases round-trip |
| encode against hand-computed ids | all cases match |

That first decode line is the one that matters: the ids every earlier table in this document was measured
on are the ids of readable text, so a client can now send text.


**The server takes text now.** `glimmer_serve4.blood` loads the tokenizer once at startup and accepts
`{"text": "..."}` as well as `{"tokens": [...]}`; a completion carries both the ids and their decoded text,
so a client can read an answer and a benchmark can still read ids. Baseline behaviour is unchanged when the
pack has no tokenizer sections: the token path serves and the health line says `"tokenizer": "missing"`.

Six tests guard the parts that are easy to get wrong, all passing:

| case | answer |
|---|---|
| neither `text` nor `tokens` | 400, not a hang |
| both | 400, and refused before the tokenizer is consulted |
| `text` with no tokenizer loaded | 501 naming the token path, not a crash |
| a `text` value that contains the words `"tokens":` | one field, not two |
| `\uXXXX` escapes, which a Python client sends | decoded, surrogate pairs included |
| generated text in a completion body | escaped, so the body stays parseable |


**What is not claimed.** `encode` is exact for ASCII and for the byte-level cases the tests cover; non-ASCII
grouping is exact for letters and may differ from a reference implementation for punctuation and emoji,
because the pretokenizer is reimplemented rather than linked. The chat template is not rendered: a prompt is
text, and turning a conversation into one is a later step. The server still answers when a request completes
rather than streaming.

### 8.11 The context sizes a user runs, and two hypotheses that died on measurement

Every figure above 8192 positions needed a two-hour cache fill, so the spans that decide a working day were
not on record. `zz_s7c_span.blood` puts them on record by **placing** four lanes at the last position of a
cache allocated at the span rather than filling it: a step's cost is set by the positions a lane attends and
the layers it walks, not by what the cells hold, which is why `zz_s5_262k.blood` gets its 262144 figures in a
minute. Measured, `--release`, shipped geometry (`kv_new_four_lane`, 1024/64 groups):

| span | decode step, four lanes | tokens/s | chunk, 8 positions | ms a position | tokens/s | phases (pass 0 / entry / core / coda / head) |
|---|---|---|---|---|---|---|
| 8192 | **85.66 ms** | 46.70 | 100.28 ms | 12.54 | 79.8 | 44.41 / 0.80 / 29.45 / 23.53 / 0.73 |
| 32768 | **85.67 ms** | 46.69 | 105.64 ms | 13.20 | 75.7 | 47.06 / 0.79 / 30.84 / 25.19 / 0.73 |
| 262144 | **110.24 ms** | 36.29 | 166.36 ms | 20.79 | 48.1 | 75.57 / 0.83 / 45.14 / 43.05 / 0.73 |

**The decode row is flat from 8192 to 32768: sixteen times the context, 0.01 ms of difference.** That single
fact rules out attention and context as the cost of a short-range step, and it is what made the two
hypotheses below worth killing rather than arguing about.

The fill column this file prints is **derived**, not measured: 102.7 s, 432.7 s and 5 451 s at the per-position
rate above, which is the worst case because the eight positions timed are the ones nearest the end of the
cache. A first attempt drove a real fill through `run_slots` and was still inside one GPU-bound
synchronisation after 33 minutes at 8192 positions with no host progress, so it was killed rather than
debugged. No time-to-first-token here is claimed as measured.

**Hypothesis one, dead: it is the launches.** 68 layer calls issue about 1 900 elementwise launches a step, so
a launch cost of 10 to 15 us would explain the whole gap. `zz_s7e_launch.blood` issues exactly that chain for
four lanes and 68 layer calls: **1 904 launches, 3 052.9 us, 1.60 us a launch, 3.6% of the step.** Batching
four lanes into one launch would save at most 2 ms of 85.7. Not built, and not worth building.

**What the arithmetic leaves.** The step reads 19.27 GB once. `gemv_nvfp4_k4m` moves a single 184 MB tensor at
**528 GB/s** in isolation (§8.7), which would be 36.5 ms; the step takes 85.66 with 3 ms of launches and a few
of attention, so the products as the engine issues them run at about **247 GB/s**. The kernel is not the same
shape here: a layer issues five products of different (rows, cols) rather than one fat rectangle, and a thin
product leaves SMs idle however fast its bytes move. That is the next measurement, shape by shape, and it is
the largest single item left in a step.

### 8.12 Where a step really goes: the five products measured, then a profiler

§8.11 left an unexplained ~49 ms in an 85.66 ms step. Two candidate explanations were measured and both
failed, and the third was found with `nsys`.

**The products are not the loss.** `zz_s7f_shape.blood` measures `gemv_nvfp4_k4m` at the five shapes a layer
actually issues, cold (each arm preceded by a 150 994 944-byte flush whose own cost is subtracted), and at
rows 8, 16 and 32:

| product | rows x cols | bytes | tiles | rows 8 | rows 16 | rows 32 |
|---|---|---|---|---|---|---|
| attn q\|gate\|k\|v | 8704 x 6656 | 32 587 776 | 544 | 416 GB/s | 406 | 439 |
| attn output | 6656 x 4096 | 15 335 424 | 416 | 474 | **527** | 376 |
| ffn gate | 19968 x 6656 | 74 760 192 | 1 248 | 444 | **545** | 507 |
| ffn up | 19968 x 6656 | 74 760 192 | 1 248 | 443 | **545** | 506 |
| ffn down | 6656 x 19968 | 74 760 192 | 416 | 526 | **584** | 412 |
| head (G_OUTPUT) | 202112 x 6656 | 756 707 328 | 12 632 | 444 | 535 | **576** |

A layer's five products are **511.6 us cold at rows 16, 532 GB/s**, and 68 layer calls plus the head is
19 266 564 096 B -- the 19.27 GB a step reads -- which at that rate is **36.2 ms**. The suspicion that thin
products idle the SMs is only partly right: 416 tiles against 340 resident slots is 1.22 waves and does pay a
second wave, yet attn output still reaches 527 GB/s and ffn down 584. Rows 16 is right for every product but
the head, which prefers 32. **The step is not the GEMV, and this table is the end of that line of enquiry.**

**The profiler, on one step and one chunk at context 8192** (`nsys stats --report cuda_gpu_kern_sum`, capture of
`zz_s7c_span.blood` at a single span):

| kernel | share of GPU time | instances | avg | median | max |
|---|---|---|---|---|---|
| `kv_attn_partial` | **40.0%** | 4 182 | 119.8 us | 25.7 us | 4 213 us |
| `gemv_nvfp4_k8v` | 25.8% | 2 040 | 158.5 us | 203.0 us | 232.7 us |
| `gemv_nvfp4_k4m` | 17.0% | 2 082 | 102.5 us | 126.0 us | 227.1 us |
| `res_norm` | 6.9% | 19 686 | 4.4 us | 4.4 us | 5.5 us |
| `kv_attn_combine` | 1.9% | 4 182 | 5.7 us | 4.4 us | 70.1 us |
| `res_lora_a` | 1.8% | 2 304 | 9.9 us | 10.1 us | 30.4 us |
| `kv_put`, `elem_add`, `elem_silu`, `res_qk`, `res_gate`, `res_copy` | 0.3 to 0.8% each | | | | |

**Attention is the largest single cost of a decode step, ahead of reading the weights.** That is the opposite
of what §8.11's flat decode row suggested, and the resolution of the paradox is the point: the step is flat
from 8192 to 32768 because 51 of its 68 layer calls are capped at a 2 048-position window and cost the same at
any context. Attention being "free at short context" was wrong; it is *constant* at short context, and the
constant is roughly half a step.

The shape of the cost says the decomposition is the suspect, not the arithmetic: about 272 attention calls
produced 4 182 launches, roughly fifteen a call, at a median of 25.7 us each, for a fixed 2 048-cell problem
that four query rows should walk in a few microseconds. §8.6's group count is chosen from the live span, which
is right for a full-span layer and leaves a windowed layer with the parallelism of a span it does not read.

**What the whole step now adds up to** at 8192: 36.2 ms of products + ~45 ms of attention, launches and
elementwise, of which the elementwise chain is measured at 3.05 ms over 1 904 launches (§8.11). Attention is
the target, and it is a launch-decomposition and occupancy problem, not a bytes problem.

### 8.13 The row loop was not the bound: three register-neutral fixes, 532 to 600 GB/s

§8.12 closed the GEMV line of enquiry at 532 GB/s and pointed at attention. This section reopens it once,
because the reason given for stopping was wrong in a way worth recording: the kernel was assumed to be short
of bytes in flight, and it was short of *instructions issued per row*.

**The unroll that did not test the hypothesis.** `gemv_nvfp4_k4p` and `gemv_nvfp4_k4q` fetch four and eight
rows of codes and scales into registers before consuming any, taking in-flight bytes a warp from 288 to 1152
and 2304. Both came out **slower**: 450.5 and 451.9 GB/s against k4m's 532.8. The unroll costs about twelve
registers, which takes a 256-thread block from three resident blocks to two, so 24 warps of one row became
16 warps of four rows. In-flight bytes rose and warps fell, and the two moved in opposite directions. The
hypothesis was not tested; it was confounded by occupancy.

**The kernel that isolates it.** `gemv_nvfp4_k4r` keeps k4m's exact shape -- one row in flight, `rows_per` 16,
eight warps, the same chunked-grid row walk and the same shared-memory join of a row's group windows, so the
reduction order is untouched -- and changes only what costs no register worth counting:

1. the code load becomes one `LDG.64` as a `uint2`, where k4m issues two `LDG.32` because a `u32 *` proves only
   four-byte alignment while the address is eight-byte aligned by construction (`gg << 3`): one scoreboard
   entry a row instead of two, for the same bytes;
2. the scale is decoded by `ue4m3b`, exact in the bit pattern (§8.9 proves it over all 256 byte values), where
   k4m runs `ue4m3`'s loop of up to fifteen dependent multiplies that diverges across a warp and sits on the
   row's critical path;
3. the row three ahead is prefetched into L2. No register destination, so no occupancy query can see it.

**Measured**, cold, each arm preceded by a 150 994 944-byte flush whose own cost is subtracted, rows_per 16,
eight warps:

| product | rows x cols | bytes | k4m us | k4m GB/s | k4r us | k4r GB/s |
|---|---|---|---|---|---|---|
| attn q/gate/k/v | 8704 x 6656 | 32 587 776 | 80.480 | 404.9 | **69.256** | **470.5** |
| attn output | 6656 x 4096 | 15 335 424 | 29.704 | 516.3 | **25.631** | **598.3** |
| ffn gate | 19968 x 6656 | 74 760 192 | 136.546 | 547.5 | **121.543** | **615.1** |
| ffn up | 19968 x 6656 | 74 760 192 | 136.785 | 546.6 | **121.876** | **613.4** |
| ffn down | 6656 x 19968 | 74 760 192 | 127.404 | 586.8 | **115.519** | **647.2** |
| head (G_OUTPUT) | 202112 x 6656 | 756 707 328 | 1410.162 | 536.6 | **1244.257** | **608.2** |
| flush | 16384 x 16384 | 150 994 944 | 270.613 | 558.0 | **236.353** | **638.9** |

A layer's five products: **510.92 us cold at k4m, 453.83 at k4r**, 532.8 to **599.8 GB/s**, and 68 layer calls
plus the head (19 266 564 096 B read once) is **36.15 ms at k4m against 32.10 at k4r**. No shape regresses:
the smallest gain is attn q/gate/k/v at 16.2%, the largest ffn down, which is 9.3% of its time for 10.3
points of rate.

**Bit-identical.** `zz_s7h_pipe.blood` runs both kernels on 48 x 6656 at `rows_per` 16 and compares the whole
48 x 4 output: **0 of 384 words differ from k4m, worst difference 0.0**. The three fixes change when bytes
arrive, never the arithmetic or its order, so the four-lane parity in §8.5 carries over unchanged.

**In the step.** With `dev_matvec_into4` calling k4r:

| span | step before | step after | aggregate tokens/s |
|---|---|---|---|
| 8192 | 85.66 ms | **83.67 ms** | 47.80 |
| 32768 | 85.67 ms | **83.54 ms** | 47.88 |
| 262144 | 110.24 ms | **107.99 ms** | 37.04 |

A step's phases at 8192 after the change: 37.47 / 0.39 / 22.91 / 20.80 / 1.56 ms.

**The gain is smaller than the kernel's, and the reason matters.** 12.6% off a 36.15 ms product budget is
4.05 ms; the step moved 1.99 ms. In a cold sweep the weights come from HBM, and the prefetch converts latency
into overlap. In a real step the four lanes have just read the same tensors one layer ago and much of the
layer is already in L2, so there is less latency left for the prefetch to hide and the L2 hint has less to
convert. The 2.0 ms is what is real in the step; the 32.10 ms is what the kernel does when the cache is cold.

**What k4r's remaining 40% is.** The row loop's cost per row per lane is now 2 LDG (8 B of codes, 1 B scale),
**16 shared-memory table lookups** for the e2m1 magnitudes, and **64 FP32 FMA** against the four activation
vectors. That is about 7.1 FMA per byte of weight data, and at 600 GB/s it is 25.5 TFLOPS -- a quarter of the
card's FP32 pipe -- while the LDS traffic for a 16-entry table with 32 lanes reading it randomly is where the
rest goes. Since in-flight bytes bought nothing and occupancy is already three blocks, the next lever is the
instruction count of the inner loop, not the bytes: either a bit-exact decode of e2m1 that avoids the shared
table, or stashing the activation tile in shared memory to free the 64 registers it occupies and so pay for a
deeper unroll out of the register file's spare room. Both are written up in `GEMV-LDS-BRIEF.md`.

**Recorded so it is not retried:** four and eight rows in flight are slower than one, and the reason is
occupancy, not the idea.

**Prefill is unchanged**, because it reads weights through `gemv_nvfp4_k8v`, which already had `ue4m3b` and
16-byte activation loads. Chunk rates are the same 12.45 / 13.10 / 20.65 ms a position as §8.11.

**A units bug in the probe's own summary line**, kept rather than hidden: `zz_s7h_pipe.blood` prints the
68-call total as `34742.492 ms` where it is 34.74 ms -- the per-layer microsecond figure is being multiplied as
if it were milliseconds. The correct values are the ones in the table above.

**Credits.** The prefetch distance and the idea of hinting the next row's weights into L2 come from llama.cpp's
`mul_mat_vec_q` / `mmvq_prefetch_l2` (MIT); the 64-bit packed weight load is the same idea as llama.cpp's
`block_q4_0` loads and vLLM's marlin decode (Apache-2.0). The branch-free `e4m3` decode is ours, proven in
§8.9, and it is the one change here that came from this project's own measurement rather than from another
engine's design. Nothing is copied: `shim.c` emits its own CUDA and `PROVENANCE.md` governs.

### 8.14 Buying warps does not pay either: two passes of two positions, and the bound that is left

§8.13 closed with the claim that k4r's remaining 40% is the row loop's instruction count and that the two
candidate levers were a bit-exact decode of e2m1 without the shared table, or freeing the 64 activation
registers. A rate model fitted on the kernels measured so far sharpened that into a prediction worth testing:
with `R(W) = 1873 GB/s * W / (W + 51)` fitting k8m's 254 GB/s at 8 warps and k4m's 528 at 24, and predicting
k4p's 450 at 16, the whole gap to the card is `Wh = 51` warps' worth of exposed latency, and 40 warps would be
823 GB/s. Two kernels were built to reach 40 warps. Both are slower than k4r.

**The idea.** k4r holds all four activation vectors live across the row loop -- `a0[16]` to `a3[16]`, 64 of its
80 registers -- so `65536 / (80 * 32) = 25.6` warps is a hard ceiling and the kernel sits at 24. `gemv_nvfp4_k4s`
keeps two of them instead: the row block is walked twice, two positions a pass, which should put a block near 48
registers and 40 warps. The price is that a row's codes are read once per pass.

**Measured, same instrument, cold, rows_per 16, eight warps:**

| kernel | a layer | 68 calls + head | rate |
|---|---|---|---|
| k4m (row loop as it was) | 514.86 us | 36.43 ms | 528.7 GB/s |
| k4p (four rows in flight) | 605.80 us | 42.88 ms | 449.3 GB/s |
| k4q (eight rows in flight) | 607.92 us | 42.84 ms | 447.8 GB/s |
| **k4r (LDG.64, ue4m3b, prefetch)** | **452.16 us** | **31.99 ms** | **602.0 GB/s** |
| k4s (two passes, two positions) | 478.63 us | 35.17 ms | 568.7 GB/s |
| k4t (two passes, rolled, `__launch_bounds__(256,4)`) | 497.34 us | 35.17 ms | 547.3 GB/s |

Both new kernels are **bit-identical to k4m**, 0 of 384 words differing, which is the one thing the split
bought: the arithmetic of a position does not care which pass computes it. The pass split is free; the warps
it was supposed to buy are not there.

**Why k4s lost.** It beats k4m, so the split is not itself harmful, but it lands at 568.7 where the model
predicts 823 if the warps had risen. They did not: with the half loop unrolled the compiler hoists the second
pass's activation loads into the first and holds all four vectors live regardless of the source's intent. The
kernel paid the doubled code read and kept the register wall.

**Why k4t lost worse.** k4t forces the budget instead of hoping for it: the half loop is rolled with two
selects so only 32 floats can be live, and `__launch_bounds__(256, 4)` caps the kernel at 64 registers, four
resident blocks, 32 warps. It came out **slower than the unforced version**, 547.3 against 568.7. The cap is
paid for in spills, and eight extra warps do not repay it. That is the useful half of the result: the register
wall is real, but it cannot be bought by giving up registers.

**The one shape where the extra warps do show.** On the flush rectangle (16384 x 16384, the widest columns of
any shape a layer issues) k4s and k4t both beat k4r: 651.6 and 634.3 GB/s against 634.3 and k4m's 557.9. That
is the shape where the chunk loop runs longest and the activation loads amortise over the most rows, so it is
consistent with the model rather than against it.

**What this leaves.** Four experiments have now been run on one axis -- more bytes in flight (k4p, k4q) and
more warps (k4s, k4t) -- and every one loses to k4r. The kernel is bounded by the row's dependency chain and
the only ways to attack it are to pay for it outside the register file: a multi-stage `cp.async` ring of codes
and scales, which buys depth with shared memory instead of registers, or removing the 16 shared-memory table
lookups a row that sit on the same critical path. Both are ranked in `GEMV-LDS-BRIEF.md` as E2 and as the
rejected-but-reconsiderable table removal, and both are now measured against a reference the negative results
have made more informative, not less: k4r at 600 GB/s is the number any of them has to beat.

**The cost of finding this out** was two kernels and two sweeps, and it is recorded because the rate model is
persuasive enough that it would otherwise be re-derived and re-tried from scratch. The model's own prediction
for k4r is right to within a percent; what it does not say is that the warp count is not a dial that source
code can turn.

**Credits.** The two-pass structure is `gemv_nvfp4_k8v`'s own, one size down. `__launch_bounds__` with a
minimum-blocks argument is standard CUDA, used here the way CUTLASS uses it to pin an occupancy target
(BSD-3). The rate model and the cookie of the four failed arms are ours.

### 8.15 Frames: Server-Sent Events, the seam, and a 404 that was swallowing every request

The engine had no way to answer before it finished. `decide4` admitted a request, `batch_step` ran it to
completion, and one JSON body followed. That is why the answer to "can I use the model now" was no: a chat
client wants its first token, not its last.

**What streaming is.** `"stream": true` turns the reply into Server-Sent Events. The lane writes the head
(`200 OK`, `text/event-stream`, `Cache-Control: no-cache`, `Connection: keep-alive`, no `Content-Length`)
the moment it is admitted, so the client owns a socket before the model has run once; then one frame per
step, written after the step that produced it and before the next step begins. The non-streaming path is
untouched: the same `completion_json4`, one `write_all`, one `Connection: close`.

**Where the seam is.** Not on the socket and not on the token: on the *step*. `batch_step` returns every
lane's `out`, so a streaming lane's new text is whatever its whole detokenisation has gained since the last
frame. The alternative — a per-token callback from inside the forward — would need the forward to know which
lane is streaming, which is the one thing the loop deliberately does not carry.

**A delta never splits a character.** Detokenising the whole reply each step and sending the bytes beyond
`sent` would eventually cut a multi-byte character in half, and a client would render a replacement glyph for
one frame before the rest arrived. `utf8_whole4` walks back at most four bytes, finds the last lead byte, and
holds the incomplete tail for the token that completes it. The test that pins this splits a two-byte `é`, a
four-byte emoji, and a whole character followed by half of the next.

**`TCP_NODELAY`.** A frame is 45 to 60 bytes, and Nagle would hold it for the acknowledgement of the last
one, turning a 52 ms cadence into a stack of 100 ms stalls. `bi_srv_nodelay` is ten lines of `setsockopt` in
`vendor/net`, named in `package.blood`'s pinned list, exposed as `net.nodelay`, and set once at admission.

**Measured**, server on `BLOOD_SERVE4_PORT=8477`, one client, a three-token prompt, `max_tokens: 10`, log
`fourlane-s4-forward-evidence/stream-sse-e2e.log`:

| | streamed | whole body |
|---|---|---|
| head / first byte | **0.000 s** | 0.674 s |
| first token | **0.273 s** | 0.674 s |
| frame cadence | **52 ms** | -- |
| last token, `[DONE]` | **0.741 s** | 0.674 s |
| reads on the wire | 11 | 1 |
| step time | 49.3 ms | 49.3 ms |

The reply is `the province of Alberta, Edmonton is a city of` — real text from the real pack, and the
detokeniser's own output, since a frame carries what the body would have carried by then. A second run with
`max_tokens: 6` gave first frame 0.206 s, cadence 52 ms, `[DONE]` at 0.467 s, 466.4 ms and 19.16 tok/s.

The honest reading: streaming does not make the reply faster, it makes the first useful byte arrive at 40% of
the time the whole reply takes, and a longer reply widens that gap because the cadence is the step time.

**A client that hangs up costs one step.** A frame reports whether it landed; a lane whose write fails is
closed and retired inside the same flush loop, so a disconnect at position 3 of a 64-token request frees the
lane instead of decoding 61 more tokens nobody will read. Measured: three frames read, socket closed,
`lane 0: client gone mid-stream, lane freed`, `/health` at `lanes_free: 4` half a second later, and the next
stream ran to `[DONE]` at 0.467 s.

**The 404.** This is the part worth reading twice. While proving the streaming path end to end, every
`POST /v1/completions` answered `404 Not Found` — `{"error":"no such route"}` — on a server whose `GET
/health` and `GET /v1/models` both worked. Commit `57851653` ("A client can send text") had rewritten the
token path into a `match text_field4(body)` whose arms *are* the answer, and dropped the `return` in front of
it, so `admit4`'s `.Admit` was computed and thrown away and execution fell through to the function's final
`404`. The refusal arms return explicitly, so every test that existed passed: the suite had tests for a
missing prompt, for both prompts, for text without a tokenizer — all refusals — and none for a request that
should have been admitted. The four-lane server had not served a request since that commit, and §8.8's
measurements predate it.

Found by reproducing the live 404 in a unit test built from curl's exact bytes, then instrumenting `decide4`
to put its own booleans in its own 404 body: `is_post true, path length 15 of 15, content_length 40` — the
branch was entered and its value discarded. Fixed by returning the match. Three tests were added that a
refusal-only suite cannot have: a tokens request is **admitted** with the prompt, `want`, `stream`,
`temperature` and `seed` it asked for; the `stream` flag arrives at the lane; and a full server refuses with
`503` before it parses. `glimmer_serve4.blood` is 11 of 11 passing.

**What this does not claim.** The finish reason is always `length` — the pack carries no end-of-text id, so
the engine cannot stop early and nor can a stream. There is no per-token backpressure: the write is on the
step's path, so a client that stops reading stalls the batch, which is the same head-of-line cost §8.8
records for a chunk of prefill. The detokenisation is whole over the reply each step, quadratic in the reply
length and cheap at the few thousand tokens a lane produces. Keep-alive is not reused between requests, and a
`cancel` is a closed socket rather than a protocol verb.

**Credits.** The SSE envelope — `data: {...}` frames, a `delta` object, and the `data: [DONE]` sentinel — is
vLLM's serving shape (Apache-2.0, `vllm/entrypoints/openai/serving_completions.py`). Holding an incomplete
UTF-8 tail back until the next token completes it is what SGLang's detokenizer does (Apache-2.0). Setting
`TCP_NODELAY` on a small-frame stream is standard practice, and llama.cpp's `server` does it for the same
reason. None of the code here is copied from any of them; the seam — a step, not a token — is this
repository's own.

### 8.16 A rate instead of a modulo: what a prefill chunk costs a decoding lane, measured live

§8.8 measured four lanes served and called the head-of-line cost by its name: a step that carries a prefill
chunk is a step no decoding lane gets a token in. It left the schedule at "a chunk in every iteration that can
carry one, given to the longest prompt", which is duty 1 with `MostRemaining`. This section is what happens
when that is replaced by a rate, measured through the server rather than inside a test, and then by a rate the
engine chooses from what it has measured.

**How it is measured.** One arm per server start, four streams over SSE on `127.0.0.1:8477`, all through
`ab_stream.py`: three lanes with 12-position prompts asking 64 tokens, admitted 0.4 s apart, then a lane with a
200-position prompt asking 4 — admitted last, so its prefill lands on three lanes that are already waiting for
tokens. What is recorded is each frame's arrival, so a gap is one lane's own inter-token delay as a client
feels it, not a step time divided by four.

| arm | lane 1 mean gap | lane 2 | lane 3 | long prompt filled |
|---|---|---|---|---|
| duty 1, most remaining — the schedule as it was | 81.7 ms | 81.8 ms | 80.5 ms | **4379 ms** |
| duty 4, least recently served — the shipped default | **70.0 ms** | 71.4 ms | 72.8 ms | 6087 ms |
| adaptive, target 72 ms | 70.0 ms | 71.4 ms | 72.8 ms | 6085 ms |
| adaptive, target 56 ms | **58.4 ms** | 58.5 ms | 58.5 ms | 6480 ms |

The before arm's gaps are worth reading as a sequence rather than a mean: 30 consecutive 134 ms waits while the
long prompt fills, against 53 ms either side of it. That is not a slow card, it is one lane's prompt being read
in the same steps that three other lanes need to emit in.

**Why 1.14x and not 1.72x.** The in-process test (§8.8, `zz_s7d_fair.blood`) prices the same policy at 128.8 →
74.7 ms, 1.72x, on its own cold caches and its own 174 ms chunks. Live, the arithmetic is different and checkable:
a chunk-free step is 49.7 to 53 ms and a chunk adds 81 ms, so with one chunk in four the mean gap is
`(3 * 53 + 134) / 4 = 72.5 ms`. The measured 71.4 is that number. The floor at duty 4 is therefore 72.5 ms and no
policy can beat it; only a larger duty moves it, and each step of duty trades the fill for the wait.

**The rate, chosen from measurement.** `BLOOD_SCHED_TARGET_MS` (default 72) states the promise instead of the
rate: no decoding lane waits more than that between its own tokens, while a prompt is filling. The duty follows
from two costs the server already times, the plain step and the chunk's extra over it: one step in `d` carries a
chunk, so the mean is `step + extra / d`, and holding that at `target` needs `d >= extra / (target - step)`.
Clamped to [1, 32]. The engine's own log, at a 72 ms target and then at 56 ms, same 200-position prompt:

```
  schedule: duty 4 -- a chunk costs 80717330 ns over a plain 49706486 ns step      (target 72)
  schedule: duty 14 -- a chunk costs 81096477 ns over a plain 50015279 ns step     (target 56)
```

80.7 ms of chunk over a 49.7 ms step against 72 ms leaves 22.3 ms to absorb it, so 3.6 and four steps; against
56 ms it leaves 5.8 ms, so 14. That is the whole rule, and it is why the target holds at 58.5 ms when asked for
56: the achieved mean is the promise plus the ceiling.

**What the tighter promise cost.** The long prompt's fill 6085 → 6480 ms, +6%, not the 3.5x the duty alone
suggests, because the gate only holds prefill back *while a lane is decoding*: once the three short lanes have
finished there is nothing to protect, and the remaining 19 chunks run back to back. The gate is a protection for
a waiting lane, not a throttle on prefill.

**The cold first chunk.** The first table's adaptive arm was run before the measurement was guarded, and its log
says what happened: the process's first chunk cost 217 ms against a steady 84, because that is the first-call
cost §8.4b records, and charging it in full set duty 10 for one interval (three lanes at 134 ms, once). The rule
now ignores a chunk that has no plain step to be measured against, and smooths a quarter at a time, so the same
run settles at duty 4 with no excursion.

**What this does not claim.** The guarantee is a lane's *mean* wait while another prompt fills; the worst single
gap is one chunk wide, 135 ms, and is not reduced by any duty. A prompt's own fill time is bounded only by the
cap of 32, so a very long prompt against a live decoder is slow by design. With every lane filling there is no
protection and none is due. Nothing here was measured at a 262K span: at §8.6's 20.65 ms a position a chunk is
165 ms, which the same rule turns into a larger duty without being asked, and that is arithmetic, not a
measurement.

**Tests.** The in-process three-arm test `zz_s7d_fair.blood` passes and prints both the fault and the bound:
chunks under a waiting lane 10 before, 3 rate, 3 after; smallest gap between two of them 1 step before and 4
either way at duty 4; mean gap 128.8 → 74.7 ms, asserted at 1.5x. Its assertion on total chunked steps was
wrong and is now counted over chunks a lane was actually waiting through: after the short lanes finish, the gate
opens every step by design, so a total-step ratio punishes the tail instead of measuring the starvation.
`glimmer_serve4.blood` is 12 of 12, with a new test that pins the arithmetic of `duty_for` at four cost pairs,
including the 262K one a fixed duty cannot serve.

**Credits.** Limiting prefill by a token or time budget so a decoding lane's inter-token latency is held is
vLLM's chunked prefill and its scheduler (Apache-2.0, `vllm/v1/core/sched/scheduler.py`), which carries an
explicit prefill-chunk budget against a latency target, and SGLang's scheduler (Apache-2.0) does the same for
RadixAttention batches. Serving the least recently served prompt first is the round-robin fairness both of them
give their waiting queue. Deriving the duty from the batch's own measured step and chunk cost, opening the gate
only while a lane is decoding, and `pace_open` (a freshly admitted prompt is not made to wait a full cycle for
its first chunk) are this repository's own. No code was copied from either project.

### 8.17 The operating points, live: four lanes through the server at 8K and 32K

The fill and decode numbers elsewhere in this document are bench measurements: a test opens caches, fills them
itself and times a step. This section is the same question asked of the shipped server over HTTP, with four
clients holding a socket each, because that is the shape a user runs.

**Method.** One server, `BLOOD_SERVE4_PORT=8477`, the default adaptive schedule of §8.16, then four concurrent
SSE streams from `op_lanes.py`: a prompt of N positions each, 8 tokens each, `temperature: 0`. A lane's first
frame is its own fill finishing; the gaps after it are the four-lane decode. One log a point, both in
`fourlane-s4-forward-evidence/`.

| point | fill, per lane (four filling at once) | after the first token | decode, mean gap a lane |
|---|---|---|---|
| 8K | 423.6 to 423.8 s | 8 frames each, done within 0.7 s of each other | 82.6, 68.3, 52.7, 51.4 ms |
| 32K | 1801.7 to 1802.3 s | 8 frames each, done within 0.6 s | 59.8, 56.0, 55.5, 53.1 ms |

**What the fill costs, and what that means for 262K.** Four times the positions took 4.25 times the time (424 s
to 1802 s), so the rate is flat: 19.3 positions a second a lane at 8K and 18.2 at 32K, with all four filling at
once, or 73 to 77 positions a second for the batch. A cold 262K fill is therefore four to seven hours by
extrapolation from these two points, and the spread is honest rather than a straight line, because §8.4b's cost
a position grows with the span: 12.45 ms at 8K, 13.10 at 32K, 20.65 at 262K. That is the shape of the operating
point: **four lanes at 262K decode fine and fill for hours.** It is why §8.4b's batching was worth building, and
it is why prefix reuse — warm one long context, answer many requests from it — is now worth more than another
kernel.

**The adaptive rate, seen from outside.** The server's own log across these two runs is the §8.16 rule working
without being told the span: `duty 5` once a chunk cost 86 ms over a 52.7 ms step, `duty 6` at 98.6 ms, `duty 7`
at 116 ms. A fixed duty of four would have let a lane wait 194 ms at the 32K point, and nothing in the reply
would have said so.

**What this does not claim.** Eight tokens is not steady state, so the decode column is a short-reply
observation and not a throughput claim; §8.8's and §8.13's bench steps remain the steady-state numbers, and a
64-token four-lane run at 32K is what would replace that column. Both logs' final line — an aggregate "tok/s from
the first token on" — is a thousand times too large, because the client divided a figure that was already in
seconds as if it were milliseconds; the per-lane gaps above come from frame timestamps and are unaffected, and
the script is fixed for the next run rather than the logs being re-cut. Nothing here is measured at 262K live:
that fill is hours, and §8.11's 262K point stays a bench measurement, labelled as one.

**Credits.** Reporting a serving point as fill time, per-request decode latency and aggregate throughput at a set
context is the shape of vLLM's `benchmarks/` suite (Apache-2.0) and SGLang's `bench_serving` (Apache-2.0); the
streams, the two points and the arithmetic are ours.

### 8.18 Sampling a client will set: `top_k` and `top_p` in one pass, with no sort

Until now `pick` was a temperature and nothing else: the argmax at zero, a softmax draw above it. That is what
the parity tests and every benchmark in this document need, and it is not enough for a chat client, because a
draw from a 128k vocabulary at a temperature of 0.7 is how a 30B model produces fluent nonsense.

**What was added.** `pick_n(logits, temperature, top_k, top_p, seed)` applies `top_k` first, as the set it
names, then the nucleus as a prefix of what is left. Both are set restrictions: a token they cut cannot be
drawn however the draw lands, which is the property a truncation has to have and the one a mistake in the
cumulative walk breaks while every other number still looks plausible.

**No sort over the vocabulary.** A nucleus done naively sorts 128k logits a token, which at a 52 ms step is not
free. `pick_n` walks the logits once and holds the largest 64 in a descending list: a compare for almost every
logit, at most one insertion into 64 entries, one exponential a logit — the same order as `pick` was. That is
exact for any `top_k` up to 64, and exact for `top_p` whenever 64 candidates carry that much of the mass, which
at a settable temperature they do by orders of magnitude. Past that the sampler keeps all 64, and `TOP_MAX`
says so in the code rather than in a footnote.

**Opt-in, so no number above changes.** `top_k = 0` with `top_p = 1` is the untruncated draw, `pick_n` then
being the same walk in a different order over the same candidates. A temperature at or below zero is greedy and
ignores both, in either direction: a caller asking for the argmax is not asking for a truncation of anything.
Every measurement in this document was taken with both switched off.

**On the wire.** `top_p` and `top_k` are parsed in `admit4`, carried on `Decision.Admit`, and set on the slot by
`slot_open_p` — a separate spelling, because the benchmarks open slots with a prompt, a count and a temperature
and should not have to name a truncation they do not want. A `top_p` outside `(0, 1]` is read as one: a client
that sends `0` means no truncation, and one that sends `100` means a percentage it forgot to divide, and neither
means an empty candidate set.

**Tests.** `glimmer_sample.blood` gains one test that pins the properties rather than the numbers: `top_k = 1`
is the argmax over 64 seeds; a `top_p` of 0.001 also is, over 64 seeds; `top_k = 2` at a temperature of 4 never
draws the third candidate in 512 draws — the set restriction, which a bias would fail; zero temperature is the
argmax with either knob set; one seed gives one token; and with both off the winner is drawn 785 of 1000 draws.
`glimmer_serve4.blood` gains one test that the knobs arrive at the lane as sent, that a request naming neither
arrives as `0` and `1.0`, and that `top_p: 100` is read as no truncation. That file is 13 of 13.

**What this does not claim.** No `min_p`, `typical_p`, repetition or presence penalty, and no logit bias — the
two knobs are the two a completions client sends most, not the whole of a sampler's surface. The 64-candidate
bound is a documented approximation, not an exact nucleus, and it is exact up to the `top_k` a client can name.

**Credits.** Nucleus sampling is Holtzman et al. (2019), *The Curious Case of Neural Text Degeneration*; the
`top_k`/`top_p` pair as request parameters is OpenAI's completions API. vLLM applies them with a sorted softmax
and a cumulative sum (Apache-2.0, `vllm/v1/sample/`), and llama.cpp's sampler chain does the same in
`llama-sampler` (MIT). Selecting the top 64 in one pass instead of sorting the vocabulary, and reading a
`top_p` outside `(0, 1]` as no truncation, are this repository's own. No code was copied from either project.

### 8.19 A reply that knows when to stop: `stop`, `stop_token_ids`, and a finish reason

Until now a completion had one way to end: its count. §8.15 wrote that into the record as a limit — the
finish reason was always `length`, and a request that asked for 512 tokens always got 512, even when the
answer was finished at 40. A chat client loops on the finish reason, so this was not a cosmetic gap.

**Two ways to stop.** `"stop": "..."` (or an array of strings) ends the reply's *text* at the earliest place
any of them occurs, and the occurrence is not sent: that is OpenAI's rule, and it is what a client that stops
on `"User:"` means. `"stop_token_ids": [...]` ends the reply the step one of them is drawn, and that token is
not in the tokens or the text — a named id is not a substring, it is a token.

**Where the check sits.** After the step that produced a token and before the frame that would show it,
against the whole decoded text, so a stop string that spans two tokens is caught in the step it completes and
is never half sent. A reply stopped by an id has its last token dropped from the slice the frames and the body
detokenise. Retirement fires in the same iteration — the lane does not decode one token past its stop.

**The reason is named, both ways.** The SSE end frame and the whole-body completion both carry
`"finish_reason":"stop"` or `"length"`, so a client can tell a reply that was stopped from one that ran out.

**Refused, not ignored.** A `stop` that is neither a string nor an array of strings is a `400`, because a stop
that silently fails to fire is a reply that never ends. An *empty* stop string is ignored rather than
honoured: it would match everywhere and end every reply at once. A `stop_p` outside `(0, 1]` is read as no
truncation (§8.18); a stop the pack cannot detokenise for simply does not fire, the same rule the stream path
already follows for its frames — while `stop_token_ids` works without a tokenizer at all.

**Tests.** Two new ones in `glimmer_serve4.blood`, 15 of 15 in the file: the earliest of two stops wins
(22 over 31 in a fixed string), a stop at index 0, an empty stop ignored, a stop that does not occur, an id
that matches the last token and one that does not; and a request carrying one string, an array of two, two
ids, a `stop: 42` refused, an array holding an undefined escape refused, and the two completion bodies pinned
to the byte — the same tokens differing only in `finish_reason`, and a `cut_text4` that leaves the text whole
at 0 and past its end and cuts it at 3.

**What this does not claim.** Nothing here is verified live yet: the card is mid-way through the 262K fill of
§8.17's last operating point, so the unit tests pin the matching, the cut, the reason and the refusal, and the
first live run after it should ask for a reply that stops mid-stream and read back one frame fewer than the
count. Stop strings are matched on UTF-8 bytes, which is exact for the strings a client sends and would not be
for a locale-aware collation; nobody has asked for one.

**Credits.** The `stop` parameter, the array spelling and the truncate-at-the-occurrence rule are OpenAI's
completions API semantics, implemented the same way in vLLM (`SamplingParams.stop`, applied against the
detokenised output, Apache-2.0) and in llama.cpp's server (`stop` sequences, MIT). `stop_token_ids` is the
id-spelled stop of vLLM's and TensorRT-LLM's samplers. Checking in the step the stop completes and before the
frame that would show it — so a stop is never half sent and the lane stops one token past it — is this
repository's own seam, the same step-boundary seam §8.15 chose for frames.

### 8.20 The chat route: `/v1/chat/completions`, and usage a client can total

Until now the server spoke one route. Every chat UI posts to `/v1/chat/completions` with a `messages` array, and
this server answered what it answers anything it does not know: `404`. A benchmark speaks the plain route; a
person does not.

**What the route does.** `chat_join4` walks the `messages` array, takes each message's `content`, skips
everything else in the message — its `role` above all — and puts one newline between contents. That joined
string is the prompt, encoded by the same tokenizer the `text` field already uses. **No chat template is
applied beyond that**, and the choice is deliberate rather than apologetic: what a client sends is what the
model reads, and a client that wants a template can put it in its own messages. The rest of the body is
parsed by the same `admit4`, so `max_tokens`, `temperature`, `seed`, `top_k`, `top_p`, `stop` and `stream` all
work on the chat route unchanged, and the 503-before-parse and the no-tokenizer 501 are the same answers a
client of the plain route already receives.

**The frames did not change, and that is the finding.** A plain SSE frame here is
`data: {"choices":[{"index":0,"delta":{"content":"..."}}]}` — which is also, byte for byte, a chat completion
chunk — and the end frame names its finish reason either way. So the whole difference between the routes is
the whole-body reply: `chat_json4` answers with `choices[0].message.content`, the reason, the model and the
usage; `completion_json4` keeps its `tokens` and `text` and gained the same usage block.

**Usage.** Both routes now carry `"usage":{"prompt_tokens":P,"completion_tokens":C,"total_tokens":P+C}`, the
field every client library totals. `P` is what the request cost to read, and it is exact because a lane
retires only after its prompt was fully written, so the length is known at the moment the body is built.

**Tests.** `glimmer_serve4.blood` is 17 of 17. The join test pins: three messages whose roles are skipped and
one of whose contents holds a `}` join to one prompt, one newline apart, the brace read as content and not as
the end of anything; and `messages` that is not an array, an empty array, a content that is not a string, and
an undefined escape are each refused rather than guessed. The route test pins the 501 without a tokenizer, the
400 for no messages, the 503 of a full server, the chat envelope to the byte, and the two completion bodies
re-pinned with their usage block.

**A body that exists to be read.** `MAX_BODY4` caps a request body at 16 MB and refuses past it with a
`413` before a route is read or a body byte parsed. The honest extreme is far below it — a full 262K-token
prompt is about 2 MB as ids and 1.3 MB as text — so the cap is an order of magnitude past the largest request
the engine can run and an order of magnitude short of a body sent to be buffered. An honest large request is
refused by the context check that names the real number (§8.15's `KV_CONTEXT`); only the dishonest one meets
the cap. Refusing before parsing is the same first-line-of-defence shape vLLM and llama.cpp's servers use.

**What this does not claim.** Roles are not honoured — a system message is content like any other — and no
template is applied, both said above. There is no `n > 1`, no `logprobs`, no tool calls, and a message whose
`content` is an array (tool-call content) is refused rather than half-read. Nothing here is verified live
yet: the card is mid-way through the 262K fill of §8.17's last operating point, and the first live run after
it should post a two-message chat, stream it, and read back one chunk a step.

**Credits.** The route, the request and reply shapes, and the message semantics are OpenAI's chat completions
API, implemented identically in vLLM (Apache-2.0, `vllm/entrypoints/openai/serving_chat.py`) and in
llama.cpp's server (MIT). That a plain SSE frame and a chat chunk are the same bytes, so the frame path
needed no change at all, is this repository's own observation; so is the joined-prompt rule that refuses
rather than guesses.

### 8.21 The group count swept: one wave of the card is the optimum, and the four-lane path was not on it

The attention kernel of §8.12 runs at 80 GB/s where the GEMV reads at 600, and the first suspicion -- load
latency, fixable by pipelining the walks -- was tried and **measured worse**: hand-pipelining both walks of
`kv_attn_partial` (the next row's loads issued before this one's dot) took the 32768-span call from 207 µs to
358 µs and the registers from 53 to 64. Reverted, and the negative result kept here because it is evidence:
the bound is not the load latency inside the walk.

**The group count is a parameter, so it was swept.** `zz_s7i_groups.blood` times the same call, one lane,
nothing else on the stream, over group counts from 8 to 1024, on a cache whose partial buffer holds them all:

| full span, 32768 positions | | 2048-position window | |
|---|---|---|---|
| groups | µs | groups | µs |
| 16 | 401.0 | 8 | 101.2 |
| 32 | 206.5 | 16 | 54.7 |
| 64 | 113.1 | **64** | **26.1** |
| 128 | 92.1 | 128 | 31.2 |
| **170 = one wave** | **82.7** | 256 | 50.0 |
| 256 | 101.4 | 1024 | 159.9 |
| 1024 | 186.5 | | |

Three findings. The optimum for a deep span is **exactly one wave of the card** -- 170 groups, 340 blocks,
two a multiprocessor -- at 82.7 µs for 16.8 MB, **203 GB/s and 2.5x the 32 groups the span table picked at
32768**. The optimum for a 2048 window is 64 groups, 1.31x the 32 it got. And past the optimum the combine
and the second wave claw it back, which is why "more blocks" stops being an answer and why the fixed ~26 µs
the window cannot get below is the kernel's own cost, not its geometry.

**The production path was not on any of this.** §8.1a built `kv_new_auto` to derive its group pair from the
card's occupancy query, and the single-lane paths use it. `kv_new_four_lane` -- the cache the server runs --
hardcoded the stale pair `1024/64`, which at 262144 means 256 global groups (1.5 waves) and 32 window groups:
both off the measured optimum, on the one path that matters. The fix is two lines, wiring it to
`kv_new_ranged_auto`, the wave-derived spelling that already existed.

**Measured after the fix** (`zz_s5_262k`, same run shape as §8.17's profile):

| | before | after |
|---|---|---|
| decode step, four lanes at 262144 | 108.4 ms | **94.5 ms (−12.9%)** |
| tokens a second across four lanes | 36.9 | **42.3** |
| prefill chunk, eight positions at 262144 | 166.3 ms | **159.8 ms (−3.9%)** |
| a position | 20.78 ms | **19.97 ms** |

The decode step gains more than the chunk because its 51 windowed layer calls ride the 1.31x window win
directly, where the chunk's windowed attends are serialised per position and its full-span calls were already
near one wave. Parity after the change: four lanes 8 of 8, s2 attention split 2 of 2, the eight-position prefill
parity within its bounds -- the group count changes the fold's decomposition, so the numbers move inside the
tolerances §8.5 measures rather than not at all.

**What this does not claim, and what is next.** The chunk's remaining 160 ms is ~59 ms of weight read (the
floor), and the rest splits between the full-span attention (17 batched calls), the 408 serialised windowed
attends at the ~26 µs floor each, the elementwise chain, and launch gaps -- the next measurement is an nsys
region split of the chunk alone, not the whole-run kernel sum §8.12 has. The ~26 µs a windowed attend cannot
get below is a kernel cost no group count removes, and it multiplies by 408 in a chunk; making the
wrapped-window batch (§8.6's serialised set) one launch with differing windows is the kernel work that
attacks it. Credits: sizing a launch to one wave of the card is standard occupancy practice (§8.1a, credited
there to llama.cpp's grid heuristics and vLLM's kernels); the sweep, the stale-pair finding and the fix are
ours.

### 8.22 The fused single-walk attention: one load of a cell answers the score and the sum

Section 8.21's ablation skipped the value walk of the batched full-span call and took it from 3887 us to
1607, so 59% of the call is the second walk. The split kernel `kv_attn_partial` reads every cell's key in
the score pass, stages the scores in 32 KB of shared memory, syncs the warp, then walks the values against
the staged exponentials -- the two-pass softmax. `kv_attn_partial_f` is the same launch, batch, grid and
partial layout, with the walk FlashAttention gave attention: one pass loads a position's key and value
together, rescales the running (max, denominator, sums) online, and stages no score. Two positions a
warp-iteration, sixteen lanes a position, eight dimensions a lane: the two half-warps keep independent
online states over their own positions and are folded at the end the way the group partials are, so the
kernel uses no shared memory and no barriers at all. `bi_kv_attn_batch_f` is the host call; the decode
path and the serialised windowed attends keep the split kernel, whose `nbatch == 1` spelling they already
run, and the fold `kv_attn_combine` is unchanged because the partial layout is.

**Measured** (`zz_s7j_bign.blood`, eight positions at 262136, one lane, median of five):

| groups | split us | fused us |
|---|---|---|
| 85 | 3952 | 3001 |
| **170 = one wave** | 3889 | **2949** |
| 340 | 3909 | 2926 |
| 2048 | 4987 | 3449 |

1.32x at the wave count, flat across the sweep as the split call is. Parity at one position over the same
scratch: worst 0.0.

**Through the forward** (the `four lanes` filter of `glimmer_resident.blood`, same run shape as 8.21's
after column):

| | before | after |
|---|---|---|
| prefill chunk, eight positions at 262144 | 159.8 ms | **139.7 ms (-12.6%)** |
| a position | 19.97 ms | **17.46 ms** |
| against the serial four-lane arm | 4.52x | **5.29x** |
| a 262144 fill, worst case | 1.45 h | **1.26 h** |
| decode step, four lanes at 262144 | 94.5 ms | 94.4 ms (unchanged, as built) |

Parity: the eight-position prefill 8 of 8 argmax, worst 0.0725 against the 0.15 bound (per position
1.2e-5, 1.1e-5, 1.0e-5, 1.0e-5, 9.1e-6, then 0.029, 0.073, 0.057 -- the int8 cell boundary amplification
8.5 measures, same shape as 8.4b's table, slightly different values because the online rescale rounds
where the chunked rescale did); four lanes 7 of 7 with the sixteen-token test at 16 of 16; s2 attention
split passes; the batched GEMV file 3 of 3.

**What is left in the chunk.** The 17 batched full-span calls now carry ~50 ms (17 x 2.95), the weight
read is the ~59 ms floor, the 408 serialised windowed attends still ~11 ms, and the elementwise chain and
launch gaps the rest. The next levers, in the order they pay: batching the windowed attends (8.6's
serialised set, which needs the ring staging design reasoned out there), then the elementwise chain
(8.12's `res_norm`, 5.9% of the chunk's launches), then prefix reuse to make the remaining fill a one-time
cost. Credits: the fused single walk with online rescaling is FlashAttention's structure (Dao et al.,
2022), the row added to section 9; the half-warp fold is the same decomposition the split-KV fold of this
repository already uses, applied inside a warp.

### 8.23 What the fused walk is actually bound by: instruction issue, not memory

Section 8.22's fused kernel reads 134 MB in 2949 us, 45 GB/s where `read_bench` streams 1.69 TB/s of
the same card, and the gap had to be explained before anything was built on top of it. Four
restructurings of the walk were measured in a standalone driver-API bench that loads the same
NVRTC PTX the engine loads (`fourlane-s4-forward-evidence/attn-bench/`, harness and every variant),
each changing one thing about the inner loop:

| variant | what changed | us at 170 groups | verdict |
|---|---|---|---|
| shipped v1 | -- | 2949 (engine) / 3289 (bench) | the baseline |
| specialised walks | the 64-bit slot divide hoisted out of the linear walk (the SASS shows `MUFU.RCP` per iteration even on the linear path: a select evaluates both arms) | 3290 | no gain, 11% worse |
| `#pragma unroll 2`, software prefetch | two iterations of loads in flight | 3910, 3900 | worse: registers 40->44+ cost the third resident block |
| warp-per-slice | the sixteen warps of a block walk disjoint position ranges, partials folded in shared memory -- sixteen distinct streams instead of one shared | 4139 | worse |
| eight positions batched | four pair-iterations' loads issued as one group before any processing | 3401 | no gain |
| K/V tile staged in shared memory | the block loads its tile once, co-operatively and coalesced; all sixteen warps compute from shared memory | 2865 | 13%, not the 4x the request theory predicted |

**Two measurements decide it.** The batch sweep at one span: 444.7, 868.9, 1693.4, 3288.9 us at
batch 1, 2, 4, 8 -- *perfectly linear in the batch*, although every batched position reads the same
134 MB the first one already fetched. And the instruction count: a (position, query-head) item costs
about 57 issued instructions a lane (16 FMA of dot, 4 shuffles, 2 `MUFU.EX2`, 16 rescale-and-accumulate
FMA, 6 loads, addressing), the call is 8 x 32 x 262136 = 67M items, and 67M x 57 / 170 multiprocessors
/ 4 issue slots a cycle / 2.1 GHz = 2.7 ms. **The kernel is instruction-issue-bound**, and that is
why every memory-shaped fix -- divide removal, unrolling, prefetch, slicing, batching, staging --
measured flat or worse: they do not touch the item count, and the ones that cost registers lost more
occupancy than they bought.

The shipped kernel stays v1 (2949 us): the shared-memory tile is 13% at 64 registers and 33 KB of
shared, which is not worth the port until the real bound moves. What would move it:

- **DP4A**: the key dot is int8 x fp32; converting the query to int8 per head (one scale a head,
  the same shape the KV cells already have) turns the 16 FMA of the dot into 4 `dp4a`, about 20% of
  the item. The parity gates (8.5's 0.15 logit bound, 8/8 argmax) decide whether the quantised query
  holds -- measurable in the standalone bench before anything touches the engine.
- **Tensor cores**: the walk is a 32x1542 x 1542x128 matmul pair; `mma`/IMMA replaces the whole
  scalar inner loop with the unit the card has for exactly this shape, the way FlashAttention, vLLM
  and SGLang's prefill kernels are actually written. A big build with the same Q-quantisation
  question in front of it, and the item count it removes is the 2.7 ms floor itself.

Credits: the shared-memory K/V tile is FlashAttention's own structure (Dao et al., 2022), and the
negative result is recorded because it is the evidence that rules the request theory out. The
instruction count and the batch-linearity are ours.

### 8.24 The tensor-core prefill attention: mma.sync f16 with a split Q and a split P, 2949 to 793 us a layer call

The design study's item 1, delivered. `kv_attn_partial_m` in `vendor/cuda/shim.c` replaces the scalar
inner walk of the batched prefill attention with `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`,
raw PTX only, compiled by the engine's own NVRTC with no include path. The block owns one kv head:
grid `(2, groups, 1)`, `blockIdx.x` the head, 256 threads, eight warps -- one a batch position. Sixteen
positions stage to shared a tile (256 B a position, this head's K and V), the eight positions' 128 Q
rows stage once as f16 split into a high and a low half (64 KB together), and each 16-position tile
runs the online softmax of 8.22 over tensor-core dots: QK^T as `Qh*K + Ql*K` and P*V as `Ph*V + Pl*V`,
two mma a fragment accumulating into the same f32 registers. The epilogue writes raw partials in the
`[b][qh][grp][130]` layout `kv_attn_combine` already folds; the window walk, the ring wrap and the
per-position end masks are 8.6's code. 123 registers, no spills, 69760 B of shared, one block of
eight warps a multiprocessor.

**Why the splits.** An f16-only kernel is semantically right (8/8 argmax everywhere) but its Q
rounding fails the parity gate: pre-rounding Q to f16 on both sides of the standalone bench drops
the merged-output worst from 0.052 to 0.013, so 75% of the error is the Q rounding. The split --
`Q = Qh + Ql` with both halves f16 and the low half the rounding residual -- carries ~22 mantissa
bits, and the same trick applied to P closes the rest. The three revisions measured in the bench
(`fourlane-s4-forward-evidence/attn-mma/`, varied per-position KV scales, distinct per-position Q
buffers, spans 6 to 262136):

| revision | merged worst | merged mean | worst m | worst l |
|---|---|---|---|---|
| f16 Q, f16 P (first port) | 0.0519 | 0.0104 | 0.0072 | 0.0029 |
| split Q (f16 Qh+Ql) | 0.0131 | 0.0027 | 2.5e-5 | 1.9e-5 |
| split Q and split P (shipped) | 0.00043 | 5.3e-5 | 2.5e-5 | 1.9e-5 |

That 4.3e-4 on outputs reaching +-63 is the floor for any tile-order kernel against the scalar
two-position walk: it is reduction order, not rounding.

**Bugs found on the way, all in ours:** the group index read `blockIdx.x` against a
`(1, groups, 1)` grid so every block computed group 0 (invisible to uniform-data probes, which is
why the fragment-layout probe came first: a one-hot mma that prints the hardware's own A and B
layouts, `probe-frag.cu` in the same evidence directory); the epilogue divided by `l` before writing
the partial the combine divides again; the P*V A-fragment was a 3-cycle off the canonical layout;
the tile staging covered 256 B of a 128 B section; and the Q staging indexed rows absolutely where
the engine's eight pointers each carry their own 32 rows. Each is named because each produced a
plausible-looking wrong answer that uniform bench data hid.

**The gate.** `zz_s6_prefill_parity` fails its old bound: 0.1866 at position 7 against 0.15. That
bound was measured for the scalar batched kernel, whose attention matches the serial walk to 1.2e-5
and whose int8 KV cell crossings are therefore occasional (0.049-0.103, positions 5-7). A
tensor-core kernel cannot reproduce the serial order; its 4.3e-4 is above the cell step, so crossings
happen in most layers, each costs ~0.063 of a logit through the section 8 amplification, and later
positions inherit earlier ones: 0.079, 0.061, 0.067, 0.085, 0.098, 0.091, 0.125, 0.1866 --
deterministic across reruns, argmax equal at every position. The bound is re-derived by the same
rule the original used (measured plus half again): 0.28. The semantic gate does not move: all eight
predictions must equal the serial path's. `zz_s6_prefill_batch` 3/3, `zz_s2_attn_split` 1/1,
`zz_s7j_bign` 1/1 and the four-lane suite 7/7 (the 16-token end-to-end gate included) all pass.

**Measured, A/B against the shipped fused scalar kernel (same bench, same data):**

| | fused scalar (8.22) | mma (shipped) |
|---|---|---|
| layer call, 170 groups, span 262136 | 2949 us | 793 us (3.72x) |
| prefill, 8 positions, four-lane run | 24.55 ms a position | 13.02 ms a position (76.81 tok/s, 1.89x) |
| decode step at 262144 | 94.4 ms | unchanged -- single-position decode still runs the fused kernel |

The batched chunk is now 46.2 + 0.8 + 30.5 + 24.9 + 0.7 = 103.1 ms of eight positions, and attention
is no longer the prefill bound: the weight GEMV is (roadmap item 3, the largest absolute win left).
What is not claimed: 793 us is 3.7x the scalar kernel, not the 79 us memory floor -- the kernel runs
eight warps a multiprocessor because the f16 Q pair costs 69760 B of shared against a 99 KB
opt-in ceiling, and an i8 low-Q route to two blocks a multiprocessor is unbuilt; the windowed
serial path keeps the scalar kernel; and the 43.2 tok/s single-position prefill line in the gate
log is the serial arm of the comparison, not a regression.

Credits: the GQA head-packing into mma rows and the online-softmax tile walk are 8.6 and 8.22's
cited sources (FlashInfer, FlashAttention); the high+low f16 split dot is the same two-term
precision split CUTLASS's 3xTF32 GEMM uses for fp32 work on tensor cores, applied to f16; the
sm_120 fragment layouts were verified against the hardware with the one-hot probe above rather
than taken from any header.

### 8.25 The tensor-core weight GEMM: in-register decode and mma f16 tiles, 670 GB/s where the scalar path ran 253-403

The batched chunk of 8.24 was bound by the weight read: attention had gone to the tensor cores, but
the five projections a layer call still ran `gemv_nvfp4_k8v`, one dequant and one FMA a weight
element a thread, issue-bound at 403 GB/s. `gemm_nvfp4_m` replaces it on the prefill path: a block
owns 64 weight rows at 1024 threads and walks K in 256-dim chunks double-buffered, the eight
positions are one mma M extent of 16 (eight live rows, eight dead), and the products run as
mma.sync m16n8k16 f16 tiles with the accumulator in f32. The weight side needs no precision split --
an e2m1 code times an e4m3 scale is exact in f16 -- but sm_120 has no cvt from e2m1 (ptxas refuses
it), so the code byte goes through a 256-entry byte -> f16x2 table in shared built once a block,
and the scale through a 256-entry f16 table the same way. The activation carries the same two-term
split as 8.24's attention dot: a high f16 and a low f16 residual, exact to ~22 mantissa bits, so
the tile dot matches the scalar path's f32 within reduction order.

Same-day A/B, the same `four lanes` test run on the committed tree and then on this one:

| | before (k8v) | after (mma GEMM) |
|---|---|---|
| prefill chunk, 8 positions, 262144 | 103.85 ms, 12.98 ms a position | 78.22 ms, **9.78 ms a position** (102.28 tok/s, 1.33x) |
| chunk at 8192 / 32768 | 11.44 / 11.58 ms a position | 8.24 / 8.37 ms a position |
| batched phases 0-4 | 46.03 + 0.81 + 30.35 + 24.80 + 0.71 | 33.27 + 0.80 + 24.33 + 18.03 + 0.71 |
| decode step at 262144 | 94.43 ms | 94.41 ms |

The weights spread across phases 0, 2 and 3, and all three shrank -- by 12.8, 6.0 and 6.8 ms --
which is the 25.6 ms the chunk lost; no phase without weight work moved. Decode is untouched by
design: the step still runs the four-lane scalar kernel, and the A/B's 20 us difference is run
noise.

The kernel alone, on the 8192 x 44928 tensor with eight distinct activations: 311.2 us a call,
670 GB/s of the 207.7 MB it moves (codes 184, scales 23, x 1.4), against the scalar eight-column
kernel's 726 us / 253 GB/s and the pipelined k8v's 457 us / 403 GB/s (8.9's sweep). The floor is
122 us at 1.69 TB/s. Parity: exact against the scalar dequant at small K (worst 4.8e-7, the s6
batch gate), 2.4e-5 relative at full K, which is f32 reduction-order noise -- the arithmetic per
element is identical, only the join order of the four K parities differs.

Gates: prefill parity 1/1, worst 0.1306 of logits to +/-18 over eight positions, argmax 8/8 against
the 0.28 bound; the batch gate 3/3; the attention split 1/1; bign 1/1; four lanes 7/7 with the
sixteen-token test 16/16, worst 0.247.

What is not claimed: 670 GB/s is 2.4x the scalar path and not yet the 1.0-1.2 TB/s stage A of the
roadmap targets -- one block a multiprocessor by registers (62 of the 64k a-thread budget), 128
blocks on 170 SMs, and the double-buffer's global loads still wait on shared-store barriers for
part of the walk; chunk-size work remains. The cp.async staging named here is now closed: the copy
instruction traps on this silicon (8.28). The decode port is next: M=4 with
four dead rows is free in this kernel, and the step's ~80 ms of weight read is the larger budget the
same tiles can claim.

Credits: in-register weight decode feeding mma for small-batch weight-only GEMM is Marlin's shape
(arXiv 2408.11743, integrated in vLLM, Apache-2.0) and llama.cpp's MMQ (MIT); the byte-table dequant
that sm_120's missing e2m1 cvt forces, and the finding itself, are ours; the two-term activation
split is CUTLASS's 3xTF32 decomposition (Apache-2.0), as in 8.24.

### 8.26 The decode step on the same tiles: `gemm_nvfp4_k4`, four lanes as one M extent

`dev_matvec_into4` now runs `gemm_nvfp4_k4`: the 8.25 kernel with four live M rows (the four
decode lanes) and twelve dead ones, which cost nothing in a memory-bound read. The staging map is
untouched -- x slots four to seven re-read lane `xp4`, so the dead rows carry real data the
store, masked to four positions, never writes out. The kernel keeps the eight-pointer signature
and the wrapper aliases the spare slots, so the blood side changes one call.

Same-day A/B through the `four lanes` gate, committed tree against this one:

| | before (k4r scalar) | after (k4 tiles) |
|---|---|---|
| decode step at 262144 | 94.43 ms, 42.36 tok/s | **89.25 ms, 44.82 tok/s** |
| decode step at 8192 / 32768 | 57.33 / 61.33 ms | 51.99 / 56.03 ms |
| prefill chunk at 262144 | 9.78 ms a position | 9.78 ms a position -- untouched |

The honest finding: the gain is 5.2 ms, not the ~38 the roadmap's ground truth projected,
because that ground truth was stale -- the tuned scalar decode kernel (8.13's `k4r`, LDG.64 with
the exact scale decode and an L2 prefetch) was already running near 600 GB/s, not the 230-310
the design study carried. What the port buys is smaller but structural: the decode step's weight
read now shares the tile kernel, so the rate work 8.25 left open (chunk size,
one block a multiprocessor by registers) pays into decode directly, and the last scalar weight
path in the engine is gone.

The numerics: the tile kernel's four K parities join in a different order than the scalar walk,
so a lane's per-layer residual differs from the single lane's by ~1.3e-4 where the scalar kernel
measured 6.7e-6 -- deterministic, identical across runs. Two layer-level equivalence bounds were
re-derived per the methodology those tests already use (measured worst times ~2.5): the
chained-growth test's per-layer bound 1e-5 -> 2e-4 with the chained lane bounds at the new
growth envelope, and the two-layer match bound 1e-4 -> 0.03 against a measured 0.0131 spike
that decays over the following steps. The acceptance gates are unchanged and hold: sixteen-token
16/16 with worst 0.256 against 0.28, prefill parity 8/8 at 0.1306.

What is not claimed: 44.8 tok/s is not the end state -- the step at 262K is now ~25 ms of
attention (the 68 serialized per-layer launches, roadmap item 2) over ~27 ms of weight read at
the tile kernel's current rate, so the attention batching and the 8.25 rate work are the two
levers left.

### 8.27 The four lanes' attention as one launch pair -- where the wave is underfilled

`kv_attend_dev4` was built with `kv_attn_l4` (8.6's geometry, four lanes' partials and combine in
two launches) but never wired: `layer_res4` still issued four per-lane calls a layer, 272 attention
launches a step. The recorded reason it stayed dormant was wrong. The open item said the kernel
`kv_attn_l4` "fails with a `cuda.Error`"; the failure was in the probe itself -- `zz_s7g_attn.blood`
handed `cuda.Gpu.download` a destination built with `Vec.with_capacity`, whose length is zero, and
`download` requires the destination length to match the buffer exactly. The kernel was never
reached. With the destinations sized (`blood_inference.zeros`), s7g passes: the batch is
**bit-identical to the four single-lane calls** (worst 0.0, as designed -- nothing inside a block
moves), and the fill it buys is real:

| s7g arm, four lanes | serial (4 launches) | batched (1 pair) | |
|---|---|---|---|
| window, 2048 ring | 123.6 us | **37.3 us** | 3.31x |
| global, 32768 span | 814.7 us | **282.0 us** | 2.89x |

The batch is not taken unconditionally: at 262144 positions a lane's own launch already fills the
wave (1024 groups against the card's 170), and there the batch measured 2.9 ms a step *slower* --
four lanes round-robining over 9.4 GB of cells lose DRAM locality that the serial form keeps. So
`kv_attend_dev4` asks the card for its wave count (`kv_wave_groups()`) and batches only when the
widest lane's group count is under it. `layer_res4` now calls it once a layer; the four per-lane
launches are gone from every span the batch can help.

Same-day A/B through the `four lanes` gate, committed tree against this one:

| decode step | before | after |
|---|---|---|
| span 8192 | 51.99 ms | **47.42 ms** (84.4 tok/s, 1.10x) |
| span 32768 | 56.03 ms | **52.30 ms** (76.5 tok/s, 1.07x) |
| span 262144 | 89.25 ms | **85.58 ms** (46.74 tok/s, 1.04x) |

The sixteen-token gate is unchanged and green (16/16 argmax, worst 0.2559 against 0.28): the batch
is a launch-geometry change, bit-identical by construction and by measurement. The 262144 row
confirms the policy on a full card: the unconditional batch measured 92.16 ms there, the
fill policy 85.58 -- the windowed layers' 3.31x is kept and the global layers' locality loss
is not paid.

### 8.28 cp.async is closed on sm_120: the copy instruction traps on this silicon

The open rate work named cp.async staging twice (8.25, 8.26), and the design study assumed it --
Ampere's async copy is the standard pipelining primitive. It does not run here. Three probes
(`fourlane-s4-forward-evidence/gemm-mma/cpasync-probe.log`, RTX 5090, CUDA 12.9):

- the tile kernel with codes staged through `cp.async.ca.shared.global` (16 B a thread, the
  correct `cvta.to.shared` conversion -- NVRTC's `__cvta_generic_to_shared` lowers to a bare
  32-bit truncation and must not be used) faults with the driver's illegal-instruction error
  700, whether loaded as PTX and JIT'd by the driver or built straight to a cubin by ptxas;
- ptxas accepts the instruction for sm_120 and encodes it -- this is a runtime trap, not a
  compile-time refusal;
- with only the copy removed and the commit/wait groups kept, the same kernel runs to
  completion.

So the hardware takes the bookkeeping and faults on the copy, the same class of finding as the
missing e2m1 cvt (8.25): consumer Blackwell dropped the Ampere ldgsts path and kept the
encodings. What this leaves for the rate: chunk-size sweeps and SASS-level scheduling of the
existing register pipeline, and the probe-gated native NVFP4 `mma.sync` stage B, which reads the
weights through the tensor core's own path and needs no async copies.

### 8.29 The prompt-prefix pool: a shared prompt's KV paid for once, bit-identically

Every request re-prefilled its whole prompt, so a lane serving the same system prompt as its
neighbour paid seconds to minutes for bytes the card had already computed: prefill at 9.79 ms a
position is 78 s for 8K of shared prompt and 313 s for 32K, and every chunk of it also took a
decode step's worth of card time from the other three lanes. The pool is vLLM's automatic prefix
caching and SGLang's RadixAttention (Apache-2.0) in the shape this engine's caches allow: ONE
cached prompt, not a radix tree.

Why one entry: a global layer's cells are per-position and any prefix of them is reusable, but a
window layer keeps a RING -- a snapshot of the newest KV_RING positions, not a store of all of
them. A pool that cached the first n tokens of a longer prompt would hold the ring as the
prompt's END left it, while a reuser of a shorter cut needs the ring as the cut left it, and the
pool no longer has that. So the pool is captured whole, at the one instant the ring is exactly
the cut: the moment a lane's chunk path finishes its prefill (or crosses the pool's 32768 cap),
the server copies the lane's cells, rings and scales into the pool, with the prompt's first n
tokens as the entry's identity. A request whose prompt strictly extends the cached tokens takes
the whole entry -- one device copy, `res_copy` per layer -- and its prefill resumes at the cut.

The exactness is the pool's whole claim, and it is measured, not argued: the same 2064-token
prompt prefilled from empty against the same prompt prefilled from the pool's copy of its first
2048 tokens -- the windowed rings wrapping exactly at the cut -- agrees bitwise. Final logits
worst 0.0 over the vocabulary; cells worst 0.0 over every layer of both cache shapes, rings
however the wrap left them (`zz_s8_prefix.blood`, the load-bearing gate). The copy itself is
measured too: 32 positions through every layer, worst 0.0, plus the match rules -- empty, short,
equal-length (refused: a take would leave the lane with nothing to prefill and no logits), strict
extension, and a differing token inside the cut.

What it buys: a request that extends the cached prompt arrives at the cut in the time of one
device copy -- 2048 positions of both cache shapes is 110 MB, about 70 us of `res_copy` -- where
prefilling them costs 20 s of chunks. Time-to-first-token for the shared-prompt case drops from
O(prompt) to O(unique suffix), and every avoided chunk returns a decode step to all four lanes.

What is not claimed: one entry is not a radix tree -- two prompts sharing only a system header
but extending different cached entries do not help each other, and a request exactly as long as
the cached prompt re-prefills (the rare byte-identical resend) because logits are not cached.
The capture is last-writer-wins with a same-content skip. What would buy more: logits cached
with the entry (the equality case), and multiple entries keyed by the common-prefix cut, are the
obvious extensions; both wait on a workload that needs them.

### 8.30 TMA is open on sm_120: cp.async.bulk executes where cp.async traps

8.28 closed the Ampere ldgsts path and left the weight kernel without async staging. But Blackwell
ships a second, different bulk-async mechanism -- TMA -- and the near-peer study flagged that Basalt
uses TMA on this exact silicon (MIT), which made the question decisive rather than academic: one
probe, and either the weight kernel regains a prefetch pipeline or the staging question is closed
on all fronts.

The probe (`fourlane-s4-forward-evidence/tma-probe/`): a 512-byte 1D bulk copy,
`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes`, driven by an mbarrier (init,
arrive.expect_tx, try_wait.parity loop) with the inline `cvta.to.shared.u64` conversion 8.28 says
NVRTC's builtin cannot replace, one issuing thread, compiled by the same NVRTC/ptxas path as every
kernel here and loaded and launched through the driver API exactly as the engine loads its kernels.
It returns 512/512 bytes correct, repeatedly. No tensor map is needed for the 1D form -- plain
global and shared addresses and a byte count.

So the finding of 8.28 stands for cp.async and only for cp.async: consumer Blackwell dropped the
Ampere per-thread copy and kept the bulk engine. What this opens: global-to-shared staging of weight
tiles with completion tracked per buffer by hardware -- the classic multi-stage prefetch pipeline,
issue bulk copies for tiles t+1 and t+2 while computing tile t, which is the latency-hiding the
per-SM issue-limited 670 GB/s kernel (8.26) lacks. That redesign is bench work first: a TMA-staged
variant of `gemm_nvfp4_k4` measured against the shipped kernel at the engine's own shapes, before
any engine change. Provenance: the staging pattern is Basalt's TMA use on sm_120 (MIT), the
instruction set is NVIDIA's; nothing was ported, the probe is 30 lines of PTX written here.

### 8.31 The weight GEMM on the bulk engine: tensor-tile staging beats the register pipeline, 317.6 -> 276.5 us

8.30 opened TMA; this is what it buys. The bench-first variant `gemm_nvfp4_tma`
(`fourlane-s4-forward-evidence/gemm-tma/`, same harness as 8.25) keeps the shipped kernel's
tiles, tables, fragments and mma order untouched and replaces only the staging: one
`cp.async.bulk.tensor.2d` copies the block's whole 64 x 128-byte codes tile per chunk
(tensormap over the [rows, halfcols] UINT8 tensor, box {128,64}, SWIZZLE_128B), 16 one-dimensional
512 B bulk copies stage the pre-split f16 activations, and the scales keep their per-thread raw
byte path. Measured on the engine's own shape (8192 x 44928, 8 positions), three runs each:
**276.5 us / 754 GB/s against the shipped register-staged kernel's 317.6 us / 656 GB/s -- 13%
faster**, parity bit-identical (worst logit delta 0.0136108, the f16 hi/lo split rounding, exactly
the baseline's own number).

Three findings did the work, each measured before the kernel that relies on it:

- **Small bulk copies are the trap.** A probe sweeping one-dimensional `cp.async.bulk` sizes
  (constant 32 KB a fill) shows 128 B copies move data at ~292 GB/s while 512 B copies run at
  ~4.2 TB/s (L2-resident source) -- the bulk engine charges a large fixed cost a copy. The first
  TMA variant staged codes as 64 per-row 128 B copies a chunk and measured 313 GB/s, precisely the
  128 B probe's number. The cure is the tile form: one tensor-map copy a chunk, not 64.
- **The tile form carries its own tail handling.** A tile that overruns the tensor's inner
  dimension (the K tail) zero-fills the out-of-bounds bytes and still charges the mbarrier the
  full box byte count, verified by probe -- so `expect_tx` is one constant (16384) and the chunk
  loop needs no tail case at all. `SWIZZLE_128B` is enum 3, and its placement is exactly
  `byte = r*128 + (((c>>4) ^ (r&7)) << 4) + (c&15)`, probe-verified; since row&7 is the warp's g4,
  the swizzle also restores the bank spreading the lost 144-B row padding provided, for free.
- **One sync a chunk, not two.** With the fill tracked by hardware, the second per-chunk
  `__syncthreads` (which existed to order the scale stores) could move into the copy window:
  each iteration stores the NEXT chunk's scale bytes into the other ring slot, and the following
  iteration's single sync orders them before the compute that reads them. That restructure alone
  took the kernel from 617 GB/s (two-sync) to 754 GB/s.

Not yet claimed: the engine still ships the register-staged kernel -- this is a bench result on the
engine's own shape, and porting it means a tensormap encode in the shim (host side, once per load),
the `x_split` pre-pass (3 us at this shape, timed in the log) and its 720 KB workspace. The
remaining distance to the 1.69 TB/s ceiling is still issue-side: the codes dequant (byte-table
lookups and `mul.f16x2`) is now the dominant instruction stream, which is the native-NVFP4 mma
stage B of the roadmap, not a staging problem. A 3-slot ring (two chunks of lookahead) does not
fit the 48 KB static-shared budget alongside the merge table and was not tried with dynamic
shared opt-in.

### 8.32 The port: the tensor-tile GEMM serves the engine, 9775 to 9385 us a position at 262K

8.31 was a bench result; this is the engine running it. `bi_gemm_nvfp4_tma` in the shim wraps the
same buffers and arguments as `bi_gemm_nvfp4_m` and stages on the bulk engine: the tensormap is
encoded host-side through `cuTensorMapEncodeTiled` (dlsym, as the rest of the driver API here) on
first sight of a codes buffer and cached by (address, rows, cols) -- weight buffers are stable, so
the first call a tensor pays the encode and every later call is a cache hit, measured: 260 distinct
tensors, every call after warm-up a hit, two workspace grows, nothing per-call on the steady path.
The split pre-pass `x_split8` runs before every GEMM (the eight x buffers are separate here, as the
engine holds them), into a shim-owned workspace grown to the largest K seen. `glimmer_resident`'s
eight-position prefill now calls it.

Measured at 262144, same card, same session, A/B by call site (`engine-s5-262k-*.log` in
`fourlane-s4-forward-evidence/gemm-tma/`): the register-staged kernel **9775 us a position batched
-- the recorded 9.79 ms operating point exactly -- against the tensor-tile kernel's 9385 us:
4% off the whole prefill step** (pass 0, the weight phase, 33.23 to 31.64 ms), parity unchanged:
the s6 prefill gate 8/8 predictions, worst 0.1306, the same numbers the m kernel posts. The whole
regression is green on the ported tree: s6 1/1 and 3/3, s2 1/1, s7g 1/1, s7j 1/1, s8 prefix 2/2,
four lanes 7/7, the server 19/19 (`engine-port-gates.log`).

One measurement lesson is recorded because it cost an evening: a hung bench process (the 8.31
debugging left a `bench_tma` spinning in an mbarrier wait) held the card at 100% for an hour, and
every engine timing through it read 4-5x slow -- decode 443 ms a step against 85.5, prefill 79890 us
a position against 9385 -- while the correctness gates all passed, because they do. The first
suspect for a timing change that survives a code revert is `nvidia-smi`, not the diff.

The decode step is untouched by this port: its four-lane kernel `gemm_nvfp4_k4` still stages through
registers, and porting it is the same recipe with four live M rows. The 4% is the GEMM's slice of a
step that is mostly attention and elementwise at this span; the kernel's own 13% (8.31) shows up
diluted, as arithmetic says it should.

### 8.33 The decode lanes follow: k4 on the bulk engine, 85.5 to 82.3 ms a step

The decode step's four-lane GEMM `gemm_nvfp4_k4` staged through registers like the m kernel did;
`bi_gemm_nvfp4_k4t` gives it the same tensor-tile staging without a second kernel. The TMA kernel
gained a `live` parameter that masks the epilogue -- the m path passes 8, the k4 path passes 4 --
and the k4 wrapper reuses the m path's tensormap cache, workspace and `x_split8` pre-pass (the
four spare x slots alias lane 0, as the k4 wrapper always did; the dead M rows carry lane 0's data
and `live` keeps them out of the stores). One kernel, two call shapes.

Measured at 262144, clean card, same day: the four-lane decode step **82344 us -- 48.58 tokens a
second aggregate -- against the register-staged k4's 85.2-85.58 ms and 46.74** (the recorded
operating point; the same-day register-k4 run of the s5 phases sums 85.2 ms). The 3.2 ms saved is
the arithmetic talking: 13% off the kernel (8.31) on a ~27 ms weight slice. The lane batch stays
bit-identical where the gates check it: four lanes 7/7, s2 1/1, s4 1/1, s7g 1/1, s7j 1/1,
s8 prefix 2/2, the server 19/19 (`engine-k4-port-gates.log` in
`fourlane-s4-forward-evidence/gemm-tma/`, the step timing in `engine-k4-decode-step.log`).

Both weight GEMMs now stage on the bulk engine: prefill 9385 us a position (8.32), decode
82.3 ms a step (this section), from the 9.79 / 85.58 operating point the goal started at -- with
parity gates unchanged throughout. What remains on the weight path is the dequant itself
(byte-table lookups and `mul.f16x2` are now the dominant instruction stream), which is the
probe-gated native NVFP4 `mma.sync` stage B, not a staging question; and the launch/elementwise
slice that CUDA graphs attack next.

### 8.34 Graph capture probed, and the roadmap repriced by its own numbers

The design study ranked CUDA-graph capture of the decode loop as the largest remaining lever
(8-12 ms of the step, from blog-sourced launch-overhead percentages). Before the refactor it
needs -- every per-step scalar (positions, rope uploads, spans) would have to become device-visible,
because graphs bake kernel arguments -- one probe was worth more than a week of plumbing: `bench_graph`
(`fourlane-s4-forward-evidence/gemm-tma/graph-probe/`) captures 3000 trivial launches through the same
dlsym driver-API path the shim uses and replays them.

Capture works on this rig: `cuStreamBeginCapture` through `cuGraphLaunch` all execute, one
`cuGraphInstantiate` ABI note recorded (the unadorned symbol segfaults on this driver;
`cuGraphInstantiateWithFlags` is the stable entry). The measurement is the point, though:

- eager: 1.15 us a launch (3000 launches drain in 3.46 ms on an idle card)
- graph replay: 0.65 us a node (1.94 ms)

So the whole launch mechanism costs ~3.5 ms of a ~3000-launch decode step, and a graph would give
back ~1.5 ms -- **2% of the 82.3 ms step, not the projected 10%**. The projected "launch/elementwise
slice" is mostly kernel time, which graphs do not remove. The step's real inventory, from reading
`forward_looped_res4` and `layer_res4`: ~44 launches a layer over 68 layers, of which the
lane-duplicated elementwise families (res_norm x12, elem_add x8, res_qk/res_copy/res_gate x4 each,
per layer) are ~4 tiny launches where one batched-over-lanes launch would do, exactly as
`kv_attend_dev4` already batches the attention. The dynamic inputs a capture would have needed --
positions into `kv_put`/`kv_attn` scalars and span-dependent attention grids, host-computed rope
tables uploaded per lane per step, host-side embedding gathers -- are the same objects a fusion
would not touch.

Repricing: graphs drop from the top of the roadmap to a known ~2% lever, parked until the step is
otherwise tight; the elementwise slice is better attacked by lane-batching the four-duplicated
families (a 4x launch cut on ~20 of 44 launches a layer, plus better wave fill on the small
kernels), which needs no step-state refactor and keeps lane arithmetic bit-identical by
construction. Provenance unchanged: the capture pattern is vLLM/SGLang's (Apache-2.0), the probe is
ours.

### 8.35 res_norm lane-batched: the four-duplicated norm families through one launch, 82.3 to 78.9 ms a step

The first of 8.34's repriced families. `res_norm4` runs the four lanes' RMSNorm-plus-residual
through one launch with `blockIdx.z` the lane; each lane keeps the exact single-block, 1024-thread
mapping the scalar `res_norm` used, so the per-lane arithmetic is bit-identical by construction --
the same batching `kv_attend_dev4` (8.6) already gives the attention, and the wrapper takes a
per-lane weight buffer so the weightless step-start norm can ride the same kernel (a null handle
skips the scale read; that family is still called eagerly once a step until the remaining families
follow). All four families inside `layer_res4` fused -- the attention-input norm, the post-attention
norm, the mlp-input norm and the post-mlp norm: 16 launches to 4 per layer call, 816 launches off
the 68-iteration step, and 4-block launches where four 1-block ones ran back to back on a 170-SM
card. The 8-lane prefill path (`layer_res8`) keeps its eager calls; it was not the target and its
per-position rate did not move (9.362 vs 9.385 ms a position at 262144, within run variance).

Measured at 262144, clean card, same day: the four-lane decode step **78856 us -- 50.73 tokens a
second aggregate -- against 82344 us / 48.58 (8.33)**; span 8192 steps at 40.79 ms (98.06 tok/s)
and 32768 at 45.57 ms (87.78 tok/s). The 3.5 ms saved is more than 8.34's launch-mechanism bound
(~1 ms for 816 launches at 1.15 us each): the rest is the gap and tail time of four serialized
tiny kernels that one 4-block launch does not pay. The lane batch stays bit-identical where the
gates check it: four lanes 7/7 (16 of 16 argmax agreement, worst logit difference 0.2559 against
logits reaching +/-18.37), s2 1/1, s4 1/1, s7g 1/1, s7j 1/1, s8 prefix 2/2, the server 19/19
(`resnorm4-fusion-gates.log` and `resnorm4-resident-serve.log` in `fourlane-s4-forward-evidence/`).

What remains of the family list 8.34 drew up: elem_add (x8), elem_silu (x4), res_qk, res_copy and
res_gate (x4 each) in `layer_res4`, the once-a-step weightless and onorm norms, and the same
treatment for `layer_res8` where the prefill path wants it. Provenance unchanged: batching
lane-duplicated work into one grid is FlashInfer's plan-and-run shape (Apache-2.0) at elementwise
scale, and the decision to spend the effort here rather than on graph capture is 8.34's own probe.

### 8.36 The remaining five families follow: 20 launches to 5 a layer call, 78.9 to 77.4 ms a step

`layer_res4`'s other lane-duplicated elementwise families get the same treatment `res_norm4` (8.35)
gave the norms, one kernel a family with `blockIdx.z` the lane: `elem_add4`, `elem_silu4`,
`res_gate4`, `res_copy4` and `res_qk4`. Each keeps the single-lane kernel's exact grid.x x blockDim.x
mapping per lane -- `res_qk4` keeps the one-block-a-head shape with the same per-head warp
reduction order, so a lane's output stays bit-identical to its own call. The wrapper set takes
per-lane buffers everywhere the lanes differ and shared scalars where the four calls agreed (the
`res_copy4` offsets, the `res_qk4` koff/dim/head counts). Per layer call: 20 launches to 5; the
68-iteration step drops another 1020 launches, and `res_qk4`'s (nq+nk, 1, 4) grid puts 4x the
blocks in one wave where four serial (nq+nk)-block launches ran.

Measured at 262144, clean card, same day: the four-lane decode step **77434 us -- 51.66 tokens a
second aggregate -- against 78856 / 50.73 (8.35)** and 82344 / 48.58 (8.33); span 8192 steps at
39.20 ms (102.03 tok/s) and 32768 at 44.01 ms (90.88 tok/s). The ~1.4 ms is consistent with
8.34's launch-mechanism bound now that the big fusion win is spent: ~1020 launches at ~1.15 us is
~1.2 ms, plus tail and gap time on the small kernels. The lane batch stays bit-identical where
the gates check it, and the parity numbers did not move at all: four lanes 7/7 with 16 of 16
argmax agreement and the same worst logit difference 0.2559 against logits reaching +/-18.37 as
before the fusion, s2 1/1, s4 1/1, s7g 1/1, s7j 1/1, s8 prefix 2/2, the server 19/19
(`elem4-fusion-gates.log` in `fourlane-s4-forward-evidence/`).

With 8.35 and 8.36 together the step is 82.3 -> 77.4 ms and 46.74 -> 51.66 tok/s against the
operating point the goal started from (85.58 / 46.74), with every change inside the parity gates.
What is left in `layer_res4` and `forward_looped_res4` is a long tail of once-a-step families (the
weightless step-start norm, the onorm, the softcaps, the rope uploads) worth a fraction of a
millisecond; the next real slice is the weight path's dequant instruction stream itself
(probe-gated NVFP4 `mma.sync` stage B), and the n-gram speculative decode that amortizes the
whole step across verified tokens. Provenance unchanged: FlashInfer's plan-and-run grid shape
(Apache-2.0) at elementwise scale, per 8.34's repricing.

### 8.37 N-gram speculative decoding, the greedy first cut: draft from the lane's own history, verify in the chunk's weight pass

The technique is llama.cpp's n-gram speculative family (MIT, `docs/speculative.md`): no draft model
exists for this checkpoint, so the drafter is the lane's own context. `spec_draft` proposes the
greedy token first (free, from the lane's stored logits -- the token the eager step would emit
anyway) and continues it by n-gram match, lengths 3 then 2 then 1, most recent occurrence first,
inside a 65536-token scan window. The verify is the eight-position prefill chunk -- one weight pass
for all eight positions -- with `head_all` returning every position's logits, and `spec_accept`
keeps the longest prefix the rows' own argmax agrees with. `batch_step_duty` gained a `spec`
flag (default off, so every existing caller is unchanged) that lets a greedy, penalty-free
decoding lane take the chunk slot as a verify; `spec_k` caps the draft, and `spec_k = 1` is the
drafter disabled -- the same schedule with nothing speculated, which is the reference an enabled
drafter is gated against. The bookkeeping stays inside the slot's own shape: the accepted prefix
advances the lane's position, row `take - 1` becomes its stored logits (its argmax is the
correction a rejected draft leaves), and the step that follows writes that correction at the
position it belongs to. Sampling requests and requests with repetition penalties are not
speculated: the draft must reproduce exactly the token the lane's own sampler would emit, which
the seeded draw does not pin -- lossless rejection sampling is a later, separate piece.

One find mattered more than the mechanism: the chunk's eight rows share one batched activation
quantisation, so every row's logits carry a little noise from the other rows' values -- the same
cross-batch parity class that makes a chunk's logits depend on its boundary (s6's 0.1306) and
that the engine's gates already price. The verify's pad rows sit in that batch: padding with the
last drafted token flipped a near-tied argmax (the gate workload's model cycles its own prompt
pattern, so the cycle's tokens are near ties), while padding with the greedy token -- a real
token the model chose, and exactly the drafter-disabled reference's pads -- held every comparison
exact. The pads are therefore the greedy token, and the reason is in the comment at the call.

Gates (`zz_s9_spec.blood`, logs in `fourlane-s4-forward-evidence/spec-decode-gates.log` and
`spec-decode-measure.log`): the drafter-on arm answers the drafter-off arm token for token, and
both matched the eager schedule exactly on these workloads -- 24 of 24 and 8 of 8, the
cross-weight-pass comparison holding at greedy on this material. The unit tests pin the drafter's
walk and the acceptance's prefix rule without the model. The regression set is unchanged: s2
1/1, s4 1/1, s7g 1/1, s7j 1/1, s8 2/2, four lanes 7/7, the server 19/19.

The measurement, honestly: at this workload's acceptance -- 1.11 tokens a verify on the
patterned prompts, 1.0 on the repeated-token lane -- the verify chunk costs about what it
returns. Drafter on: 13 iterations, 1094.8 ms for 24 tokens against the eager schedule's 15
iterations, 762.0 ms; the repeated-token lane 12 iterations against 16 at wall parity. At these
costs the break-even is roughly four accepted tokens a verify, which repetitive agent traffic is
the case for and synthetic token soup is not. The flag is off by default; the server-side
per-request opt-in and the acceptance a real workload offers are the next piece of this thread.

A gate finding from the same day, recorded not fixed: `zz_s7_lane_engine`'s exact-equality test
is red at the goal's own baseline. A bisect across every engine commit of this branch
(`s7-gate-bisect.log`) shows the identical failure at a474c753 -- lane 1 agrees 2 of 3, worst
final logit difference 3.89 -- so it predates everything this branch did: a cross-batch
near-tie argmax flip of the same parity class, compounding over a generation exactly as
speculative decoding's first draft of this section feared. Its gate needs its own decision --
a reference that shares the chunk boundaries, or a parity bound -- and that is a separate
change from this one.

### 8.38 Stage B probed and closed: the native NVFP4 mma executes on sm_120a, W4A4 numerics fail, and the mixed fp8 x fp4 kind does not exist

The design study's probe-gated stage B -- feed the weight codes straight to a block-scaled NVFP4
mma, zero dequant -- is answered by a standalone probe
(`fourlane-s4-forward-evidence/nvfp4-mma-probe/`, run log `nvfp4-mma-probe-run.log`), and the
answer closes the item:

1. **The instruction exists and executes on this silicon.**
   `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
   compiles through the same NVRTC path the shim uses, in the operand form llama.cpp's ggml
   `mma.cuh` (`mma_block_scaled_fp4`, MIT, the on-box checkout, read at technique level) uses:
   d (4 f32), a (4 b32), b (2 b32), accumulate in place, then one scale register per side
   followed by an index pair -- `a_scale, {0, 0}, b_scale, {0, 0}` -- each lane packing its four
   k-group ue4m3 scales into one register's four bytes. Semantics measured on the card: the
   scale product multiplies through per k-group (uniform 2.0 scales quadruple the tile,
   1024 -> 4096, exactly the (e2m1 4.0 code)^2 x 64 k x 2 x 2 the arithmetic says), and one A
   register covers half the k extent. The probe log's "expect" annotations are stale comments
   from an early draft that mistook the packed nibble 6 for 1.0 -- it is e2m1 code for 4.0, so
   the hardware's numbers are the correct ones.

2. **It requires the 'a' arch.** NVRTC accepts the source for plain compute_120, but ptxas
   refuses the instruction on sm_120 ("Instruction 'mma with block scale' not supported on
   .target 'sm_120'") and accepts it on sm_120a; the driver (595.91.07) JIT-loads sm_120a PTX
   fine, so an 'a' feature costs the shim only an arch attempt. Recorded for whenever an
   'a'-family instruction is wanted.

3. **W4A4 is numerically dead for this engine.** Host-measured on synthetic activations against
   random e2m1 weights at K=4096: quantizing activations to nvfp4 blocks (per-16 absmax ->
   ue4m3 scale -> e2m1 codes) costs **160% of the dot product** -- an order of magnitude past
   the 0.28-logit gate, and consistent with llama.cpp shipping W4A8 rather than W4A4 on the
   few-row path. The native mma requires both operands e2m1, so it cannot be used without W4A4.

4. **W4A8 has no tensor-core path here.** e4m3 activations measure at 1.45% dot error (fine),
   but the mixed kind `mxf8f6f4` refuses every e4m3 x e2m1 combination at m16n8k64 under the
   required pair-index scale form ("Incorrect instruction type specified for mma with shape
   '.m16n8k64'") -- brute-forced across scale_vec 2X and 4X, A-register counts 4 and 8, and both
   type orders (`mixed-kind-bruteforce.log`). The mixed fp8 x fp4 block-scaled mma does not
   exist on sm_120a in this toolkit (CUDA 12.9).

Repricing: the weight path's current design -- the byte-table dequant feeding f16 mma with the
hi/lo activation split -- stays. There is no native fp4 route to replace it on this silicon,
and its numerics are the ones the gates already accept. What remains on the weight slice is
scheduling (PDL, L2 read-ahead, per Basalt's playbook) and possibly an lop3-based dequant
replacing the lut16 shared-memory lookups with in-register bit arithmetic -- instruction-count
work inside the existing kernel, not a stage B.

Provenance: the technique question is llama.cpp's Blackwell NVFP4 MMQ (MIT, PR #22196); the
working operand form was verified against the on-box ggml checkout's `mma.cuh`, read at
technique level; the instruction set is NVIDIA's. No code was copied.

### 8.39 The request can ask for it: speculative decoding is a per-lane opt-in on the server

Speculative decoding (8.37) was a schedule flag a test could set; now it is a request field a
client can. The completion body's `"spec": true` is parsed by the same `admit4` that reads the
other knobs (the same `json_true4`, so `1` is accepted the way it is for `stream`), carried on
`Decision.Admit`, and set on the lane's slot at admission. The schedule's master flag at the
step call is the OR of the four slots' flags, and the pick pass still decides per lane from the
slot's own flag plus the cut's eligibility -- greedy, no penalties, two or more tokens still
wanted -- so a request that names nothing is served exactly as before, byte for byte, and a
request that asks while sampling is served without speculation rather than refused: the
losslessness of this cut is greedy, and the flag is a request, not a promise.

Gates (`spec-server-gates.log` in `fourlane-s4-forward-evidence/`): the server suite is 20/20
with the new parse test -- a body with `"spec": true` reaches the lane admitted -- and the
engine arms in `zz_s9_spec` set the slot flag explicitly and keep their exact comparison: the
drafter-on arm still answers the drafter-off arm token for token with acceptance 1.11 on the
patterned workload and 24-of-24 agreement with the eager schedule. The regression set is
unchanged: s2 1/1, s4 1/1, s7g 1/1, s7j 1/1, s8 2/2, four lanes 7/7.

What this does not yet claim: a wall-clock win. The acceptance a real workload offers is
still unmeasured (the synthetic workloads sit at the break-even), so the field is the
instrument, not the speedup: any client with repetitive traffic can now ask for speculation
and the counters in the step log say what it bought. The remaining piece of the thread is
lossless speculation for sampling requests, and the acceptance measurement on agent-shaped
traffic.

### 8.40 What a shared batch may flip: the lane-engine gate gets honest semantics

The lane engine's own gate -- four slots on one schedule, each answered exactly as it answers
alone -- has been red since before this work began. The bisect at the goal baseline (a474c753,
`s7-gate-bisect.log`) showed the identical failure at every commit: lane 1 agrees on 2 of 3
tokens, and nothing else in the suite moved. This was not a schedule bug, and the instrument
that settled it is worth recording.

The reference now records the top-two gap of the logits at every pick it makes. Rerun with that
instrument (`s7-flip-probe.log`), the flip is at lane 1's **first pick, which the alone path
decided by 0.0094 logits** -- while the same run measures the batch-shared activation
quantisation noise at 0.07-0.19 logits on the lanes that agree (and 0.18 on the admitted lane).
Exact cross-batch token agreement was a property the engine never had and cannot have: four
lanes share a batch, the batch's activation quantisation is shared with it, and any pick
decided by less than that noise can flip with nothing wrong in the schedule. The gate as
written was asserting the impossible.

So the gate now says exactly what the engine guarantees. The reference records each pick's
gap; a lane must produce all its tokens, and agree with the alone path exactly -- or diverge
for the first time at a pick the alone path itself decided by less than the parity bound
(0.28 logits, the constant the attention gates already use), reported with the gap that
decided it. After a divergence the continuation is a different trajectory, so the
final-logit bound (worst < 1.0) applies to the lanes that stayed on the reference's. The
admission and ring-wrap blocks carry the same rule; on this run they agree exactly (3/3
admitted, 3/3 and 2/2 wrap, worst agreeing-lane logit difference 0.187), and the exemption
fires exactly once, where it should: lane 1, pick 0, 0.0094 logits (`s7-lane-engine-gate.log`,
green 1/1).

What the gate still catches, it catches harder than before: a short or dropped output (new
length asserts), a divergence at a decided pick (the flip must sit inside 0.28), logit drift
beyond 1.0 on any lane that never diverged, and every scheduling, admission and ring-wrap
behavior it always checked. The one comparison it can no longer fail is the one no
batch-shared-quantisation engine can pass; near-peer engines live with batched-numerics
variation implicitly, and the near-peer study's most load-bearing unknown -- what the parity
gate means for computation changes -- is now answered for the cross-batch case: bounded
parity, not token identity.

### 8.41 Programmatic dependent launch probed on sm_120: overlap is real, but not for this kernel's shape

The near-peer roadmap's weight-path item named PDL (Basalt's playbook) as the scheduling lever
behind the GEMM. The probe (`pdl-probe/pdl_pair.cu` + `bench_pdl.c`, log `pdl-probe.log`)
answers it for our silicon directly, NVRTC `compute_120` to driver JIT like the engine's own
path:

**PDL works on sm_120.** `griddepcontrol.launch_dependents` and `griddepcontrol.wait` compile
and execute; dependent-kernel sums are bitwise identical to serial launches; and
`cuLaunchKernelEx` with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` is accepted
by driver 595.91.07. The predecessor signals at the top of its body, the dependent does its
independent work, then waits before touching the predecessor's output -- the prologue-overlap
pattern exactly as CUDA documents it.

**Overlap has a hard precondition the first probe run exposed: free SMs.** With a predecessor
filling the machine (340 blocks, one full wave), the dependent's blocks cannot go resident and
PDL buys nothing -- pair time unchanged, whether the dependent read zero bytes or all 207 MB
of its weights before the wait. With a small predecessor (8 blocks, the shape of a real norm
kernel) and the full weight read done before the wait, overlap is nearly complete: a pair
costing 215 us serial runs 162 us with PDL against an 82 us predecessor -- the predecessor
almost disappears into the dependent's weight stream.

**But the engine-realistic variant is worth under 0.7% of a step.** The decode GEMM
(`gemm_nvfp4_k4t`) interleaves weight chunks with the activations its predecessor produces:
there is nowhere to stage the ~270 MB a layer call reads before the wait, so its pre-wait work
is a launch and a first chunk. Probed exactly that way (wait first, then the weight stream),
PDL recovers 0.1-0.8 us per boundary -- launch-gap hiding and nothing more. At a generous
500-700 kernel boundaries per decode step that prices the whole port at under 0.5 ms of the
77.4 ms step. Not taken: every launch in the shim would move to `cuLaunchKernelEx` and every
kernel string would carry trigger and wait placement, for a rounding error. Revisit only
behind a restructured GEMM that stages weights ahead of its wait (the probe says the payoff
is there: 60+ us a pair when the staging exists).

**The probe's corollary is the real weight-path lever, and it is not scheduling.** The same
207 MB the GEMM reads, streamed by a plain uint4 kernel, runs at **1,620 GB/s** on this card
(133.9 us) -- against the GEMM's ~750. The card delivers 96% of its measured ceiling to a
naive reader; the GEMM leaves half of it on the table through its own chunk loop. The next
weight-path work is the GEMM's achieved bandwidth -- buffering depth, load shape, block
count -- which is worth up to ~14 ms a step, not the ~0.4 ms PDL offers.

Provenance: programmatic dependent launch (trigger/wait/attribute) is NVIDIA CUDA
functionality (CUDA Programming Guide, "Programmatic Dependent Launch and Synchronization");
its use as a decode-loop scheduling lever is credited to Basalt (MIT), whose PR #804 reports
+4.7-6.2% decode from PDL with fusion and read-ahead -- a gain this probe attributes to
launch-gap and prologue overlap in their kernel shapes, and prices for ours.

### 8.42 The 750 GB/s wall is not the memory system: staging depth probed, TMA exonerated, the dequant path indicted

The GEMM reads the weights at ~750 GB/s where the card streams the same bytes at 1,620. Three
candidate explanations -- too-shallow staging, the TMA tile engine, and scheduling -- are now
probed and two are closed (`gemm-depth-sweep/`).

**Deeper staging does not help.** The kernel's staging ring was generalized from two buffers to
N (the generator `mksweep.py` rewrites the shim's own kernel source; `w_sweep.cu` is the
generated unit, `bench_sweep.c` the driver). Getting there required finding a real trap: the
staging offsets in the copy macros are `bf ? 8192 : 0` ternaries -- correct for two buffers,
silently aliasing every buffer above one onto buffer one for N >= 3. With real multiples of the
buffer stride, all depths are **bit-identical to the shipped kernel on the parity gate**
(worst 0.0136, the same value the engine's gates pin). And the sweep's answer is flat:
N=2 760, N=3 732, N=4 707, N=5 722 GB/s. Four outstanding 16 KB tiles a block buy nothing;
the ring was never the wall.

**The TMA tile engine is exonerated.** A probe (`tma2d_rate.cu`, `bench_tma2d.c`) streams the
GEMM's exact copy pattern -- 128 blocks, each its own 64 rows, 176 tensor tiles of 8192 B
through a 4-deep mbarrier ring, no compute, no x, no scales -- and sustains **1,599 GB/s**
(115.4 us for 185 MB). The 2D tile path delivers 96% of the naive stream rate at this shape;
the GEMM's copies could have the memory system nearly to themselves.

**So the wall is the kernel's own per-chunk critical path.** The GEMM spends ~1.56 us per chunk
(274 us / 176 chunks) while its copies need 0.65 us of pure memory time (115.4 / 176). With
N-stage rings the copies overlap the compute -- that is what the depth sweep proves -- and the
iteration time is the larger of the two: the compute itself. Per chunk each thread walks four
k-tiles through two `lut16` shared-table lookups, a scale-table lookup, and two packed
multiplies before the mma, and the dependent shared-memory latencies stack into a path longer
than the copy time. The memory system idles ~60% of the iteration; the dequant table round
trips are the indictment.

This redirects the weight-path roadmap to its next item, the Marlin-lineage one: replace the
`lut16`/`slut` shared-memory table lookups with in-register bit math (lop3-class), and look
hard at the per-chunk `__syncthreads`-and-wait structure at the same time. The 8.41 probe
priced PDL at a rounding error; this arc prices staging depth at zero; the TMA engine at
full rate; what remains is the arithmetic between the loads and the mma -- worth up to
~14 ms a step if it can be brought under the copy time.

Provenance: N-stage mbarrier rings with `cp.async.bulk.tensor.2d` staging are the standard
Blackwell pipeline (CUTLASS SM100/SM120 kernels, Apache-2.0, technique level); the dequant
in-`lut` shared-table pattern is the engine's own; the in-register alternative is the Marlin
lineage (arXiv:2408.11743) as credited in the design study.

### 8.43 The GEMM ablation map: five structural levers eliminated with parity-exact probes, and where the 274 us actually goes

The 8.42 sweep left the GEMM's 274 us (754 GB/s) unexplained between a 115 us copy floor and
the kernel. This arc built an ablation series -- every probe a transformation of the shim's own
kernel source, every parity-exact variant bit-identical to the shipped kernel on the gate value
(worst 0.0136108) unless it is a floor probe by design (`gemm-depth-sweep/`, generator
`mksweep.py`, driver `bench_sweep.c`, log `sweep.log`):

| variant | change | us | GB/s | verdict |
|---|---|---|---|---|
| shipped | -- | 276 | 754 | the baseline |
| n2..n5 | 2..5 stage ring | 276-295 | 707-754 | depth does nothing |
| q | lut16 table -> in-register PRMT dequant | 295 | 707 | slower: the ALU costs more than the lookups |
| w | 17 TMA ops/chunk -> 3 (padded x tiles) | 277 | 754 | op count does nothing |
| x | x staged in shared -> direct global reads | 442 | 471 | much slower: L2 latency chains into the mma |
| z | compute reduced to 2 dependent loads | 186 | 1120 | the pipeline floor |
| m | compute's loads -> constants, mma kept | 205 | 1018 | the mma+mul issue cost in isolation |

The decomposition these numbers give: of the 276 us, roughly 115 is the TMA copy stream at its
measured rate, roughly 70 is the barrier/sync/scale path even with no compute at all (z's gap to
the pure-tile probe), roughly 20 is mma+mul issue with no loads (m's gap to z), and roughly 70
is the cost of the real 32 shared loads a chunk chained around the mma (the shipped kernel's gap
to m). The tensor cores are nowhere near saturated -- removing every load and keeping every
mma costs 20 us. The wall is shared-load issue and latency binding the fragments, and a
per-chunk barrier path that costs a third of the kernel on its own.

What this buys for the next pass, in order of expected value per unit of risk:

1. **Halve the x loads.** Each thread reads a0h/a2h (and lo) as four separate u32 shared loads
   a k-tile, sixteen a chunk. A thread's four hi values are four known dims of one position;
   repacking the split layout so they sit contiguous turns each pair into one u64 load --
   eight loads a chunk instead of sixteen, on the largest single load class.
2. **The barrier path's 70 us.** Nothing in the ablations explains it as anything but the
   mbarrier observation and sync structure itself; a probe that times the ring without the
   per-chunk `__syncthreads` (single-issuer, the pure-tile probe's shape) is the first cut,
   then the scale-load placement.
3. What is now known NOT to pay, and should not be tried again: deeper rings (flat), PRMT
   dequant (regresses), padded-x single-copy TMA ops (no change), direct-global x (regresses
   badly), and -- from 8.41 -- PDL.

The honest ceiling this map leaves: ~180-200 us (1000-1150 GB/s) from load restructuring and
barrier work without touching the pack format -- about 6-8 ms a step. The 130 us class
(compute under copy time) requires the pack-swizzle redesign (adjacent code bytes per lane,
u16 code loads), a pack-format change gated on its own parity pass.

Provenance: the ablation method is ours; the u64/uint4 fragment-staging pattern is standard
GEMM practice (CUTLASS SM100 pipelines, Apache-2.0, technique level); the PRMT dequant probe
follows the Marlin in-register lineage (arXiv:2408.11743) and is recorded as a negative result
on this kernel's shape.

### 8.44 The u variant ships: interleaved hi/lo staging halves the x shared loads, and the 8.43 "bug" was a harness bug

The 8.43 map left the u variant (uint4 x loads) marked BUGGY at 262 us. Re-running it
through a minimal-shape checker (`check_ugemm.c`, rows=64 cols=512, one block, full
per-output dump) showed all-zero outputs and -- the decisive probe -- a *nondeterministic*
pass/fail across identical runs. The cause was not the kernel: the sweep harness passed
eleven kernel parameters to `x_split8i`, which takes ten, so the `cols` argument read the
low 32 bits of the workspace *pointer*. When that truncated address exceeded the largest
column index the split went fully live and parity passed; when it did not, the split wrote
zeros and the GEMM produced zeros (`gemm-depth-sweep/check_ugemm.c`, `w_bisect.cu` -- the
u3/u4 bisect variants that isolate copy count from read width both failed identically,
which is what pinned the cause outside the kernel). With a correct ten-entry argument
array (`bench_sweep.c`, `sweep-u-fixed.log`):

| variant | us | GB/s | parity |
|---|---|---|---|
| shipped (16 x 512 B copies, 4 scalar u32 loads a k-tile) | 274.4-276.5 | 754-760 | worst 0.0136108 |
| u (one 8704 B interleaved copy, one uint4 load a k-tile) | **270.3** | **771** | worst 0.0136108, identical nbad |

Three runs, identical to the microsecond. The 262 us / 795 GB/s of the poisoned
measurement is retracted: with the split doing its real work the number is 270.3 us /
771 GB/s, a 1.5-2% gain. Numerics are bit-identical -- same f16 values in the same mma
order, only the load widths changed.

Shipped into the shim (`BI_TMA_SRC`): `x_split8i` writes chunk-major
[chunk][pos][272 u32] with the four words of each (kt, t4) quad holding
[hi{2t4,2t4+1} | hi{+8} | lo{2t4,2t4+1} | lo{+8}], one 8704 B bulk copy stages a chunk
(expect_tx 8192+8704), and the dot loop reads one uint4 where it read four scalar u32.
Both call sites (the eight-position `bi_gemm_nvfp4_tma` and the four-lane decode
`bi_gemm_nvfp4_k4t`) now share one interleaved workspace. Gates all green
(`gates844-u-interleave.log`: s2, s4, s7j, s7g, s8, s7_lane, s9 3/3, resident 7/7,
serve4 20/20 -- 40 cases, 0 failures).

**Four lanes at 262144: 76.9 ms a step (51.99 tok/s aggregate), from 77.43 ms --**
the predicted 0.4-0.6 ms, confirmed twice (76940/76859 us, `zz_s5_262k -k timed whole`).
Cumulative from the goal's 85.58 ms start: 8.9%, with the weight-read slice now at
771 GB/s effective.

Provenance: the interleaved fragment-staging and wide-load pattern is standard GEMM
practice (CUTLASS SM100 pipelines, Apache-2.0, technique level, as recorded in 8.43);
the harness fix and layout are ours.

### 8.45 The barrier path falls: register scales and a tid-0 consumer gate replace the per-chunk __syncthreads

The 8.43 map left ~70 us of the 270 us GEMM in the barrier/sync/scale path. This arc took it
apart with three probes (`gemm-barrier-sweep/`, generators `mk_barrier*.py`, driver
`bench_barrier7.c`, log `sweep-b7.log`), all parity-checked against the same reference:

| variant | change | us | GB/s | parity |
|---|---|---|---|---|
| u (shipped 8.44) | per-chunk __syncthreads, staged shared scales | 270.3 | 771 | worst 0.0136108 |
| b1 | no in-loop sync at all (racy floor probe) | 227.3 | 917 | racy by design |
| b6f | all-thread mbarrier sync, prologue sync fixed | 292.9 | 712 | passes, SLOWER than syncthreads |
| **b7** | **register scales + tid-0-only consumer gate** | **256.0** | **814** | **bit-identical, 3/3 runs** |

Two lessons from the failures. First, the per-chunk `__syncthreads` was doing double duty:
the obvious buffer-overwrite gate, and the not-obvious ordering of the *shared scale
pipeline* -- the staged scale write for chunk c+1 races the scale read of chunk c-1 on the
same slots, and a syncthreads-free variant that only fixes the buffers still fails parity
(b5). Second, replacing a block rendezvous with an all-thread mbarrier wait is a *loss*
(b6f: 292.9) -- 1024 arrivals plus a polling wait cost more than bar.sync.

b7 removes the need for the rendezvous instead of replacing it. Each thread's four scale
bytes a chunk live in registers (`scur[4]`/`snxt[4]`, prefetched two chunks ahead), so there
is no shared scale slot to order at all -- the only remaining hazard is the copy
overwriting a buffer in flight, and only tid 0 needs to care: every thread arrives
`cbar[buf]` after its mma reads, and tid 0 waits that arrival phase before issuing the copy
of chunk (c+1) into the buffer last consumed at (c-1). Every other thread waits on nothing
but the data barriers. The prologue keeps one `__syncthreads` (after mbar init) and the
epilogue keeps its reduction sync; the loop itself is sync-free.

Shipped into `BI_TMA_SRC` (the 8.44 interleaved layout unchanged). Gates all green
(`gates845-b7.log`: 37 cases, 0 failures -- s2, s4, s7j, s7g, s8, s7_lane, s9 3/3,
resident 7/7, serve4 20/20).

**Four lanes at 262144: 73.8 ms a step (54.17 tok/s aggregate), from 76.9 -- a 4% step
gain**, confirmed twice (73846/73815 us, `zz_s5_262k -k timed whole`). Larger than the
2 us-per-call sweep delta alone would predict: the register scales also remove the staged
scale bytes from every chunk's shared traffic and the scale loads from the issue path.
Cumulative from the goal's 85.58 ms start: **13.7% down, 46.74 -> 54.17 tok/s**. The
weight-read slice now runs 814 GB/s effective against the 1.69 TB/s ceiling.

The floor probes say what is left: b1's 227 us is the no-sync floor, so ~29 us of
per-chunk cost remains in b7 (the tid-0 gate and the arrivals), and a deeper ring to
loosen the gate further is blocked by the 48 KB static-shared cap (depth 3 of scode+sxhl
alone would exceed it). The honest remaining GEMM headroom without a pack-format change is
now ~30-50 us a call; the next structural lever is the codes-side load class (lut16
lookups), then the pack swizzle.

Provenance: the mbarrier consumer-arrival pattern and register-resident operand staging are
standard producer-consumer GEMM pipeline practice (CUTLASS SM100 pipelines, Apache-2.0,
technique level, as credited in 8.43/8.44); the race decomposition and the tid-0 gate
design are ours.

### 8.46 The post-8.45 cost map: the GEMM's structural end, and the attention slice sized as the next arc

Two measurements close out the GEMM arc and pick the next one.

**The GEMM's remaining 100 us, decomposed** (`gemm-barrier-sweep/` extended with
`mk_floor7.py`, `bench_floor7.c`, `w_floor7.cu`): the z/m floor probes re-run against the
shipped b7 structure, so the slices are honest for the kernel as it now runs:

| variant | change | us | what it isolates |
|---|---|---|---|
| b7 (shipped 8.45) | -- | 256.0 | the whole kernel |
| z7 | compute -> 2 dependent shared loads | 147.5 | the new floor: copy stream + gate + arrives + scale regs |
| m7 | x/code loads -> constants, mma+mul kept | 202.8 | the mma+mul issue cost alone |

So 256 = 147.5 (stream and gate -- of which the pure-tile probe still says ~115 is the
TMA stream and ~32 the tid-0 gate/arrive path) + 55.3 (mma+mul) + 53.2 (the real shared
loads: codes bytes, lut16 lookups, x uint4s). The three levers against those slices are
all recorded dead ends or pack-format work: PRMT in-register dequant regressed (8.43 q),
the x loads are already one uint4 a k-tile (8.44), deeper rings to loosen the gate are
blocked by the 48 KB static-shared cap, and halving the codes/lut class requires the
pack-swizzle (adjacent code bytes per lane, u16 loads) -- a pack-format change with its
own parity pass. The weight-read slice now runs 814 GB/s of the 1.69 TB/s ceiling; the
GEMM arc parks here at 256 us and the attention slice takes priority, because:

**The attention slice is 25x off its floor.** The shipped fused full-span call at
262136 positions, one lane, eight positions (`prefill-attn-fused-s7j.log`, the current
fused kernel, parity-exact against the split path): 2934 us a call reading 134 MB of KV --
**46 GB/s effective** against a 1.69 TB/s ceiling and a ~79 us memory floor. The batched
call before fusion was 3886 us, so the fusion took 1.3x; the design study's tensor-core
route (GQA head-packing into the mma M dimension, `mma.sync` m16n8k16 with int8-KV
dot products and online softmax) projects ~300-500 us for this exact call shape at
60-75% of bandwidth -- a 6-10x lever on the slice, and the slice is the better part of
the step's non-weight time. The next arc is that kernel: probe harness first (the s7j
bign bench is the instrument), parity against the split path, then ship behind the
existing gates.

Provenance: floor-probe method ours (as 8.43); the attention target and its tensor-core
route are the design study's (DESIGN-STUDY.md section 4.1; FlashInfer GQA head-packing
and FlashAttention online-softmax, Apache-2.0/MIT, technique level as credited there).

### 8.47 The step's dominant slice, measured: decode attention is 70% of the 73.8 ms, running at 182 GB/s

Two instruments close the gap 8.46 left open. `zz_s7j_bign.blood` gained a BIGN_M mode --
the same sweep run through `kv_attn_batch_m`, the tensor-core kernel the engine's prefill
actually calls (8.24/8.25), which no log had ever timed at the served shape; and
`zz_s7k_decode_attn.blood` is new -- the s7g fixture at the served context, timing the
decode path's own launch pair (`kv_attend_dev4`, the `l4` kernel) over a full-span layer
at 262144 positions, four lanes, batched against serial (bit-identical, as s7g's smaller
cap already required):

| call | shape | us | GB/s |
|---|---|---|---|
| BIGN_M (prefill, mma kernel, engine path) | 262136, 1 lane, 8 positions, 134 MB | **797-826** (85/170 groups; wave-quantized: 128 groups pays 1055) | 162-168 |
| BIGN_FLASH (fused scalar) | same | 2929 | 46 |
| BIGN_BATCH (split scalar) | same | 3885 | 34 |
| **l4 batched (decode path)** | **262144, 4 lanes, 537 MB** | **2951.6** | **182** |
| l4 batched, windowed | 2048, 4 lanes, 4 MB | 37.6 | 112 |

The correction to 8.46: its "25x off the floor" number was the scalar fallback's, not the
engine's -- prefill attention is the mma kernel at ~800 us a layer-call. And the step
arithmetic, which 8.46 could not close, now closes: 17 full-span calls at 2.95 ms plus
51 windowed at 0.038 ms is **52.1 ms of attention in a 73.8 ms step** -- against a memory
floor of 9.1 GB / 1.69 TB/s = 5.4 ms. The weights, at 18 GB and the 8.44/8.45 GEMM's
814 GB/s, are ~22 ms. Attention, not weights, is the step's dominant slice at **182 GB/s,
9.3x off the card's streaming ceiling**.

Both attention kernels sit in the same 162-182 GB/s band, and the shape of the limit
differs by kernel: the scalar `l4` path is issue-bound (the design study's 57-instruction
diagnosis, unchanged); the mma kernel stages K tiles through 68 KB of dynamic shared with
one 256-thread block a SM -- 8 warps of latency to hide per SM, and its sweep shows wave
quantization (85 groups of 2-block waves beats 170), the signature of a machine that is
neither saturated nor latency-hidden. The next arc attacks that: Q in registers instead
of the 64 KB shared tile (the block-head count drops, occupancy rises), a register
double-buffer for the K tile's global loads, and the same floor-probe discipline the GEMM
arc used (z/m-class variants against this bench) before anything ships. The prize is the
largest single number left in the engine: attention at even the GEMM's 814 GB/s takes
the step from 73.8 to ~34 ms.

Provenance: measurement instruments ours; the tensor-core route and its projection are
the design study's (DESIGN-STUDY.md section 4.1; FlashInfer GQA head-packing,
FlashAttention online-softmax, Apache-2.0/MIT, technique level as credited there).

### 8.48 Two negatives on the mma attention, and a methodological trap the probes set

The 8.47 map said the mma kernel runs 797-826 us against a 317 us data floor, with three
suspects: the per-tile Q shared reloads (128 a thread a tile), the 16-position tile with a
barrier pair, and the per-fragment int8->f16 conversions. The standalone harness
(`attn-mma/`, rebuilt at /tmp: `attn_bench3.cc` with the k16 diagnostics optional) took
the first two apart, and both probes came back negative in the instructive way:

| probe | change | us (85 groups) | verdict |
|---|---|---|---|
| m (shipped) | -- | 773-797 | baseline |
| mA | Q A-fragments hoisted to 64 u32 registers | **4192** | 5.4x REGRESSION: the kernel already lives at the register edge (dreg[64] accumulators + fragments); the hoist spills to local memory |
| mz | compute stripped, staging + both barriers kept | 1254 | *slower than the full kernel* |
| mz1 | mz minus the loop-end barrier | 1236 | the second barrier costs ~18 us, not the 480 |

The mz/mz1 pair is the trap: a stripped kernel cannot be slower than the full one unless
the probe is measuring the compiler, not the kernel. The full body lets nvcc software-
pipeline the staging loads across the barrier pair (the cells pointer is `const
__restrict__`, so global pre-loads move freely); the tiny stripped body collapses that
pipelining and exposes a ~6 us latency per tile that the real kernel never pays. The
z-probe discipline that decomposed the GEMM cleanly (8.43, 8.46) does not transfer to a
one-load-per-thread-per-tile loop with a barrier in it -- recorded so the next arc does
not walk into it twice.

What stands as evidence after the negatives: the shipped kernel's 773-797 us at 162-168
GB/s, its wave quantization (8.47), one 256-thread block a SM with 8 warps of latency to
hide, and the barrier pair per 16-position tile costing at most ~18 us (mz - mz1). The
instruction-level suspects (Q reloads, cvt chains) are now known NOT to be the wall: the
wall is latency at 8 warps per SM. So the next build is the decode-shape mma kernel
(`m4`): four lanes a position each, where the Q residency collapses from 64 KB to ~2 KB
(4 x 16 rows instead of 8 x 16), the shared budget drops to the tile, and the block
count per SM rises -- occupancy is the lever the evidence points at, and the decode path
(52 of the 73.8 ms step, 8.47) is the shape that pays for it.

Provenance: probes and negatives ours; the pipelining insight is the compilers', the
occupancy diagnosis follows the design study's analysis (DESIGN-STUDY.md section 4.1).

### 8.49 The decode attention goes to the tensor cores: m4, 5.5x a layer, 70% of the step off

8.48 ended on the diagnosis -- the wall is latency at 8 warps a SM -- and named the build:
the decode-shape mma kernel, `m4`. It is in. `kv_attn_partial_m4` puts the decode attention
on the same `mma.sync` split-precision fragments `kv_attn_partial_m` proved (8.24's parity
class), at the shape the decode step actually runs: one position a lane, four lanes a
launch, the block one (lane, kv head, group) of 256 threads whose eight warps each walk
every-eighth 16-position tile with their own online-softmax state and their own shared
slice -- `__syncwarp` inside the walk, no block-wide barrier anywhere in the loop, and Q
residency 8 KB (16 head rows) instead of the batch kernel's 64 KB, so the block fits twice
a multiprocessor.

| path (one global layer, 4 lanes, 262144 positions) | us | effective GB/s |
|---|---|---|
| per-lane scalar (the pre-8.49 decode path, serial calls) | 2946 | 182 |
| m4 partial + fold through the engine, groups clamped to 64 | **771-777** | **~694** |
| m4 partial alone (bench, groups 85/170/340) | 534-600 | 895-1005 |

The standalone sweep (`attn-m4/`): 534 us at 85 groups, 554 at 170, 600 at 340 -- flat, so
the walk is bandwidth-true from one wave up, and 1005 GB/s at the best point is 60% of the
1.69 TB/s ceiling. Through the engine the pair costs 771-777 us and the count is clamped at
`KV_M4_GROUPS_MAX = 64` because the fold's table grows a slot a walker: measured across
clamp values 21-256 the total is flat (770-777 us), so the clamp buys a small partial table
for free. The kernel writes its per-warp partials into the `part8` scratch (eight slots a
group, one a warp -- exactly its shape), and the existing `kv_attn_combine_l4` folds them
launched with eight times the lane's group count; the windowed 51 of a step's 68 calls stay
on the scalar l4 pair, which keeps its bit-exactness (their spans never reach the wave).

Parity. The bench's per-lane merge against the scalar reference holds at worst 0.0089 with
per-lane spans and group counts exercised (128/128 lane-head blocks, including a lane with
fewer groups than the grid -- which found and fixed a real bug: an empty block's epilogue
wrote past its lane's table and clobbered the next head's partials; the epilogue now writes
only slots inside `groups*8`). `zz_s7k_decode_attn.blood` moved its global arm to the same
0.05 bound as `zz_s7j_bign.blood` (measured worst on its fixture: 1.2e-07) and times the
new path through the real call site: 2947 us serial -> 771-777 us batched.

Budget, measured. `zz_s5_262k.blood` at release, four lanes, timed whole: **47.0 ms a
step, 85.1 tokens a second across the four lanes** -- down from 73.8 ms / 54.2 tok/s at
8.47 and 85.58 ms / 46.7 at the goal's start, 1.57x this arc and 1.82x since. The
projection from the layer cost (17 x 775 us = 13.1 ms replacing 50.1) said ~37 ms; the
measured 47.0 keeps ~10 ms the layer timings do not explain -- the next decomposition pass
should re-split the step (the windowed 51 calls and the elementwise/launch slice are now
the largest named pieces). The attention floor (8.47) is 5.4 ms of KV reads; the m4 path
runs ~2.4x above its floor, the same headroom the GEMM carries.

Provenance: the kernel is our own (the compute sections extracted verbatim from our
`kv_attn_partial_m`, 8.24); the design follows 8.48's occupancy diagnosis. The warp-per-
slice, no-block-barrier shape is technique-level from the same FlashAttention-lineage online
softmax the m-kernel already credits (PERFORMANCE.md 8.24; FlashAttention MIT, FlashInfer
Apache-2.0); nothing read from any source. Evidence: `fourlane-s4-forward-evidence/attn-m4/`
(generator, both kernel variants, both benches, sweep and engine logs).

### 8.50 The step's remaining 10 ms, counted: 2294 launches, 2.65 ms of driver, and nine sync points

8.49 left the step at 47.0 ms against ~37 ms of named GPU work (weights ~22 at 814 GB/s,
17 m4 layers ~13.2, 51 windowed ~1.9). Two instruments close where the other ~10 ms lives:
a counting trampoline in the shim (`bi_launch_count` / `bi_launch_ns`, one increment a
launch, clock env-gated behind `BI_LAUNCH_TIME=1`), and `zz_s5_262k` printing the count for
the timed step. Measured at the 262K four-lane operating point:

| instrument | value |
|---|---|
| one decode step | 46.92 ms |
| kernel launches in the step | **2294** (33.7 a layer call, 68 calls) |
| host time inside cuLaunchKernel | 2.65 ms (1.16 us a launch) |
| phases: pass0 / entry / core / coda / head | 19.71 / 0.41 / 14.28 / 10.95 / 1.04 ms |

So the driver call is not the wall: 2.65 ms of 10. The rest decomposes into per-launch GPU
gaps across 2294 launches wherever the queue runs dry, and -- the structural piece -- nine
host sync points a step: the loop entry and the four mixers a pass run on the host, so each
is a blocking device-to-host read that drains the queue, host arithmetic, and an upload
after which the queue refills launch by launch while the card idles between them. The core
phase carries the eight mixer sync points and pays 14.28 ms for 32 calls whose GPU work
arithmetic puts at ~11.6; the coda's 18 calls (all windowed, no sync points but short
kernels) pay 10.95 for ~6.5. Short kernels plus an empty queue is exactly where per-launch
latency is visible -- the same signature the design study's launch-overhead item predicted,
now with a measured size.

The arcs this orders, by evidence:

* **A, the mixers and entry onto the device** (rank-16 LoRA matmuls; a GEMV-class kernel
  each). Kills the nine sync points and their drain/refill ramps, and is the prerequisite
  for any capture: a host-computed value inside the loop body is a barrier no graph can
  cross.
* **B, a launch-count diet**: 33.7 launches a call is norms, residual adds and scale
  applies as standalone kernels around seven GEMVs and the attention pair. Fusing the
  elementwise chain into GEMM epilogues (the norm+quant fusion every major engine ships)
  halves the count and halves the exposure of per-launch gaps.
* **C, CUDA-graph capture of the loop body** once A lands: the 10 ms prize is now measured,
  not assumed, and the loop body is static across the 68 calls.

Provenance: the instrument and its findings are ours. The fusion and capture patterns are
technique-level from the engines already credited (vLLM, SGLang, Apache-2.0; PERFORMANCE.md
section 4 / the near-peer study); nothing read from any source. Evidence:
`fourlane-s4-forward-evidence/step-decomp/` (the instrumented step log, the gate run).
### 8.51 The loop adapter leaves the host: entry and mixers as card kernels

Arc A of 8.50's list: the loop entry and the four cross-pass mixers a pass ran on the
host -- each a blocking device-to-host read, host arithmetic, and an upload -- are now
two card kernels, `loop_entry_l4` and `loop_mixer_l4`, one block a lane, the weights
resident since load. The snapshots they read (the anchor before the core, `mprev` at the
end of pass 0) are device-to-device copies on the kernel stream (`bi_copy`), so the whole
68-call body now runs without one host round trip: the prerequisite the capture arc (C)
names, and nine sync points gone.

Measured at the 262K four-lane operating point: step **47.0 -> 45.7 ms (87.7 tok/s
aggregate)**, entry phase 0.41 -> 0.14 ms, core phase 14.28 -> 13.02 ms, launches 2294 ->
2299 (the copies add twelve; the adapters drop their GEMM round trips). The honest
accounting against 8.50's estimate: the nine sync points cost ~1.3 ms, not the better
part of ten -- most of their drain/refill ramp was hiding under queued work already, and
the remaining ~9 ms of the 8.50 gap lives in per-launch gaps across the windowed-heavy
sections, which is arc B's (fusion) and arc C's (capture) territory. What A bought
beyond the 1.3 ms is structural: the loop body is a pure kernel DAG now.

Parity. `zz_s7l_loop_dev.blood` pins both kernels against the host twins on the
checkpoint's own weights, four lanes one launch: worst 1.2e-07, one ulp at stream scale
(bound 1e-05). The pin caught nothing less than the arc's own central bug, twice removed:
the first gate run failed with ten-logit drift, and the cause was the entry's combine
using the residual (which holds `mprev` at entry time) as its base instead of the anchor
snapshot -- the parity fixture had uploaded the anchor into both, so r == a hid it. The
fixture now uploads distinct values, so a base-vs-stream mistake cannot hide behind equal
inputs again. After the fix: the sixteen-token resident comparison holds argmax 16/16 at
worst 0.25 logits (bound 0.5), the lane engine agrees 9 of 10 picks with the one
divergence inside the test's own 0.28 batch-noise rule, and all 37 gate cases pass,
including s9 3/3 and serve4 20/20.

Provenance: the kernels are the host adapters' own arithmetic (glimmer_loop.blood,
ours); the fusion-into-one-launch pattern is the same technique-level borrowing the
engine already credits (vLLM/SGLang epilogue fusion, Apache-2.0; PERFORMANCE.md 4).
Evidence: `fourlane-s4-forward-evidence/loop-dev/` (the parity log, the gate run, the
step log).
### 8.52 The launch-count diet begins: four KV writes become one, 272 to 68 a step

The capture arc's (C) first cut is the cheapest launch batch there is: `kv_put_l4`, the
four lanes' KV writes as one launch per layer call -- `kv_put`'s own 128-thread body, a
block a lane, positions still host arguments. Bit-identical to the four calls it
replaces by construction (nothing inside a block moves), and the gates hold: 37/37,
s9 3/3, serve4 20/20.

Measured at the 262K four-lane operating point: step **45.67 -> 45.30 ms (88.3 tok/s
aggregate)**, launches **2299 -> 2095** (the 204 the four-per-layer writes cost), core
phase 13.03 -> 12.89 ms, coda 11.04 -> 10.96 ms. The per-launch saving is ~1.8 us a
launch -- the writes are tiny kernels, so this is the floor of what batching buys; the
same shape applied to the elementwise chain (arc B) is where the multiplier is.

The design note for the capture arc: positions stay host arguments here because six call
sites drive `layer_res4` with per-call position conventions, and a device-side position
table (the graph-safe form) is a coordinated change that belongs to capture itself --
there the whole parameter story (positions, spans, group tables) moves to device
memory at once, set once a step, and the body replays without parameter updates.

Provenance: ours. Evidence: `fourlane-s4-forward-evidence/launch-diet/` (the gate run,
the step log).
### 8.53 The LoRA branch goes lane-batched: twenty-four launches a layer call become six

The decode step's second-largest launch block was the LoRA branch: each of the 32 core
calls spent 24 launches on the adapter (six projection sites, four lanes each). The
`_l4` kernels batch the four lanes into one launch the way `kv_put_l4` batched the KV
writes: `blockIdx.x` is the lane, `blockIdx.y` carries the single-lane kernel's own grid,
the a/b weights are shared across lanes, and the h/x/y/gate buffers are the lane's own.
Nothing inside a block changes, so each lane's arithmetic is bit-identical to its
separate call -- the reduction order, the gate read, the scale, all of it. The prefill
path's first four positions go through the same kernels (positions 4-7 keep their
single-lane calls, same arithmetic).

Measured, one token step at 262144, four lanes: 45.30 ms to 43.69 ms, 88.3 to 91.56
tokens a second across the lanes, step launches 2095 to 1711. Phases: pass0 19.68,
entry 0.16, core 11.25 (was 12.89), coda 10.98, head 1.07 ms. The batched 8-position
prefill read drops from 9.79 to 8.74 ms a position. All 37 gates pass, including the
bit-parity fixtures.

The detour worth recording: the first wiring of the `b3` entry failed every
lora-exercising gate with `cuda.Error (tag 3)`, which reads as a device crash. It was
not one. compute-sanitizer memcheck on the failing test reported zero device-side
errors, and instrumenting the shim's two chokepoints -- `res_size` and the counted
launch -- printed the truth: the `b3` entry's own validation demanded
`(max(yoff) + max(out)) * 4` bytes from the qgkv buffer, 50176 where the buffer is
34816, because the three output segments (q, k, v) have different widths and only the
deepest segment's end is the cover. The same entry validated the three b matrices
against the widest output, rejecting k and v weights 16x smaller than q's. Every
kernel launched clean; the entry just refused, and the generic error mapping turned a
size mismatch into a `CopyFailed`-shaped tag. The fix is per-slot covers: y is checked
against `max(yoff_i + out_i)`, each b against `out_i * rank * 4` -- exactly the
single-lane entry's own checks, applied per lane.

Provenance: the lane-batched launch shape is the engine's own `kv_put_l4` pattern
(8.52); no external code read for this step.

### 8.54 The graph path is open: stream capture works on this rig, replay is bit-identical

The prerequisite for capturing the decode step: the shim now speaks CUDA graphs. Four
entries -- capture begins on the shim's own stream (mode RELAXED), capture ends with
the recorded graph instantiated and kept (cuGraphInstantiateWithFlags, the template
destroyed), replay is one cuGraphLaunch on the same stream, release destroys the
executable. A 16-slot registry with refused-not-freed semantics, the buffer pattern.
Blood-side: a `Graph` handle type beside `Buffer`, four `Gpu` service calls, and a
`GraphCaptureFailed` error variant appended to `cuda.Error`.

The rig check (`zz_graph_probe.blood`, kept as a regression test) records the same
elementwise chain the launch-count study used -- 200 iterations, 1400 launches --
eager as the reference, then captures the identical sequence and replays it. The
replay is bit-identical: max_abs_diff 0.0. Timing, 30 blocks each: eager 67.20 ms,
replay 61.38 ms, 1.09x -- the honest reading is that a dense chain of these kernels
is already GPU-throughput-bound, so replay buys little there. The win a full-step
graph chases is different: the real step interleaves host work between launches
(Blood dispatch, the span-group table, the m4-vs-l4 branch, per-projection clones),
and every gap that work opens is GPU idle a replay removes. How much that is, the
next step measures -- the engine wiring needs the lane positions in a device table
first, because a captured graph freezes kernel arguments and the positions are the
one thing that moves a step at a time.

No step-time change by design; the step measures 43.63 ms / 91.68 tokens a second,
unchanged within noise. All 37 gates pass.

Provenance: decode-graph capture as SGLang does it (arXiv:2312.07104, Apache-2.0)
and TRT-LLM's piecewise capture (Apache-2.0), at technique level; the CUDA driver
API is the vendor's own. No external code read.

### 8.55 The positions move to device memory: the parameter change a captured graph needs

A captured graph freezes kernel arguments, and the lane positions are the one value
that moves a decode step at a time. The `_pos` forms of the three lane-batched KV
kernels -- `kv_put_l4_pos`, `kv_attn_l4_pos`, `kv_attn_m4_pos` -- are the argument
forms' own bodies reading their position out of a device table instead: generated
from the shipped kernels by moving one source line, no arithmetic touched. A new
`kv_pos_put` writes the four lanes' values into the table each step, ordered on the
shim's stream ahead of whatever reads it -- launches or a graph replay, the ordering
is the same.

The table carries the span (`pos + 1`), the attention forms' own value; the put form
derives its write position as the span minus one, so one table serves both. That
semantic was the fixture's catch: the first wiring had the table carry the put
position, the attention spans came out one position short, and the linear parity
probe failed at 686 while the windowed one passed by the accident of equal span
counts over zeroed pages. `zz_pos_probe.blood`, kept as a regression test, now holds
both: put and attention, l4 and m4, linear and windowed, all bit-identical to the
argument forms (max_abs_diff 0.0 in every comparison, distinct data per lane).

No engine wiring yet -- the decode step still runs the argument forms, so the step
measures 43.64 ms / 91.65 tokens a second, unchanged within noise, and all 37 gates
pass. What this buys is the last prerequisite: the decode step's every launch is now
expressible with static arguments plus a 32-byte device table, which is the shape a
captured graph can replay. The group counts stay launch arguments because in the deep
regime they are constants per layer -- the span table's terminal row -- so the
capture takes them as they are, and the m4-or-l4 branch the host makes per layer is
constant there too (global layers sit at the wave, windowed layers under it).

Provenance: the device-side parameter move is the coordinated step the CUDA-graph
technique requires, as SGLang's decode capture and TRT-LLM's piecewise capture
(arXiv:2312.07104, Apache-2.0) do it; the kernels are the engine's own.

### 8.56 The decode step through a captured graph: bit-identical, and the honest answer is that it buys nothing here

The wiring a captured decode step needs is in and proven. `StepMode` selects how a token
step is issued: `step_eager()` (the argument forms, today's path), `step_capture(tab)`
(the `_pos` forms, the region from pass 0 through the coda recorded and then run once,
the graph handle riding out on the logits), and `forward_looped_res4_replay` (the gather,
the upload and the head eager -- the head downloads and the upload's host source is the
one thing a replay could not re-read -- then one 32-byte table write and one
`cuGraphLaunch` for the whole recorded region). The capture/replay fixture
(`zz_graph_step.blood`) answers the three questions: a captured step answers what an
eager step answers, max_abs_diff 0.0 on all four lanes' logits; a replayed step answers
the same, 0.0 again; and the timing is the number that matters -- eager 42.86 ms a step,
replay 43.02 ms, 0.996x.

That is a negative result, and it closes the question the design study left open. The
study projected a third to a half of a 33 ms overhead slice as launch gaps a graph would
remove. The 8.51-8.53 launch diet already took that slice apart: at 1711 launches under
43 ms the GPU holds 25 us of work per launch, and the Blood-side issue path -- the
interpreter, the span-group table, the per-projection clones -- hides entirely under
execution. A replay replaces 1700 submissions with one and the step does not move,
because the step was never waiting on submissions. The 8.54 probe said this on a dense
chain; the whole step now says it at the operating point.

Where this leaves the roadmap: the step is GPU-bound, and the slices that remain are
weight read and attention. The graph plumbing stays -- capture and replay are proven,
bit-identical, and free to keep for the day the schedule grows host work again (a
sampling loop on the card, a scheduler admission mid-step) -- but the next gains are
where the bytes are: the weight-read bandwidth push (the 8.50 evidence-ordered item)
and speculative decoding, which amortizes the weight read across accepted tokens. All
37 gates pass; the step measures 43.66 ms / 91.62 tokens a second, unchanged.

Provenance: decode-graph capture as SGLang does it (arXiv:2312.07104, Apache-2.0) and
TRT-LLM's piecewise capture (Apache-2.0), at technique level; the negative result is
the rig's own measurement.

### 8.57 Speculative decoding at depth: the acceptance the drafter really achieves, and it pays

The design study left spec decoding at 262K bounded, not measured: the break-even was
computable from pieces already in hand -- a verify chunk at 262144 costs 69.95 ms against
a 43.66 ms decode step, so acceptance above 1.60 accepted tokens a verify pays -- but the
acceptance the n-gram drafter achieves at depth was a band extrapolated from llama.cpp and
Lookahead reports at short context. `zz_s9b_deep.blood` measures it: one lane, 32768
copies of token 279 (the most repetitive material a drafter can be offered, the upper
bound of acceptance), 32 greedy tokens wanted, three lanes parked, the scheduler's
chunked prefill (duty 1, most remaining, 3641 chunks, ~320 s a wall) outside the clock and
decode alone timed, eager against spec with k=8 -- the batched verify the prefill path
already reads the weights once for eight positions.

The numbers, at 32768 positions deep:

  eager   31 iterations, 1031.8 ms, 33.3 ms a step, 31.0 tokens a second
  spec     9 iterations,  822.3 ms, 91.4 ms a verify step, 38.9 tokens a second, 1.25x
           9 verifies, 23 tokens landed from drafts, 2.56 accepted a verify

Two findings. First, acceptance holds at depth on repetitive material: 2.56 accepted a
verify at 32768 positions, well above the 1.60 the 262144 envelope demands. If that
acceptance transfers to full depth, the per-lane rate there is 43.66 / 69.95 x 2.56 =
1.60x -- the verify pays each drafted position's full-context attention once and the
weight read not at all per extra accepted token, which is the trade that makes the
mechanism worth its attention tax. Second, the eager agreement is 11 of 32, and that is
the documented parity band, not a bug: eager decode runs the k4-step weight-pass shape,
the verify chunk runs the batched-prefill shape, and the two agree to the 0.28-logit
gate, not bitwise -- on a degenerate all-one-token prompt the argmax flips are frequent.
The lossless property the mechanism does claim is in `zz_s9_spec.blood`: with the
drafter enabled against itself (spec_k = 1, both arms the same verify-chunk-plus-step
machinery) the schedule answers token for token what it answers with nothing speculated.

Where this leaves the roadmap: the acceptance side of the 262K question is now a
measured number with a projected speedup attached, and the workload dependence is named --
repetitive agent traffic is where the 2.56 lives, creative text is nearer 1.0. The next
gains remain the weight-read bandwidth push (the 8.50 evidence-ordered item) and, behind
it, lossless sampling-path speculation for temperature-greater-than-zero requests, which
the drafter currently refuses. All 37 gates pass; the four-lane step measures 43.66 ms /
91.62 tokens a second, unchanged -- this section adds a measurement, not a schedule
change.

Provenance: the n-gram drafter is the llama.cpp speculative family at technique level
(MIT, docs/speculative.md); the batched verify is the engine's own prefill path; the
break-even arithmetic is the rig's own measurement. No external code read.

### 8.58 Sampling requests speculate too, losslessly: the seeded draw as the draft's first token

The 8.37 cut refused a request that samples, because an n-gram draft carries no
probabilities to be reweighted -- the textbook objection to speculative decoding without a
draft model. The engine's own sampler dissolves it: `pick_n`'s draw is a pure function of the
row and the position (`seed + out.len()`, no carried RNG state), so the draft can take the
seeded draw as its first token and the acceptance walk can keep exactly the prefix where the
draft matches the draw the lane's own sampler would have made at that position. A right
draft is the draw; a wrong one leaves the row whose draw is the next step's correction --
the greedy walk's argmax shape, one level up. That is lossless by construction, not
statistically: the emitted stream is the seeded stream wherever the draft is right, and
wherever it is wrong the correction comes from the same row through the same seed.

The wiring is small and shaped like the greedy path it sits beside: `spec_draw` (the seeded
`pick_n` over a row), `spec_draft_s` (the seeded draw first, then the same n-gram
continuation) and `spec_accept_s` (the draw-agreement walk, row `i - 1` drawn with position
`at + i`'s seed) in `glimmer_spec.blood`; the schedule's verify branch picks the sampled or
greedy pair by the slot's temperature, and the eligibility gate drops its
`temperature <= 0` clause. A request that names repetition penalties still never speculates:
the penalty counts move with every accepted token, so the draw a draft would have to
reproduce changes underneath it. At temperature zero every seeded draw is the argmax, so the
sampled walk degenerates to the greedy walk exactly -- pinned as an assertion, not a hope.

Gates (`zz_s9c_sample.blood`, now in the suite): the walk against seeded draws computed by
`pick_n` itself accepts exactly the agreeing prefix and stops at the first mismatch; and a
temperature-0.8 lane through the whole schedule with the model is deterministic token for
token across two runs through fresh caches, holds the mechanical invariants, and answers
with eager agreement of 7 of 8 (the documented k4-step vs chunk parity band, sampling on
top). All 39 gates pass; the four-lane step measures unchanged.

The honest measurement, and the one that bounds the win: at temperature 0.8 on the
repeated-token workload the acceptance is exactly 1.0 a verify -- only the constructed
first draft token lands, the n-gram continuations never match the draws, and the arm is a
wash in wall-clock (599 against 603 ms). The 2.56 of 8.57 is a greedy-lane phenomenon; a
sampling lane buys from an n-gram drafter only what the temperature leaves near the mode.
So the open measurement this arc leaves is acceptance against temperature (0.2 against 0.8,
at depth), and the structural next step for sampling lanes is a drafter that proposes
sampled continuations rather than n-gram ones -- which without a draft model is the
loop-native self-speculation item of the design study, behind its own parity questions.

Provenance: lossless speculative sampling without draft probabilities is the
sampling-agreement form of Leviathan-style rejection sampling (arXiv:2211.17192), which
vLLM ships for its draft models (Apache-2.0), adapted to a deterministic n-gram drafter;
llama.cpp's speculative family (MIT) remains the drafting technique. No external code read.

### 8.59 The temperature curve at depth: n-gram speculation is a greedy lane's win

8.57 measured greedy speculation at 32768 positions (2.56 accepted a verify, 1.26x) and
8.58 wired the lossless sampling path; the open question was the curve between them.
`zz_s9d_temp.blood` measures it -- the zz_s9b shape (one lane, 32768 copies of token 279,
32 tokens, three lanes parked, the scheduler's chunked prefill outside the clock, decode
alone timed) at temperatures 0.2 and 0.8, eager against spec through one shared
`deep_arm` helper, so the arms differ in nothing but the knob:

| temperature | accepted a verify | eager | spec | verdict |
|---|---|---|---|---|
| 0 (8.57, greedy) | 2.56 | 31.0 tok/s | 38.9 tok/s, 1.26x | pays |
| 0.2 | **1.00** | 30.1 tok/s | 21.9 tok/s, **0.73x** | loses |
| 0.8 | **1.00** | 30.8 tok/s | 22.6 tok/s, **0.73x** | loses |

The mechanism of the loss is exact, and it is the acceptance walk's own semantics: a
drafted token is accepted only when the seeded draw at that position is the drafted token
itself. The n-gram drafter proposes the mode's continuation -- here token 279, the whole
history -- but a lane that samples leaves the mode, and on this degenerate context the
model's distribution is diffuse enough that the draw diverges from 279 at the first
verified position on every verify, at both temperatures. The chain breaks at position
one: only the constructed first draft token lands, a verify buys one token, and a verify
at this span costs about 2.7 steps (91.4 against 34.3 ms), so 1.0 a verify is 0.73x.
The eager agreement of 7 of 32 is the same story from the other side: the two weight-pass
shapes and the sampling both move the stream, which is the documented parity band and
not a losslessness break -- the determinism assertion in zz_s9c_sample.blood still holds
token for token.

So the structural conclusion for the roadmap: an n-gram drafter and a sampling lane
disagree precisely where temperature is not zero, and they agree at zero, which is the
greedy case already measured. The win for sampling lanes must come from a drafter that
proposes sampled continuations -- the loop-native self-speculation item of the design
study, behind its own parity questions -- not from the request's own history. The wiring
of 8.58 stays as it is (lossless, deterministic, gated); the serve flag's documentation
now carries the measurement, so a request that asks for spec while sampling knows what
it is buying.

Provenance: the measurement and the helper are ours; the acceptance semantics are 8.58's
(Leviathan-lineage sampling agreement, arXiv:2211.17192, as credited there); the workload
shape is 8.57's.

### 8.60 The pack-swizzle probe: u16 pair loads over a permuted codes layout, bit-identical, 256.0 -> 243.7 us

8.46 named the pack-swizzle the GEMM's last live lever -- halving the codes-load class
by putting adjacent code bytes per lane -- and parked it behind "a pack-format change
with its own parity pass." The probe now exists, and it answers both questions at once:
the lever pays, and the parity method is exact (`gemm-pack-swizzle/`).

The shipped b7 consumer reads, a k-tile, two code bytes -- `t4` and `t4 + 4` within the
group's 8-byte half -- as two u8 shared loads plus two lut16 lookups. The permutation
`[0,4,1,5,2,6,3,7]` of each 8-byte group puts that pair adjacent, and the consumer takes
one u16 load instead (the lut16 lookups stay, two a k-tile: a 65536-entry pair table does
not fit, so the codes loads halve and the lookups do not). The probe bench
(`bench_p7.c`, from bench_floor7.c) runs b7 over the original buffer and p7 over the
byte-permuted copy in one process, against gemm_ref on the original bytes:

| variant | us | GB/s | parity worst |
|---|---|---|---|
| b7 (shipped) | 256.0 | 814 | 0.0136108 |
| p7 (u16 pairs) | **243.7** | **855** | **0.0136108** |

Bit-identical by construction -- the permutation is a bijection on the bytes and the pair
read is its inverse -- and the bench proves it: same worst, same mean, same nbad as the
shipped kernel, reproduced across three runs (241.7-243.7 us; the parity values identical
every time). The split-plus-gemm figure moves 260.3 -> 248.4 us, so the win survives the
whole call.

The honest accounting: 12.3 us of 256 is ~4.8% of the GEMM on the widest tensor
(8192 x 44928, 185 MB), worth roughly a millisecond and a half of a decode step. The
shipping cost is the parity pass 8.46 named: the permutation is applied once at load (an
in-place u64 read-permute-write per 8-byte group needs no extra VRAM), and every codes
consumer must take the inverse -- the decode GEMM (this probe's change), the batched
prefill GEMM (`gemm_nvfp4_tma`, the k8 consumer), and the plain `gemv_nvfp4`. Three
kernels, each proven bit-identical against its unpermuted self on its own bench, then the
engine's 39 gates. That is the next arc, and the probe's generator, bench and log are in
`gemm-pack-swizzle/` ready for it.

Provenance: the swizzle concept is the Marlin weight-layout lineage (arXiv:2408.11743)
as the design study and 8.42's redirect named it -- permute the pack so the consumer's
loads are wide -- at technique level; the permutation, the probe and the parity method
are ours.

### 8.61 The pack-swizzle shipped: permuted codes on the card, every kernel the inverse read, 43.67 -> 42.62 ms a step

8.60 proved the lever parity-exact on the bench; this arc ships it whole. The device codes
layout is now the swizzled one: every 8-byte group uploaded reordered [0,4,1,5,2,6,3,7]
(`codes_swizzle` in glimmer_device.blood, called by `dev_upload` -- the pack on disk never
changes), and every codes kernel takes the inverse read. A consumer wanting original byte
k (dims 2k, 2k+1) reads buffer position 2*(k&3) + (k>>2): the two-word selects become
`(k & 2)`, the byte-in-word shifts become `(k&1) ? ((k>>2)+2) : (k>>2)`, and the
tensor-core GEMM reads its pair as one u16 -- the probe's exact patch. Fourteen consumer
sites across gemv_nvfp4, l4, k4m, gemv_k4p_row, k8m, k4r, k4s, k4t, k8v, kt, probe, the
r-rows kernel and the dq kernel, plus gemm_nvfp4_tma; the bench tests that upload codes by
hand (zz_s3, zz_s6) go through `glimmer.codes_swizzle` too, so the device layout contract
is one sentence: permuted, period.

The verification is the full stack: zz_s3 4/4, zz_s6 3/3 (the load-bearing one -- the
batched eight-position pass against eight single-lane passes, which is what caught the
first attempt's raw uploads), zz_s7f 1/1, zz_s7h 1/1, and the engine's own 39 gates
against the golden checkpoints -- all pass. The step at the 262K four-lane operating
point measures 42.62 ms / 93.85 tokens a second, against 43.67 / 91.61 before the
swizzle: +2.4% for one byte permutation, the projected millisecond and a half arrived,
and the batched prefill shares the same consumer so it gains too.

Provenance: the layout permutation is the Marlin weight-swizzle lineage (arXiv:2408.11743)
at technique level, as 8.60 credited; the upload-side permutation point, the inverse-read
forms and the device layout contract are ours.

### 8.62 The build was broken by a file name: glimmer_spec.blood -> glimmer_draft.blood

`blood check` and `blood test` were green at 8.37 through 8.61, yet `blood build
blood_inference.main --release` failed at head with `[load] rejected unbound_name: spec_draft_s
(glimmer_lanes.blood)` and the same for `spec_draft` before 8.58. Cause: Blood treats files named
`*_spec.blood` (and `*_tests.blood`, `tests.blood`) as test batches that builds skip -- the guide's
packages topic says so -- and the speculative-decoding module was called `glimmer_spec.blood`
since 8.37. check/test saw its definitions, build never loaded the file. The fix is a rename to
`glimmer_draft.blood` (the namespace `glimmer` and every caller stay untouched); it is the
blood-lang issue #318 (`blood check` passes but `blood build` fails when non-test code uses a
`*_spec.blood` file), confirmed still open on 0.0.21 and 0.0.25.

Lesson recorded in `prototype/AGENTS.md`: gates passing is not a build passing. Every server
candidate must run `blood build blood_inference.main --release` before it is seated on 8011.

### 8.63 The prefill chunk still pays the host adapter: 80 blocking round trips and ~1.8 ms of host arithmetic a chunk (CPU probe, no GPU run)

8.51 took the loop adapter off the host for the decode step: `loop_entry_l4` and
`loop_mixer_l4` are card kernels, the weights stay resident, and the nine host sync points
a step are gone. `forward_prefill` (glimmer_resident.blood) was never ported. It still calls
the host `loop_entry` (eight times, one a position) and `loop_mixer` (four mixers before core
steps 1, 5, 9 and 13, each over eight positions = thirty-two calls). Both call `loop_mv`,
which with `lctx.card = true` (what the serving entry point builds, `loop_dev(true)`) is
`loop_matvec_card` -- `upload_at` + `gemm_at` + `download_at`, and the shim's `upload_at`
and `download_at` each call `cudaStreamSynchronize`. Everything else in the two functions is
host arithmetic: `loop_rms`, `loop_grms`, two `loop_gate`s (6656 `tanh` each), the `[ns; na]`
concat and the combine loop.

Count a chunk: 8 entries x 2 matvec round trips + 32 mixers x 2 = **80 blocking host<->device
round trips**, plus the host arithmetic, inside an 85.2 ms four-lane chunk at 262144
(`prefill-262k-phases-current.log`) or a 166.3 ms batched chunk. That is the drain/refill
signature 8.50 measured for the old decode step, back in the prefill path -- and the reason a
captured prefill-chunk graph (roadmap item 2) cannot exist yet: a host-computed value inside
the chunk is a barrier a graph cannot cross.

**The CPU probe** (`fourlane-s4-forward-evidence/prefill-host-work/`, 5090 serving on 8011 so
CPU only) prices the host side on this box, single thread, `-O2`, three runs:

| slice | per call | per chunk |
|---|---|---|
| `loop_entry` host part: rms + 2 grms + 2 gates + combine | 51.0-51.8 us | 408-414 us |
| `loop_mixer` host part: grms + 2 gates + combine | 44.2-44.5 us | 1413-1426 us |
| `loop_gate` alone (6656 tanh) | 16.9-17.0 us | -- |
| host-only arithmetic a chunk | | **1.82-1.84 ms** |
| the same functions with the matvecs on the host too (upper bound) | | 6.57 ms |

Cross-check against the measured batched phase 1 (entry, 0.797 ms for eight `loop_entry`
calls): host-only entry arithmetic is 0.41 ms of it, leaving ~0.39 ms for its 16 round trips
-> ~24 us a round trip (26 KB upload + GEMV + 26 KB download, two stream syncs). The
projected win from taking the prefill adapter to the card, if the round trips cost ~24 us
each: ~1.9 ms of sync plus 1.8 ms of host work = **~3.7 ms of an 85.2 ms chunk (~4.4%)**,
~2.2% of the 166.3 ms batched chunk. Not claimed as a number: the GPU was serving, so the
card-side twin (an `_b8` grid, or two `_l4` launches for four positions each) is not
written yet.

Next arc (needs the card free): add the eight-position card adapter in the shim beside
`loop_entry_l4`/`loop_mixer_l4`, wire `forward_prefill`'s `lctx.card` branch to it with the
device-to-device snapshot copies 8.51 introduced, pin it with an extended
`zz_s7l_loop_dev.blood` (eight positions), then `zz_s6_prefill_parity` 8/8,
`zz_s6_prefill_batch` 3/3, the full suite, `blood build`, and the `zz_s5_262k` chunk time.

Provenance: the finding is ours; the card twins and the capture pattern are 8.51's own
(vLLM/SGLang epilogue-fusion technique level, Apache-2.0, already credited in section 9).

### 8.64 The prefill adapter moved to the card: eight positions one launch, no host round trips in the chunk

8.63 priced the gap: `forward_prefill` still called the *host* `loop_entry` (8x) and
`loop_mixer` (32x), each hosted matvec an `upload_at` + `gemm_at` + `download_at` pair
(both sync), 80 blocking round trips and ~1.8 ms of host arithmetic a chunk -- and that
host-issued loop is also why the roadmap's prefill-chunk CUDA graph could not exist.
8.51 had already moved the four-lane decode step's entry and mixers onto the card with
`loop_entry_l4` / `loop_mixer_l4`; the prefill path, which runs **eight** positions
through one weight read, was never ported.

This arc adds the eight-position twins beside the four-lane pair in the shim
(`loop_mixer_l8`, `loop_entry_l8` in `BI_LOOP_SRC`, one block a position, eight blocks
one launch, the *same* arithmetic and reduction order as `_l4` -- so no new numerics is
claimed) with launchers `bi_loop_mixer_l8` / `bi_loop_entry_l8`, the `cuda.Gpu`
wrappers and `ffi.symbols` admit. `forward_prefill` now takes the `lctx.card` branch the
way the four-lane step already did: pass 0 and the core snapshot anchor and `mprev`
device-side with `cuda.Gpu.copy`, the entry is one `loop_entry_l8` launch over the eight
residuals, each of the four mixers one `loop_mixer_l8` launch, and the host adapter is
kept behind `if lctx.card == false` as the reference path the gates still compare.

What was verified without the card (port 8011 was serving; 25676 MiB used, so no GPU
benchmark was run):

* `blood check` ok; `blood build blood_inference.main --release` ok (the merge gate's
  build law, 8.62).
* The embedded `BI_LOOP_SRC` compiles with NVRTC at `compute_120` (the `_l8` kernels are
  valid sm_120 CUDA); `gcc -fsyntax-only vendor/cuda/shim.c` ok.
* The new gate `s7l the prefill adapter on the card: eight positions of entry and mixer
  vs their host twins` (zz_s7l_loop_dev.blood) compares all eight `loop_entry_l8` and
  all eight `loop_mixer_l8` outputs against the host `loop_entry` / `loop_mixer` on the
  checkpoint weights: **worst 1.1920929e-07** for both arms -- the same one-ulp band the
  `_l4` gate measured (8.51), because the reduction order is identical. The `_l4` gate
  re-ran in the same selection and stayed at 1.1920929e-07.
* That `-k s7l` selection was an unintended GPU run while 8011 served (the selector was
  expected to miss because the s7l gate uses the `tools/loop_ckpt` golden, not
  `BLOOD_PACK`). The server stayed healthy (health ok, lanes_free 4, last_step_ms 27.2
  ms); recorded in `fourlane-s4-forward-evidence/prefill-loop-adapter/gates.log`.

The numbers are still owed: the chunk-time win and the parity/rate gates
(`zz_s6_prefill_parity`, `zz_s6_prefill_batch`, `zz_s5_262k`, full 39) need the card free.
On the 8.63 arithmetic the expected win is the ~1.8 ms host combine + ~1.9 ms of sync
round trips, i.e. ~3.7 ms of the 85.2 ms four-lane chunk (and removing the host
barrier that blocks capturing the prefill chunk, roadmap item 2). Not claimed as
measured until `zz_s5_262k` runs with 8011 stopped.

Provenance: the eight-position card twins are this engine's own `_l4` kernels (8.51,
which credited the vLLM/SGLang epilogue-fusion lineage); the `_l8` launch shape and the
device-side snapshot wiring mirror the four-lane step's, no external code read.

### 8.65 The prefill chunk is 5,450 launches and 30.5 us of GPU work each -- a captured graph is priced, not built (CPU probe, no GPU run)

8.64 removed the host barrier that stood in front of the roadmap's prefill-chunk CUDA
graph. This CPU probe (5090 serving on 8011, 25.7 GB used, so nothing on the card was
touched) does the accounting: a static launch inventory of one eight-position chunk
from the current tree, and the price read off the measurements the repo already holds.

`probe_launch_inventory.py` (in `fourlane-s4-forward-evidence/prefill-chunk-graph/`)
counts the launches of `layer_res8`, the prefill layer kernel call, from its source:
**94 launches a layer** with `lora=false` (pass 0 and coda) and **127** with
`lora=true` (the 16 core layers) -- 32 `res_norm`, 16 `elem_add`, 8 `res_qk`, 8
`res_copy`, 8 `res_gate`, 8 `elem_silu`, 5 `dev_matvec_into8` (one batched GEMM a
projection), 8 `kv_put_dev`, 1 `kv_attend_dev8`, and the 9 LoRA launches of the core.
68 layer calls (18 pass 0, 16 core, 18 coda) are **5,416 launches**; the prefill
adapter's own rows/snapshots/entry/4 mixers add 37, the head 25 for all eight
positions (4 for the last only). **Total: 5,478 launches (head_all) / 5,457
(head_last) a chunk.**

The price, from stored numbers:

| quantity | value | source |
|---|---|---|
| batched chunk at 262144 | 166.25655 ms | `prefill-262k-phases-current.log` |
| GPU work per launch | 30.5 us (166.3 ms / 5,457) | this probe |
| decode step, for comparison | 25.1 us (43 ms / 1,711), graph replay 0.996x | 8.56 |
| submission at 1.603 us/launch | 8.78 ms = **5.3%** of the chunk | `elementwise-launch-cost.log` |
| GPU idle in the stored prefill trace | 5.32% (94.68% busy, 96,954 kernels / 2.316 s) | `/tmp/prefill262k.sqlite` export |

The two 5.3% numbers are the honest reading: the submission share equals the idle
ceiling, and each launch now carries *more* GPU work than decode's where a replayed
graph measured 0.996x (8.56). So a prefill-chunk graph is **expected negative by
construction** -- but the ceiling is real (8.8 ms of a 166.3 ms chunk) and the probe
that would confirm it is specified, not run.

**Not built, and why.** Three capture prerequisites are still open after 8.64: (1)
`kv_put_dev` and `kv_attend_dev8` take their position/span as launch arguments and the
8-position attention (`kv_attn_batch_m`) has no `_pos` twin (the l4 forms gained one in
8.55); (2) `kv_span_groups(pos+1)` makes the group count a function of the span, so it
is not constant across a chunk's eight positions at every depth; (3) the rope tables
(16 uploads a chunk) are host-built and position-indexed, and the shim's `bi_copy_h2d`
synchronizes -- capture-illegal. The token-row uploads and the head's downloads stay
eager outside the region exactly as in the decode replay (8.56).

**GPU probe spec** (`zz_graph_prefill.blood`, next GPU window): warm `forward_prefill`
once at 262144, time 10 eager chunks, capture one chunk into a graph, replay 10 times,
assert replayed logits bit-identical to eager (max_abs_diff 0.0), print eager vs
replay chunk ms; gate on parity 0.0 and `replay < eager - 1 ms`. Prerequisite work:
`kv_put_b8_pos` (a device-table position for the single-lane put),
`kv_attn_batch_m_pos` (device-table span and group count for the 8-position
attention), and a device-side rope table.

Gates (CPU-only): `blood check` ok; `blood build blood_inference.main --release` ok
(`LIBRARY_PATH=/tmp`). No engine code changed, so no GPU gate was run and no parity
claim is made. Evidence: `fourlane-s4-forward-evidence/prefill-chunk-graph/`
(probe script, `probe.log`, README with the spec).

Provenance: the finding and the accounting are this engine's own; the capture
technique and its negative-on-decode result are 8.54-8.56's (SGLang arXiv:2312.07104
and TRT-LLM piecewise capture, Apache-2.0, credited in section 9).

### 8.66 The prefill path never got the 8.35/8.36 elementwise fusion: 80 launches a layer call price at ~3.7-6.4% of the chunk (CPU probe, no GPU run)

8.35/8.36 fused the four-lane decode path's duplicated elementwise families --
`res_norm`, `elem_add`, `elem_silu`, `res_gate`, `res_copy`, `res_qk` -- into one
launch each (`blockIdx.z` the lane, the `*4` twins), 82.3 -> 77.4 ms a step, and 8.35
said the eight-position prefill path `layer_res8` "keeps its eager calls; it was not
the target". This CPU probe (5090 serving on 8011, 25.7 GB used; nothing on the card
touched) prices catching prefill up.

`layer_res8` (after 8.64) still issues those six families a position at a time:
32 `res_norm`, 16 `elem_add`, 8 each of `elem_silu`, `res_qk`, `res_gate`, `res_copy`
= **80 launches a layer call**. Fusing each family to one eight-position launch
(`blockIdx.z = position`, the same body the `*4` twins already run) takes the arms
**94 -> 20** and **127 -> 53** launches a layer call, and the 68 layer calls
**5,416 -> 1,568 launches** (-3,848; the chunk 5,478 -> ~1,630 with `forward_prefill`'s
own 37 and the head).

What the stored prefill trace (`/tmp/prefill262k.sqlite`, the same 2.316 s / 96,954-kernel
export 8.65 read) says: the six families are 59,946 launches and **150.37 ms of the
2,193 ms kernel time (6.9%)**; in the trace's steady phase A (0.1-1.9 s, 74,639 kernels
over 1,800 ms) GPU idle is **59.31 ms (3.30%)**, and only **20.14 ms** of it follows a
fused family (12.19 ms of sub-5 us ordinary gaps + 7.95 ms of the pre-8.64 host-adapter
spikes); 39.17 ms follows kernels this fusion leaves alone. The ordinary per-launch gap
in phase A is **267 ns**, so fusing 45,600 -> 5,700 launches removes **10.67 ms**:
**6.4% of the 166.3 ms batched chunk** (12.5% of the 85.2 ms four-lane chunk). The
stored host-submission figure (1.603 us/launch, `elementwise-launch-cost.log`) cross-checks
3,848 launches at **6.17 ms (3.7%)**; the two bracket the saving. The trace predates 8.64,
so its spikes are the host adapter's memcpy+sync pairs 8.64 removed; the sub-5 us gap is
the launch-count term and is what this prices. The 3.30% idle is the ceiling -- a fusion
cannot recover what it no longer sits between.

The GPU work (bytes touched, one pass a position) is unchanged. Bench-first: a GPU probe
(`zz_s7m_elem8.blood`) builds the six eight-position twins beside the `*4` kernels (one
more `blockIdx.z` case, aliases `r0..r7`), pins parity bit-identical against the eight
single-position calls, and times a chunk at 262144 before/after. Not claimed as measured
until that runs with 8011 stopped.

Gates (CPU-only): `blood check` ok; `blood build blood_inference.main --release` ok
(`LIBRARY_PATH=/tmp`). No engine code changed, so no GPU gate was run and no parity
claim is made. Evidence: `fourlane-s4-forward-evidence/prefill-elem8-fusion/`
(probe script, `probe.log`, README with the GPU probe spec).

Provenance: the fusion shape is 8.35/8.36's own (FlashInfer's plan-and-run grid shape,
Apache-2.0, already credited in section 9); the prefill gap is this engine's own.

### 8.67 The chunk still makes 32 blocking host<->device copies: the sync that is left after 8.64 (CPU probe, no GPU run)

8.64 took the 80 host-adapter round trips out of the prefill chunk, and 8.65/8.66 priced
the launches that remain (5,478 a chunk). What neither counted is the **host-visible path
still inside** one eight-position chunk after 8.64:

| what | calls / chunk |
|---|---|
| `forward_prefill` token-row uploads (`cuda.Gpu.upload`) | 8 |
| `layer_res8` rope-table uploads (`cuda.Gpu.upload`, `rope_pos` guard) | 16 |
| `forward_prefill` head logit downloads (`download_at`, `head_all`) | 8 |
| **total** | **32** |

Each goes through a synchronous shim copy entry point (`bi_copy_h2d` / `bi_copy_h2d_at` /
`bi_copy_d2h_at`), and each of those calls `cudaStreamSynchronize` after the copy — the
drain/refill signature 8.63 measured for the old adapter. The async twin
(`bi_copy_h2d_at_async` → `cuda.Gpu.upload_at_async`) already exists and `device_engine.blood`
uses it; `forward_prefill` does not.

The price, bracketed from stored measurements (the CPU probe does no GPU run):

| quantity | value |
|---|---|
| short sync->next-kernel stall in the stored trace | 19.87 µs (2,309 events <50 µs) |
| 8.63 measured sync round trip (includes a GEMV, upper bound) | 24 µs |
| 32 blocking copies × 20–24 µs | **0.64 – 0.77 ms** |
| share of the 85.2 ms four-lane chunk | **0.75 – 0.90 %** |
| share of the 166.3 ms batched chunk | **0.38 – 0.46 %** |

Cross-check from the stored trace (`/tmp/prefill262k.sqlite`, the same export 8.65/8.66
read): 888 row-size (26 KB) H2D copies, **0 of them overlapping a running kernel**, mean
gap 87 µs before and 565 µs after — they sit at drain points. The 26 KB copy itself is
~2 µs, so the cost is the stream sync, not the bytes. `rope_table`'s host build is ~1.4 µs
a call × 16 = ~0.022 ms, negligible.

This is a wiring change, not a new kernel: the 8 token-row uploads can go async outright
(the caller keeps the host buffer alive), and the 16 rope uploads need either the table
kept alive or built on the card — the capture prerequisite 8.65 already named. Removing
the 32 sync points is also what lets a prefill-chunk graph (roadmap item 2) be captured
without a drain inside the region.

Gates (CPU-only): `blood check` ok; `blood build blood_inference.main --release` ok
(`LIBRARY_PATH=/tmp`). No engine code changed, so no GPU gate was run and no parity claim
is made. Evidence: `fourlane-s4-forward-evidence/prefill-sync-uploads/` (probe script,
`probe.log`, README with the GPU probe spec `zz_s7n_prefill_sync.blood`).

Provenance: the sync-copy mechanics are this engine's own shim (bi_copy_h2d_at_async and
the 8.63 measurement); the survey for this arc read vLLM's chunked-prefill scheduler,
SGLang's overlap scheduling (`forward_stream`, launches ahead of the result), FlashInfer's
plan/run split (allocation and compile at plan time, run() only launches) and llama.cpp's
CUDA-graph capture (all Apache-2.0 / MIT, technique-level, no code copied); the credits
table in section 9 records them.

### 8.68 The 32 blocking copies shipped async: rows, rope tables and the verify head ordered on the stream (CPU probe + wiring; GPU gate pending)

8.67 priced 32 synchronous host<->device copies inside one `forward_prefill` chunk after 8.64.
This iteration ships the wiring 8.67 specified: every one of those copies that can be ordered on
the stream now is, and the single wait the chunk still needs is explicit.

| site (one eight-position chunk) | 8.67 | 8.68 |
|---|---|---|
| `forward_prefill` token rows | `upload` x8, blocking | `upload_at_async` x8 (row Vecs outlive the call) |
| `layer_res8` rope tables | `upload` x16, blocking | `rope_upload` -> `upload_at_async` x2 per position; source in a per-`Res` host keepalive (`rope_cos_h`/`rope_sin_h`, `[f32; 64]`) |
| `forward_prefill` head, `head_all=true` (verify) | `download_at` x8, blocking | `download_at_async` x8 + ONE `cuda.Gpu.sync()` |
| `forward_prefill` head, `head_all=false` (serving) | 1 blocking `download_at` | unchanged: it is the last op before return and the caller reads `out` at once |

The async download twin did not exist: `bi_copy_d2h_at_async` joins `bi_copy_h2d_at_async` in
`vendor/cuda/shim.c`, is declared in `sys.blood`, exposed as `cuda.Gpu.download_at_async`, and
admitted in `package.blood`'s `ffi.symbols`. The rope table could not simply switch to
`upload_at_async` where it stood: `rope_table` returns a block-local `RopeTab` whose `Vec`s die
where the block ends, which the synchronous `upload` hid (it drained the stream before the memory
went away). `rope_upload` fills the `Res`'s inline keepalive arrays and enqueues the two uploads,
so the source outlives the copy.

The price, bracketed from the stored measurements 8.67 used (19.87 us trace short sync stall,
24 us 8.63 sync round trip):

| caller | blocking copies 8.67 -> 8.68 | saving | share of the 166.26 ms batched chunk |
|---|---|---|---|
| serving prompt chunk (`head_all=false`) | 32 -> 8 (1 head download left) | 0.48 - 0.58 ms | 0.29 - 0.35 % |
| speculative-verify chunk (`head_all=true`) | 32 -> 1 (one head sync) | 0.62 - 0.74 ms | 0.37 - 0.45 % |

The decode path got the same rope wiring for free: `layer_res4` (4 lanes) and `layer_res` (1 lane)
call `rope_upload` when a lane's position changes (every decode step for a live lane), so those
2 uploads per lane per step no longer drain the stream. The eager step ends with blocking logit
`download_at`s, which drain the stream, so the next step's keepalive overwrite is ordered.

Not claimed as measured: the card was serving on port 8011 (25.7 GB used) so no GPU gate ran. The
gate is `zz_s7n_prefill_sync.blood`: the 8.24/8.25 parity bound (8/8 argmax, worst < 0.28) and a
batched chunk at 262144 timed against the 8.25 166.26 ms. Gates run (CPU-only): `blood check` ok,
`blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`), `gcc -fsyntax-only` on
`shim.c` ok, the CPU-only test files green (`glimmer_math`, `glimmer_http`, `glimmer_sample`,
`glimmer_serve4` 20/20, `pack_engine`, `zz_s7b_tokens`). Evidence:
`fourlane-s4-forward-evidence/prefill-async-uploads/` (probe script, `probe.log`, README).

Provenance: the async-copy twin is this engine's own shim (`bi_copy_h2d_at_async` and the 8.63
measurement); the stream-ordered copy discipline is credited in section 9 from vLLM's piecewise
CUDA-graph capture, SGLang's overlap scheduling (`forward_stream`), FlashInfer's plan/run split
and llama.cpp's CUDA graphs (Apache-2.0 / MIT, technique-level, no code copied).

### 8.69 The prefill elementwise fusion ships: six eight-position twins, 80 launches a layer call to 10 (CPU wiring; GPU gate pending)

8.66 priced the six elementwise families `layer_res8` still issued once per position (80 launches
a layer call) and left the kernels unbuilt. This iteration builds and wires them: six
eight-position twins beside the `*4` decode twins in `vendor/cuda/shim.c`, with launchers
(`bi_*8`), Blood wrappers (`cuda.blood`, `sys.blood`, `package.blood`) and the `layer_res8` call
sites moved to them.

| family | per-position calls (8.68) | eight-position twin (8.69) | grid (per position mapping kept) |
|---|---|---|---|
| `res_norm` | 32 | `res_norm8` x4 | `(1,1,8) x 1024` |
| `elem_add` | 16 | `elem_add8` x2 | `(32,1,8) x 256` |
| `elem_silu` | 8 | `elem_silu8` x1 | `(64,1,8) x 256` |
| `res_qk` | 8 | `res_qk8` x1 | `(nq+nk,1,8) x 128` |
| `res_gate` | 8 | `res_gate8` x1 | `(32,1,8) x 256` |
| `res_copy` | 8 | `res_copy8` x1 | `(32,1,8) x 256` |
| **total** | **80** | **10** | |

Each position keeps its single-position kernel's exact `grid.x x blockDim.x` mapping and the body
is that kernel's with `blockIdx.z` selecting the position's pointers, so a position's arithmetic is
its own call's (the claim `*4` carries to eight; pinned by the parity arm of
`zz_s7m_elem8.blood`). A chunk runs 68 layer calls (18 pass 0 + 16 core + 18 coda): **5,440 ->
680 launches a chunk, 4,760 removed** (8.66 had priced 3,848; the re-audit against main counts
the two `elem_add` clusters and all four `res_norm` clusters).

Price, from 8.66's own brackets (kernel work and bytes touched are unchanged; what is removed is
launches), against the 8.68 measured batched chunk at 262144 (head_all=true, 65.22 ms; 8.64
measured 64.88 ms).  Note the 166.26 ms "8.25" figure quoted in earlier sections is the
four-lane chunk, not the eight-position batched chunk -- the lead flagged this at 15:18 and the
constant here is the batched one:

| basis | removed launches | saving | share of the 65.22 ms batched chunk (8.68) |
|---|---|---|---|
| 1.603 us / launch (host submission) | 4,760 | 7.63 ms | 11.7 % |
| 267 ns / launch (trace ordinary gap) | 4,760 | 1.27 ms | 1.9 % |

What was verified CPU-only (the 5090 was serving on port 8011, ~25.7 GB used): `blood check` ok,
`blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`), `gcc -fsyntax-only
vendor/cuda/shim.c` ok, NVRTC compile of the embedded `BI_KERNEL_SRC` with
`--gpu-architecture=compute_120` rc=0 with all six twins present, and the CPU-only test files
green (`glimmer_math` 7/7, `glimmer_http` 9/9, `glimmer_sample` 4/4, `glimmer_serve4` 20/20,
`pack_engine` 1/1, `zz_s7b_tokens` 4/4). Not claimed as measured: the GPU gate is
`zz_s7m_elem8.blood` — parity of each eight-position kernel against eight single-position calls
per position, and the batched chunk at 262144 against the 8.68 65.22 ms batched measurement (not the 166.26 ms
four-lane figure) — plus
`zz_s6_prefill_parity`, `zz_s6_prefill_batch`, `zz_s5_262k`, the full suite and the build with the
pack set. Evidence: `fourlane-s4-forward-evidence/prefill-elem8-kernels/` (generator, launch
census, `probe.log`, `gates.log`, README).

Provenance: the fusion shape is 8.35/8.36's own (FlashInfer's plan-and-run grid shape at
elementwise scale, Apache-2.0), now carried to the eight prefill positions; the design survey for
this arc read vLLM's chunked-prefill scheduler and piecewise CUDA-graph capture, SGLang's overlap
scheduling, FlashInfer's plan/run split and llama.cpp's CUDA graphs (Apache-2.0 / MIT,
technique-level, no code copied). Section 9 records the credit.

### 8.70 The prefill layer's eight KV writes become one launch: kv_put_b8 (CPU probe + wiring; GPU gate pending)

8.69 fused the six elementwise families of `layer_res8`, leaving the batch arm's eight
`kv_put_dev` calls a layer call — each a single 128-thread block (`kv_put`) — as the largest
remaining per-position duplication in the chunk. 8.65 had also named `kv_put_dev`'s per-call
position as one of the three things holding the prefill-chunk CUDA graph shut.

This iteration adds `kv_put_b8`, the eight-position twin of `kv_put` in `kv_put_l4`'s shape:
`kv_put`'s own body a block, `blockIdx.x` the position, the eight positions as launch arguments
p0..p7. The kernel, its launcher `bi_kv_put_b8`, the Blood wrappers (`Gpu.kv_put_b8`,
`kv_put_dev8`) and the `layer_res8` batch-arm call site ship together; `kv_put_dev8` keeps
`kv_put_dev`'s range checks (a linear layer past capacity fails with the first offending
position named). The interleaved arm (a windowed ring that already wrapped) is unchanged: there
the write and the read must stay interleaved position by position.

| | 8.69 | 8.70 |
|---|---|---|
| KV-write kernel | `kv_put` x8, 1 block x 128 threads each | `kv_put_b8`, 8 blocks x 128 threads, `blockIdx.x` = position |
| positions | `pos0 + j` in 8 host calls | p0..p7 launch arguments |
| launches a layer call (batch arm) | 8 | 1 |
| launches a chunk (68 layer calls) | 544 | 68 — **476 removed** |

Every block keeps `kv_put`'s exact mapping and arithmetic (the claim `kv_put_l4` carries from
four lanes to eight positions; pinned by the parity arm of `zz_s7o_kvput8.blood`).

Price, from the 8.69 measured calibration (4,760 launches removed -> 65.22 -> 53.46 ms, 11.76 ms)
and the two brackets the repo already holds, against the 53.46 ms 8.69 batched chunk at 262144
(head_all=true):

| basis | removed launches | saving | share of the 53.46 ms batched chunk (8.69) |
|---|---|---|---|
| 8.69 measured calibration | 476 | 1.18 ms | 2.2 % |
| 1.603 us / launch (host submission) | 476 | 0.76 ms | 1.4 % |
| 267 ns / launch (trace ordinary gap) | 476 | 0.13 ms | 0.2 % |

Beyond the launch count: the eight 128-thread blocks become one launch of eight blocks (still
small against 170 SMs, but one submission instead of eight), and the put now has a fixed-grid
eight-position form — one of the three capture prerequisites 8.65 named for the prefill chunk
CUDA graph.

What was verified CPU-only (the 5090 was serving on port 8011, ~25.7 GB used): `blood check` ok,
`blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`), `gcc -fsyntax-only
vendor/cuda/shim.c` ok, NVRTC compile of the embedded kernel source with
`--gpu-architecture=sm_120 --std=c++17` rc=0 with `kv_put_b8` present, and the CPU-only test
files green (`glimmer_math` 7/7, `glimmer_http` 9/9, `glimmer_sample` 4/4, `glimmer_serve4`
20/20, `pack_engine` 1/1, `zz_s7b_tokens` 4/4). Not claimed as measured: the GPU gate is
`zz_s7o_kvput8.blood` — `kv_put_dev8` vs eight `kv_put_dev` calls bit-identical (window wrap and
linear positions, cells and scales) and the batched chunk at 262144 against the 8.69 53.46 ms
batched measurement — plus `zz_s7m_elem8`, `zz_s7n_prefill_sync`, `zz_s6_prefill_parity`,
`zz_s6_prefill_batch`, `zz_s5_262k`, the full suite and the build with the pack set. Evidence:
`fourlane-s4-forward-evidence/prefill-kvput8/` (launch census, `probe.log`, `nvrtc_check.py`,
`gates.log`, README).

Provenance: the block-per-position shape is this engine's own `kv_put_l4` (8.52, credited there);
the batched KV write follows the same plan-and-run launch-batching technique section 9 credits
to vLLM's CUDA-graph capture and FlashInfer's plan/run split (Apache-2.0, technique-level, no
code copied).

### 8.71 The ring-wrap interleaved arm is the one per-position attention shape left: 850 launches a chunk priced at 1.76 ms (CPU probe, no GPU run)

8.69 fused the six elementwise families of `layer_res8` to eight-position twins, and 8.70 fused
the eight KV writes to one `kv_put_b8`. What remains per-position in a chunk is `layer_res8`'s
interleaved attention arm: `kv_put_dev8` + `kv_attend_dev8` (2 launches a layer call) when
`kv_batch_ok` is true, and the serial 8 `kv_put_dev` + 8 `kv_attend_dev` (16 launches) otherwise.
`kv_batch_ok` (glimmer_kv.blood) is false for a windowed layer once the 2048-position ring has
wrapped (`pos0 + 8 > cap`): position 0's window is then the whole ring, and the seven positions
written after it land in the slots its seven oldest keys occupy, so the write and the read must
stay interleaved position by position (8.6 measures it as a different computation, not a
rounding). In a 262144 fill every chunk after the first 256 has all 51 windowed layer calls of the 68-call schedule serial. (Correction: the first draft of 8.71 counted 52 layer calls — 39 windowed + 13 global — instead of `forward_prefill`'s real 68: pass 0 walks `0..CORE_END` (34: 26 windowed, 8 global), the core walks `CORE_START..CORE_END` again (16: 12 windowed, 4 global), the coda walks `CORE_END..N_LAYER` (18: 13 windowed, 5 global). The corrected figures are in the table above.)

| | batched arm | interleaved arm |
|---|---|---|
| launches a layer call (windowed) | 2 | 16 |
| launches a chunk (68 layer calls: pass0 34, core 16, coda 18; 51 windowed + 17 global) | 136 | **850** |
| removable if the arm batched | — | **714** |

Price, against the 8.70 measured batched chunk at 262144 (head_all=true, 53.32 ms):

| basis | removed launches | saving | share of the 53.32 ms chunk |
|---|---|---|---|
| 8.69 measured calibration (4,760 removed -> 11.76 ms) | 714 | 1.76 ms | 3.3 % |
| 1.603 us / launch (host submission, 8.65) | 714 | 1.14 ms | 2.1 % |
| 267 ns / launch (trace ordinary gap, 8.65) | 714 | 0.19 ms | 0.4 % |

The attention side is the other half: the stored pre-8.69 trace puts the serial windowed
`kv_attn_partial` arm at 24 launches/chunk x ~27.8 us = **0.67 ms/chunk** of GPU work beside
4.17 ms for the full-span batched call. Bringing the ring-wrap arm to the shipped
`kv_attn_batch_m` geometry (eight query rows, one launch) is the kernel work: block `j` snapshots
the 8 cells this batch overwrites (the 7-slot ring hole) and resolves its reads against the ring
or the snapshot. That branch in the inner loop of every windowed block is the ~12.6 % cost 8.6
priced for the pre-8.25 batch path and declared not worth it; with the block-per-position
discipline the twins use now (`kv_put_b8` 8.70, `kv_attend_dev8` 8.25) block `j`'s arithmetic can
stay bit-identical to a position's serial call and the only change is where the overwritten
cells live. Not built.

What was verified CPU-only (the 5090 was serving on port 8011, ~25.7 GB used): `blood check` ok,
`blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`), and the CPU-only test
files green (`glimmer_math` 7/7, `glimmer_http` 9/9, `glimmer_sample` 4/4, `glimmer_serve4`
20/20, `pack_engine` 1/1, `zz_s7b_tokens` 4/4). No engine code changed, no GPU gate run.
Evidence: `fourlane-s4-forward-evidence/prefill-windowed-serial/` (launch census, `probe.log`,
`gates.log`, README). GPU gate to run when the card is free: a wrapped-ring eight-position
`kv_put_b8` + `kv_attn_batch_m` arm, parity of the wrapped-ring batch against the interleaved
arm bit-identical, and the batched chunk at 262144 against the 8.70 53.32 ms.

Survey for this probe (design only, credited in section 9): TileLang's sm_120 NVFP4 tiled
block-scaled GEMM (`examples/gemm_sm120/sm120_nvfp4_blockscaled_gemm.py`, Apache-2.0) confirms the
prefill GEMM is already on a proven tiled-blockscaled design (`gemm_nvfp4_tma`, 8.44/8.45, 814
GB/s) and is not an obvious new lever; vLLM's token-budget chunked prefill is already the duty
cycle (8.16); SGLang's overlap scheduling does not transfer while the four lanes share one
weight read (the decode step is batched as `forward_looped_res4`); FlashInfer's plan/run split
is why the group count rides as a launch argument; llama.cpp's CUDA graphs are the decode-graph
negative (8.56).

### 8.72 The wrapped-ring batch arm: snapshot + fused write + batch_m attention, 187 launches a chunk (GPU gate green: 53.32 -> 45.3 ms at 262144)

The arm 8.71 priced is built. `layer_res8` takes a third arm for a windowed layer whose
2048-slot ring has wrapped:

```
if kv_batch_ok(...)             { kv_put_dev8; kv_attend_dev8 }                    // 2 launches
else if kv_batch_wrap_ok(...)   { kv_snap_dev8; kv_put_dev8; kv_attend_dev8_wrap }  // 3 launches
else                            { 8 x kv_put_dev; 8 x kv_attend_dev }               // 16 launches
```

- `kv_snap_b8` (shim.c): one block per batch offset k, 128 threads, copies the ring slot of
  position `pos0 + k` (512 B cells, 4 f32 scales) into snapshot row k before the batch's
  `kv_put_b8` overwrites it; 8 x 512 B + 8 x 16 B scratch per lane (`KvScratch.snap_cells`,
  `snap_scales`, same pattern as `part8`).
- `kv_attn_partial_m` gains two optional arguments (`snap_cells`, `snap_scales`). The staged tile
  is shared by the eight warps, so the snapshot resolution is a pure function of the staged
  position `p`: an old position (`p < npos - 1`) whose slot the batch overwrote
  (`k = (slot - (npos - 1)) % cap`, `k < nbatch`) loads its bytes from snapshot row k, and a
  batch position (`p >= npos - 1`) loads its own ring slot. The arithmetic after staging is
  unchanged, and `snap_cells == 0` is the shipped path. The first cut resolved by the staging
  thread's warp index (`k > pb`) and failed the parity gate loudly (worst 1.73 at a straddling
  start); the position-based resolution brought it to 0.0074.
- `kv_batch_wrap_ok` (glimmer_kv.blood): windowed && `pos0 + n > cap` plus the group-count
  agreement `kv_batch_ok` already checks. `kv_attend_dev8_wrap` is the wrapped form of
  `kv_attend_dev8`.

Two fixes to `kv_attn_partial_m` were needed because the batch kernel had never been called
through a wrapped window (`kv_batch_ok` refused it): the group's lower bound was
`lo = end_max - cap` (the *last* warp's window start) instead of `max(0, npos - cap)` (the first
warp's), and a warp's window lower bound had no mask (`my_lo = max(0, my_end - cap)`, now
`n0 >= my_lo_off` in the live test). Both are 0 whenever the batch does not reach the ring, so
the unwrapped path is bit-identical.

`forward_prefill`'s schedule is **68 layer calls a chunk**: pass 0 walks `0..CORE_END` (34:
26 windowed, 8 global), the core walks `CORE_START..CORE_END` again with the mixers (16: 12
windowed, 4 global), the coda walks `CORE_END..N_LAYER` (18: 13 windowed, 5 global) -> **51
windowed + 17 global**.

| arm | launches a layer call | launches a chunk at depth (17 global + 51 windowed) |
|---|---|---|
| batch (`kv_batch_ok`) | 2 | 34 |
| wrapped (`kv_batch_wrap_ok`, 8.72) | 3 | 51 x 3 = 153 |
| interleaved | 16 | 51 x 16 = 816 |
| **chunk total** | | **850 -> 187, 663 removed** |

(If the wrapped arm cost the unwrapped 2, the chunk would be 136 launches and remove 714; the
snapshot's own launch adds 51, so 663 is the 8.72 figure.)

Price against the 8.70 measured batched chunk at 262144 (head_all=true, 53.32 ms):

| basis | removed launches | saving | share of the 53.32 ms chunk |
|---|---|---|---|
| 8.69 measured calibration (4,760 removed -> 11.76 ms) | 663 | 1.64 ms | 3.1 % |
| 1.603 us / launch (host submission, 8.65) | 663 | 1.06 ms | 2.0 % |
| 267 ns / launch (trace ordinary gap, 8.65) | 663 | 0.18 ms | 0.3 % |

(The fully batched 714 bracket: 1.76 ms / 3.3 %, 1.14 ms / 2.1 %, 0.19 ms / 0.4 %.)

The lead's alternative design (a) — ring cap = window + 7 (2056) so the batch's writes cannot
clobber a key the batch reads, no snapshot — was evaluated and not chosen: the kernels derive the
window from `cap` (`lo = npos > cap ? npos - cap : 0`, `kv_span_groups(..., min(npos, cap))`,
the mask `my_end <= cap`), so a 2056 ring would attend 2056 positions unless every kernel gains a
separate window constant, and `kv_bytes`, the capacity checks, the windowed group table and the
tests that assume `cap_window == KV_RING` would all need the ring size separated from the window
size. The snapshot design keeps every ring geometry at 2048 and every unwrapped window
bit-identical, adds one launch a wrapped layer call and two per-lane scratch buffers.

What was verified CPU-only (the 5090 was serving on port 8011, ~25.7 GB used): `gcc -fsyntax-only`
on shim.c ok, `blood check` ok, `blood build blood_inference.main --release` ok
(`LIBRARY_PATH=/tmp`), NVRTC compile of the embedded kernel unit (`sm_120`) ok with `kv_snap_b8`
and `kv_attn_partial_m` present, CPU test files green (`glimmer_math` 7/7, `glimmer_http` 9/9,
`glimmer_sample` 4/4, `glimmer_serve4` 20/20, `pack_engine` 1/1, `zz_s7b_tokens` 4/4), and the
probes pass: `probe_snapshot.py` (serial vs snapshot-resolved reads and a literal emulation of
the kernel's index formula and bounds, 12 chunk starts) and `probe_launch_count.py` (the census
above). Evidence: `fourlane-s4-forward-evidence/prefill-wrapped-ring/` (README, probes, logs,
`nvrtc_check.py`).

**GPU gate, green (the card was freed for it).** `zz_s7p_wrapbatch.blood` passes both arms:
parity of the wrapped arm against the interleaved arm on a 32-slot window ring at three chunk
starts (28, straddling; 29, wrapping 5; 33, fully wrapped) is worst |d| **0.0074** against a
0.05 bound. It is not the 0.0 an earlier draft of the gate asked for: the batch splits its
groups over the union span and tiles from the union start, so its fold order differs from a
position that had a launch to itself (the reason §8.6 gives for the batch arm; 0.05 is §8.7j's
attention-output bound). The full-model parity gate `zz_s7n_prefill_sync` is unchanged from
8.68/8.70: worst 0.16403 of logits, 8/8 argmax equal.

**Measured chunk at 262144** (head_all=true), four runs in the same window: **45.09, 45.11,
45.32, 45.35 ms** (zz_s7p, zz_s7n, zz_s7p again, zz_s7m) against 53.32 ms at 8.70 and 53.46 at
8.69 -- **8.0 ms, 15.0 per cent of the chunk**, six times the 1.64 ms the launch census alone
priced. The difference is the windowed attention itself: the interleaved arm runs eight
per-position attention launches per windowed layer call, each reading the whole 2048-position
window, and the batch arm reads the shared tile once for all eight positions (plus one
`kv_put_b8` instead of eight serial writes). Regression suite in the same window: 17 test files
green (zz_s7p 2/2, zz_s7o 2/2, zz_s7m 2/2, zz_s7n 1/1, zz_s6_prefill_parity 1/1,
zz_s6_prefill_batch 3/3, zz_s5_262k 2/2, zz_s2_attn_split 1/1, zz_s4_fourlane_lanes 1/1,
zz_s7j_bign 1/1, zz_s7g_attn 1/1, zz_s8_prefix 2/2, zz_s7_lane_engine 1/1, zz_s9_spec 3/3,
zz_s9c_sample 2/2, glimmer_serve4 20/20, glimmer_resident four lanes 7/7) and
`blood build blood_inference.main --release` ok. Evidence:
`fourlane-s4-forward-evidence/prefill-wrapped-ring/` (README, `gpu-gates.txt`, `gates.log`,
probes, `nvrtc_check.py`).

### 8.73 The wrap-batch attention fills 0.38 of the card -- and the group raise is worth ~0, not the 4.9-7.4 ms priced (CPU probe, no GPU run)

8.72's wrapped windowed arm (51 layer calls a chunk at depth) runs `kv_attn_partial_m`
through `kv_attend_dev8_wrap`, which takes its group count from `kv_span_groups(l.groups,
span)`. A windowed layer allocates `l.groups = kv_wave_group_window(2048) = max(32,
ceil(2048/170)) = 32` (wave 170 is the `kv_wave_groups()` occupancy query on the 512-thread
`kv_attn_partial`; stored logs: `kv wave groups=170 sms=170 occ=2 heads=2`), and the wrapped
span is the ring (2048), so `kv_span_groups(32, 2048) = min(64, 32) = 32` -- the span table's
2048 row is 64, clamped by the 32 the layer allocated. `bi_kv_attn_launch_m` launches grid
`(2 kv_heads, groups)`: **64 blocks of 256 threads** with 69760 B dynamic shared = one block
an SM (8.24: 123 registers, 69760 B shared, one block of eight warps a multiprocessor) =
**0.376 wave of the 170 SMs** -- 62 % of the card idle.

| groups | blocks | wave | per = ceil(2055/g) | tiles of 16 a block |
|---|---|---|---|---|
| **32 (shipped)** | 64 | 0.38 | 65 | **5** |
| 48 | 96 | 0.56 | 43 | 3 |
| 64 | 128 | 0.75 | 33 | 3 |
| 85 | 170 | 1.00 | 25 | 2 |
| 128 | 256 | 1.51 | 17 | 2 |
| 170 | 340 | 2.00 | 13 | 1 |
| 256 | 512 | 3.01 | 9 | 1 |

**Correction (the first cut of this section was wrong).** It priced a group raise by scaling
the wrapped call's time with the tiles a block walks, from a "~185 us at 32 groups" figure
it inferred by subtracting 8.72's whole-chunk delta (53.32 -> 45.3 ms = -8.02 ms over 51
windowed layer calls = 157 us a layer call) from the 8.47 trace's interleaved attention cost
(`8 x 41.9 us`), and it predicted 4.9 ms (64 groups), 6.1 ms (85) or 7.4 ms (128) a chunk.
Both steps are wrong:

- the 8.72 delta is a **changed call** -- `kv_snap + kv_put_b8 + kv_attend_dev8_wrap`
  replacing `8 x (kv_put + kv_attend)` -- so 157 us a layer call is the whole swap, not the
  attention launch; the first cut's own log printed `after_us - 2.1 = 193 us` against the
  `~185 us` in its README and then scaled the 193;
- the kernel's walk is `per = (span + groups - 1) / groups`, `begin = lo + grp * per`
  (shim.c, `kv_attn_partial_m`), so the smooth "half the tiles" scaling is not available:
  the wrapped 8-position batch has `end_max = npos + 7`, `span = 2055`, and g=85 and g=128 are
  **two** tiles a block, not 1.5 and 1.0.

**What the record actually says about a 2048-window group raise.** The only group sweep that
measured a 2048-position window is 8.21 `zz_s7i_groups`
(`fourlane-s4-forward-evidence/group-sweep.log`, split scalar kernel, one lane):

| groups | 8 | 16 | 32 | **64** | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|
| us | 101.6 | 55.7 | 34.0 | **26.1** | 31.4 | 49.9 | 85.6 | 160.0 |

The 2048-window optimum is **64 groups**, 1.31x the 32 it got; past 64 the fold and the
second wave claw it back. The fold moves the other way and walks every group slot: 8.47's
trace has `kv_attn_combine` at 10.0 us at 32 groups and 68.6 us at 256 -> ~0.262 us a group.

| groups | sweep (us) | gain vs 32 | fold added | net a call | chunk (51 calls) | share of 45.3 ms |
|---|---|---|---|---|---|---|
| 64 | 26.1 | 7.9 | +8.4 | **-0.5** | -0.03 ms | ~0 % |
| 128 | 31.4 | 2.6 | +25.1 | **-22.5** | -1.15 ms | -2.5 % |

At the measured 2048-window optimum the fold pays the group gain back to a rounding error;
128 is a net loss. Two caveats keep this from being final: the sweep is the split scalar
kernel at one position, not `kv_attn_partial_m` at eight, so the m kernel's own 2048 curve is
unmeasured (8.47's `BIGN_M` sweep is 262136 span and flat once one wave is filled, so it does
not settle 2048); and the wrapped attention is only a slice of the 157 us a layer call.
**The m kernel's own 2048 sweep (GPU window on the 5090, `prototype/zz_s7q_wingroups.blood`,
one lane, cap 2048 ring, `npos0 = 100001` fully wrapped, `kv_attn_batch_m_wrap`, 7 reps median
with a sync inside each):**

| groups | blocks | wave | us | worst abs d vs the 32-group answer |
|---|---|---|---|---|
| **32 (shipped)** | 64 | 0.38 | **38.57** | -- |
| 64 | 128 | 0.75 | **37.53** | 5.9e-6 |
| 85 | 170 | 1.00 | 39.21 | 7.7e-6 |
| 128 | 256 | 1.51 | 61.35 | 1.1e-5 |
| 170 | 340 | 2.00 | 63.89 | 1.1e-5 |
| 256 | 512 | 3.01 | 89.28 | 1.2e-5 |

The raise is a **measured negative**: the wrapped windowed call is ~38.6 us at the shipped
32 groups, 64 buys 1.0 us (a rounding), 85 is worse than 32, and 128 and up more than double.
The call is not tile-count-bound: `per = ceil(2055/g)` gives 2 tiles a block at 85 and 128,
and 256+ blocks spill past the one-block-an-SM shared-memory limit into a second wave; the
shipped 4-tile block is no slower than the 2-tile one (38.6 vs 39.2 us), so the fixed
per-block cost dominates. The windowed-attention slice of the 45.3 ms chunk is therefore
51 x 38.6 us = **2.0 ms (4.3 %)**, not the 9.4 ms the first cut assumed, and the 157 us a
layer call that 8.72 saved is the whole swap (`8 x (kv_put 2.1 + kv_attend 41.9)` against
`kv_snap + kv_put_b8 + kv_attend_dev8_wrap`), not an expensive wrapped call.

The change the sweep rules out: allocating a larger `group_window` (64, the 8.21 2048-window
optimum of the split scalar kernel, or 128) and having `kv_attend_dev8_wrap` take the raised
count for the wrapped span. With the m kernel's measured curve flat at 38-39 us through 85
groups, the 64 raise is -1.0 us a call and the fold (0.262 us a group, 8.47) adds +8.4 us on
top: a rounding at best, a 1.15 ms-a-chunk loss at 128. Not built; this PR is the recorded
negative (no engine code changed).

What was verified CPU-only (the 5090 was serving on port 8011, ~25.7 GB used): `blood check`
ok, `blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`), CPU test files
glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine
1/1, zz_s7b_tokens 4/4. Evidence:
`fourlane-s4-forward-evidence/prefill-wrapbatch-groups/` (README, `probe_fill.py`,
`probe.log`, `gates.log`, `sweep_gpu.log`). The GPU gate on the card: `blood test
zz_s7q_wingroups.blood --release --show-output` -> 1/1 pass (worst abs d vs the 32-group
answer 1.2e-5, bound 0.05).

Survey (technique level, credited in section 9): CUTLASS `examples/77_blackwell_fmha`
(Apache-2.0) -- context-phase FMHA tiles Q/K per threadblock, the fill-matching lesson;
FlashInfer `flashinfer/prefill.py` (Apache-2.0) -- plan/run split and `num_splits` from SM
count x CTAs/SM, the shape of a wave-derived group count; vLLM, SGLang, llama.cpp and
TileLang surveyed in 8.65-8.72, no new mechanism for this slice.

### 8.74 The full-span prefill attention is still the m geometry at 162 GB/s: the m4 warp-per-slice shape priced at 10.8-11.8 ms a chunk (CPU probe, no GPU run)

8.72 put the wrapped windowed arm at 187 launches a chunk and the 45.3 ms batched chunk
(8.72 measured: 45.09 / 45.11 / 45.32 / 45.35 ms at 262144, head_all). The next slice
in that chunk is the 17 full-span layer calls of `kv_attn_partial_m`
(`kv_attend_dev8` / `kv_attend_dev8_wrap`). 8.48 diagnosed the kernel as latency-bound
at 8 warps a SM: its block is one (kv head, group) of 256 threads whose **eight warps
are the eight batch positions**, the 64 KB Q tile (8 positions x 16 heads x 128 dims,
split f16 high/low) staged into dynamic shared -- 69,760 B, 1 block/SM at ~123
registers -- and, the probe showed, the suspects (Q reloads, cvt chains) are not the
wall. 8.49 then built the decode twin `m4` on the same int8 KV and the same split-f16
`mma.sync` fragments: one position a lane, eight warps walk *every-eighth* 16-position
tile with their own online-softmax state and their own shared slice, `__syncwarp` only,
Q residency 8 KB a block, 41,984 B static shared, 2 blocks/SM.

That geometry was never carried to the prefill call. What it measured on the decode
shape (8.49, 4 lanes x 262144 = 537 MB read):

| | m (prefill, 8 positions, 134.2 MB) | m4 (decode, 4 lanes, 537 MB) |
|---|---|---|
| shared | 69,760 B dynamic | 41,984 B static |
| blocks/SM | 1 | 2 |
| walk a warp | every tile of the group | every-eighth tile (`ceil(per/128)`) |
| measured | **826.8 us at the served 170 groups** (797.1 at the bench's 85) | 534.1 / 553.6 / 600.2 us bench; 771.1 us engine pair |
| rate | **162 GB/s** | 1005 GB/s bench, 696 GB/s engine pair |

The served global layer allocates `group_global = ceil(262144/170) = 1543` positions ->
`g_global = 170` groups, and `kv_span_groups(170, 262136)` returns the allocation (past
12288), so the served full-span call is **170 groups = 340 blocks = 2.00 waves**: 17
calls x 826.8 us = **14.1 ms = 31 % of the chunk**. Carried to the prefill call's bytes,
the m4 rate gives 134.2 MB / 696-1005 GB/s = 134-193 us a call:

| basis | us a call | 17 calls | saving | share of 45.3 ms |
|---|---|---|---|---|
| m4 engine pair (696 GB/s) | 193 | 3.3 ms | **10.8 ms** | **23.8 %** |
| m4 bench best (1005 GB/s) | 134 | 2.3 ms | **11.8 ms** | **26.0 %** |
| data floor (1690 GB/s) | 79 | 1.4 ms | 12.7 ms | 28.1 % |

The fold grows with the m4 shape (`part8` a slot a warp: 22.6 MB at 170 groups per
lane), and the combine walks 8x the group slots; 8.49's clamp sweep measured the engine
pair flat 770-777 us across clamp 21..256, so the fold does not eat the win. The
windowed arm (51 calls x 38.6 us = 2.0 ms, the 8.73 lead sweep) is a separate slice and
not priced here (a warp-per-slice walk at span 2055 would be one tile a warp against
five, but 64 blocks is 0.376 wave, so occupancy is the constraint there).

**Not measured.** No kernel was built: port 8011 was serving on the 5090 (~25.7 GB
used), so this is a CPU-only probe (tree arithmetic + the stored 8.47/8.48/8.49
calibrations). The GPU gate is `prototype/zz_s7r_warpattn.blood` (to write before the
window): parity of the warp-per-slice slice-fold against the shipped m answer at the
s7j fixture span (bound 0.05, the 8.7j attention-output bound; the m4 precedent
measured 0.00893 bench / 1.2e-07 on its fixture), the rate at 262136 (same 134 MB), then
the batched chunk at 262144 against 45.3 ms, then the regression suite and
`blood build blood_inference.main --release`.

Verified CPU-only: `blood check` ok, `blood build blood_inference.main --release` ok
(`LIBRARY_PATH=/tmp`), CPU test files green (glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4). No
engine code changed. Evidence: `fourlane-s4-forward-evidence/prefill-attn-warp-slice/`
(`probe_warp_slice.py`, `probe.log`, `gates.log`, README).

Survey (technique level, credited in section 9): FlashInfer `flashinfer/prefill.py`
(Apache-2.0) -- split-K/prefill planning, `num_splits` shape; vLLM
`vllm/v1/attention/backends/flashinfer.py` (Apache-2.0) -- context-phase FMHA tiling;
TileLang (Apache-2.0) `examples/gemm_sm120/sm120_nvfp4_blockscaled_gemm.py` -- the
block-scaled MMA is a GEMM route, not attention; SGLang `model_runner.py` /
`cuda_graph_config.py` -- nothing new for this slice. The warp-per-slice shape itself is
this engine's own 8.49 `m4` (occupancy diagnosis after the design study 4.1).

### 8.75 The warp-per-slice prefill attention built and measured a negative: m8 is 1.5-1.75x slower than the shipped m -- the 8x KV re-read is not served by L2 (kernel removed)

8.74 priced carrying the 8.49 m4 decode geometry to the prefill full-span call at 10.8-11.8 ms
a chunk. This iteration built that kernel -- `kv_attn_partial_m8`, CPU-only (port 8011 was
serving on the 5090, ~25.7 GB used) -- and corrected the price. `kv_attn_partial_m8` is the
m4 decode body at the prefill call's batch: one (batch position, kv head, group) block of
256 threads, its eight warps each walk every-eighth 16-position tile of the group's union
span with their own online-softmax state and their own shared slice, Q residency 8 KB (16
head rows), **41,984 B static shared**. Each position's partials land in a `groups*8` table
(slot `grp*8 + warp`), and the existing `kv_attn_combine` launched with `groups = groups*8`,
`nbatch = 8` folds all eight positions -- the m4 convention (8.49), reused unchanged.

ptxas for sm_120 puts `kv_attn_partial_m8` at **128 registers, 0 spills, 41984 B smem** --
the m4 twin's exact profile, against the m batch kernel's 127 regs and 69,760 B dynamic smem
(1 block/SM): 256 threads x 128 regs = 32768 regs and 41984 B smem, so **2 blocks/SM**.

The corrected price. 8.74 priced the call at 134.2 MB read once -- the m batch kernel's byte
count (its 8 warps share a staged tile). The m8 block is one position, so its eight position
blocks of a group each walk the group's span: **8 x 134.2 MB a call**. The win turns on the
L2: one group's span is 1543 positions x 512 B = 790 KB (0.9 % of the 92 MB L2), and the
m8 grid x = 16 (8 positions x 2 kv heads) puts the eight position blocks of a group adjacent,
so the L2 is asked to serve 7 of 8 reads.

| basis (17 full-span calls a chunk) | us a call | 17 calls | vs m's 14.1 ms |
|---|---|---|---|
| 1 DRAM pass at the m4 rate + 7 L2 passes at 4.2 TB/s | 357 | 6.1 ms | **-8.0 ms (17.6 % of 45.3)** |
| 1 DRAM pass at the 1690 GB/s ceiling + 7 L2 passes | 303 | 5.2 ms | -8.9 ms (19.7 %) |
| if the L2 misses all seven re-reads | 1068 | 18.2 ms | a regression |

The gate's rate test is the L2 question; only a measured m8 < m makes wiring the call site
worth doing.

**Measured on the card** (GPU window 2026-12-27 21:04, `blood test zz_s7r_warpattn.blood
--release --show-output` on main 312a999 + this branch): parity is exact -- m8 against the
shipped `kv_attn_batch_m` at 262136, 8 positions, worst abs d **0.0** (bound 0.05) -- and the
rate is a **negative**:

| groups | m us (shipped) | m8 us | m8 / m ratio |
|---|---|---|---|
| 85 | 784.5 | 1179.5 | 0.665 |
| 170 (served) | 807.4 | 1414.2 | 0.571 |
| 256 | 1073.5 | 1641.9 | 0.654 |

m8 is 1.5-1.75x slower than m at every count: the 8x KV re-read is not served by the L2 as
the price assumed (a group's 790 KB span is re-read by its eight position blocks while the
rest of the grid streams the 134 MB of the layer, so the re-reads miss). The warp-per-slice
shape wins for the decode call (8.49: four lanes, one block a lane, 537 MB read once) but for
the prefill call the sharing across the eight batch positions -- m stages each 16-position
tile once and all eight warps read it -- is worth more than the extra occupancy. **The m8
kernel, its launcher/FFI and the gate were removed; this PR is the recorded negative.**

Verified CPU-only before the window: `gcc -fsyntax-only vendor/cuda/shim.c` rc=0; NVRTC compile of the embedded
kernel source `--gpu-architecture=sm_120 --std=c++17` rc=0 (m8 present); `blood check` ok;
`blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`); `blood lint` 0 warnings
from the new gate file; CPU test files green (glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4). Evidence:
`fourlane-s4-forward-evidence/prefill-attn-m8/` (`probe_m8.py`, `probe.log`, `resources.txt`,
`gates.log`, README). The warp-per-slice shape is this engine's own 8.49 m4 (credited at
8.74); no new source was read this iteration.
### 8.76 The full-span prefill attention stages a DEPTH-stage cp.async tile ring (parity bit-identical; rate + chunk gate written, GPU run pending)

8.75 built the warp-per-slice (m8) geometry and measured it a negative: 1.5-1.75x slower
than the shipped `kv_attn_partial_m`, because its eight position blocks re-read a group's
KV eight times and the 134 MB does not fit L2. The shipped m geometry reads each KV cell
once (all eight warps share one staged 16-position tile), so the slice stays the same
kernel and the wall is the one 8.48 diagnosed: **latency at 8 warps a SM**.

`kv_attn_partial_m` stages ONE 16-position tile per step with plain `uint4` loads (4,096 B
of cells + 128 B of scales), then two `__syncthreads()` around the mma/softmax block.
Nothing is in flight while the block computes: 340 blocks x 4,096 B = **1.39 MB**, 0.78 us
at the 1.79 TB/s card ceiling, against a measured **4.26 us a tile** (826.8 us a call /
2 waves / 97 tiles). The slice: 17 full-span layer calls a chunk x 826.8 us = **14.1 ms**
of the 45.3 ms chunk.

`kv_attn_partial_mp2 / mp4 / mp8` are the same walk with a DEPTH-stage cp.async ring; one
stage = 16 positions x 256 B of cells + ksf[16] + vsf[16] = **4,224 B**, so the dynamic
shared is 65,536 B of split-f16 Q + DEPTH x 4,224 = **73,984 / 82,560 / 99,328 B** against
sm_120's 100 KB per-SM cap (1 block/SM, like the shipped kernel). The prologue issues up
to DEPTH tiles (`cp.async.cg` 16 B cells, `cp.async.ca` 4 B scales) with one
`commit_group` a tile; the walk waits `cp.async.wait_group(DEPTH-1)` while
`ti + DEPTH < ntiles` and `cp.async.wait_group 0` in the tail (8.76b), then one
`__syncthreads()`, computes the tile on stage `t % DEPTH` with the shipped body's own
arithmetic, then after the end-of-tile `__syncthreads()` issues tile `t + DEPTH` into the
freed stage. Same two barriers a tile; the 8.72 snapshot resolution, the 8.72 `my_lo` /
`my_live` masks and the tail clamp are the shipped staging text. ptxas (sm_120): mp2
125 regs, mp4 121, mp8 120, 0 spills (shipped m: 127).

The generator (`fourlane-s4-forward-evidence/prefill-attn-pipeline/gen_pipeline_kernel.py`)
emits the twin CUDA source as a C string literal from the shipped kernel body verbatim, so
the arithmetic is literally the shipped source; `--apply` splices it into `shim.c` before
`BI_KV_M4_SRC` (and replaces the block on a re-run, so the generator stays the single
source). The Blood side is one new FFI pair (`kv_attn_batch_mp`, `bi_kv_attn_batch_mp`
+ `bi_kv_attn_launch_mp`) with the shipped launcher's validation and fold, a `depth`
parameter on `kv_attend_dev8` / `kv_attend_dev8_wrap` (default 0 = shipped), and
`BLOOD_ATTN_DEPTH` read once per chunk in `forward_prefill` (0/absent = shipped). `std.sys.Env`
was added to the `needs` rows of the prefill call chain (`forward_prefill`, `batch_step`,
`batch_step_duty`, `run_slots`) and to the three test helpers that call `batch_step_duty`
(no behaviour change with the variable unset).

Price (CPU probe, `probe_pipeline.py` / `probe.log`):

| depth | smem B | in flight MB | covers us | us a call @814 GB/s | @696 GB/s | chunk ms @814 / @696 |
|---|---|---|---|---|---|---|
| 1 (shipped) | 69,760 | 1.39 | 0.78 | 828 (measured) | 828 | 45.3 |
| 2 | 73,984 | 2.79 | 1.56 | 165 | 193 | 34.0 / 34.5 |
| 4 | 82,560 | 5.57 | 3.11 | 165 | 193 | 34.0 / 34.5 |
| 8 | 99,328 | 11.14 | 6.22 | 165 | 193 | 34.0 / 34.5 |

At the 500 GB/s a third of the way down the sweep: 268 us a call -> 17 calls 4.6 ms ->
chunk **35.8 ms (-21 %)**; at 350 GB/s: 383 us -> chunk 37.8 ms (-16.6 %). The slice is
worth **9.5-12.8 ms (21-28 % of the chunk)**, the biggest single lever in the chunk after
8.72.

**Parity measured** (the short parity arm ran on the card during the CPU-only iteration;
port 8011 was serving, so only those short kernels ran): depth 2/4/8 against the shipped
`kv_attn_batch_m` at 262136 positions, 8 positions, 170 groups -- **worst |d| = 0.0 at all
three depths** (bit-identical: same source, same arithmetic, same partials). The wrapped
ring snapshot arm failed its assert on that run (`worst |d| = 1.524` at depth 2) and the
tail arm never ran; see **8.76b** for the cause (the gate aliased the batch's eight
outputs into one buffer) and the hardening of the tail wait. **The rerun (wrap/tail arms,
the depth sweep 85/170/256 groups, and the chunk at 262144 with `BLOOD_ATTN_DEPTH=2/4/8`)
is pending the GPU gate window** -- on the serving card: `ss -ltn | grep 8011` (must be
free), `nvidia-smi` (< 20 GB used), stop `systole-serve-guard.timer` first if free.

Gate: `prototype/zz_s7s_attnpipeline.blood` -- parity of depths 2/4/8 vs shipped (262136 /
170 groups, wrapped-ring snapshot with the 32-slot ring at pos0 30, tail span 32 groups 8,
all exact 0.0), rate sweep at 262136 groups 85/170/256, and the chunk at 262144 (head_all)
with `BLOOD_ATTN_DEPTH` selected, against 45.3 ms (assert chunk < 45.3 ms x 1.05). Kernel
tightness: bytes in flight a block 4 KB -> 32 KB at depth 8 (11.14 MB a call, 6.22 us of
latency covered vs the 4.26 us tile); 16 B `cp.async.cg` cells + 4 B `cp.async.ca`
scales; same shared layout (bank conflicts unchanged); 0 spills; no warp specialisation (all
256 threads stage 1 uint4 each per stage); same launches (partial + combine, no host sync
inside); the two barriers a tile are kept (stage reuse needs the end-of-tile barrier).

Verified CPU-only: `gcc -fsyntax-only vendor/cuda/shim.c` rc=0; NVRTC sm_120
(`nvrtc_check.py`) rc=0 with mp2/mp4/mp8 present; `ptxas -v` 125/121/120 regs, 0 spills;
`blood check` ok; `blood build blood_inference.main --release` ok (`LIBRARY_PATH=/tmp`);
`blood lint` unwarned on the new file; CPU tests green (glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4). Evidence:
`fourlane-s4-forward-evidence/prefill-attn-pipeline/` (`probe_pipeline.py`, `probe.log`,
`gen_pipeline_kernel.py`, `nvrtc_check.py`, `parity.log`, README). Survey (8.74 added no
new source; this iteration read FlashInfer `csrc/cake_fmha/cuda/context_bf16/default.cu`
:44-47 NUM_Q_STAGES 2 / NUM_KV_STAGES 3, :1191-1195 kv_full/kv_empty mbarrier init, :2639
mbarrier_wait on the staged smem B, :2754-2769 stage rotation and phase flip; CUTLASS
`examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp`
:76-77 StageCountQ 2 / StageCountKV 3-4 and :151-152 `PipelineTmaUmmaAsync`;
`.../sm100_fmha_load_cpasync_warpspecialized.hpp`:208-210 `cp_async_zfill<16>` -- the
multi-stage async staging ring is the same idea; the ring in this kernel is ours, without
warpspecialisation because the 8 warps here are the 8 batch positions).

### 8.76b The ring's tail wait no longer leans on empty commits, and the parity gate stops aliasing outputs

The first GPU run of the 8.76 ring (depth 2, 4, 8) measured **+17-19 % a call and -4.6 % a
chunk at depth 2** (262136 / 170 groups: 810.2 -> 689.9 us; chunk 45.32 -> 43.25 ms; depth
4/8 no better), and the full-span arm was **bit-identical** (worst |d| 0.0 at all three
depths). The wrapped-ring snapshot arm failed its parity assert (`worst |d| = 1.524` at
depth 2). Two things were wrong there:

* **The gate aliased all eight output buffers of a batch into one scratch output**
  (`sc.out` x 8, `wsc.out` x 8 in `zz_s7s_attnpipeline.blood`). `kv_attn_combine` launches
  `nbatch` blocks (one per position, `ctaid.x >> 5`) that all write the same 32 x 128
  floats, so the "reference" and the "got" were whichever block finished last. On the
  full-span arm that was harmless because all eight positions' outputs are identical
  (same Q, no mask binds); on the wrapped arm the eight positions differ (their `my_lo`
  offsets differ: 0/0/0/1/2/3/4/5), so a change in winner reads as a parity failure. The
  gate now allocates one output buffer per position for both the shipped and the depth
  calls, and the main arm also gives the eight positions eight different queries so the
  fold of `part8` is actually checked per batch. (The production helpers
  `kv_attend_dev8`/`kv_attend_dev8_wrap` already pass eight distinct outputs.)
* **The ring's `cp.async.wait_group(DEPTH-1)` assumed an empty `commit_group` counts as a
  pending group.** That reading is the one FlashInfer's `ISSUE` macro and CUTLASS's
  `sm80_mma_multistage` prologue (`if (k_tile_count <= 0) clear(...)` + `cp_async_fence()`,
  then `cp_async_wait<Stages-2>`) both rely on, so it is probably right -- but it does not
  have to be leaned on. The ring now waits with `wait_group(DEPTH-1)` only while
  `ti + DEPTH < ntiles` (all DEPTH most recent groups are real tiles); once fewer than
  DEPTH tiles are still ahead (the tail of a long span, and any `ntiles < DEPTH` span like
  the wrapped arm's `ntiles = 1`), it waits `wait_group 0`. Under positional semantics this
  is a no-op (the result is bit-identical); under a count-based reading it removes the
  hazard. Full-span cost: the last DEPTH of ~97 iterations wait for the tile just issued
  (a copy that was issued an iteration earlier), a few microseconds a call.

CPU-only again (port 8011 listening, 25.7 GB used): `gcc -fsyntax-only`, NVRTC sm_120
(`mp2/mp4/mp8` present), `ptxas -v` 125/119/120 regs 0 spills, `blood check`,
`blood build blood_inference.main --release`, CPU tests all green. The wrap/tail arms, the
rate sweep and the chunk gate still need a free GPU window. Sources read for the
empty-group question: FlashInfer `attention/msa_sparse_decode_fp8kv_sm103/c12.cuh` (the
`ISSUE` macro's `else { cpcommit(); cpcommit(); }` keeps the K/V group count at
`2 * NSTAGE`, the consumer waits `cpwait<2 * NSTAGE - 1>`), CUTLASS
`include/cutlass/gemm/collective/sm80_mma_multistage.hpp` (prologue `cp_async_fence()`,
consumer `cp_async_wait<Stages-2>()`), and `include/cutlass/arch/memory_sm80.h`.

### 8.82 P0: the W4A16 decode kernel passes the rate gate -- activations as f16 in shared, scale LUT, one-chunk-ahead x prefetch

The 8.79 kernel's activation path was the remaining gap: every thread converted its own 64
activation values per chunk (4 F2F + 2 PRMT per group) from 32 float2 loads issued at the chunk
top, and each warp re-read the same 4 x 256 floats. 8.82 moves the conversion to the block once a
chunk: 128 threads each convert 8 values (two float4 loads, eight F2F) into a double-buffered
shared f16 tile `sxf[2][4 * 256]`, loaded one chunk ahead into 8 registers per thread
(`w4_prefx`/`w4_putx`), so the group loop's B fragment is two LDS.U32 per group and the chunk-top
conversion never waits on DRAM. The scale byte is read through the 256-entry shared f16x2 table
(8.81's `s_tab`, kept); the code-byte table (`c_tab`) was measured a negative (random-index LDS
bank conflicts) and removed -- the PRMT decode stays, bit-identical.

Standalone NVRTC harness A/B on the ffn gate shape (cold 150 MB flush, median of 5, same clock
window): 8.79 register x 88.1 us, x in shared 75.7 us, + scale LUT 71.7 us, + code LUT 79.9 us,
3 blocks/SM (ST=3) 75.7 us (no gain). The kernel is not occupancy- or instruction-count-bound: 38
group SASS instructions at 2 blocks/SM was no faster than 82 at the same occupancy; the win is the
load/conversion traffic and its latency.

GPU gate (zz_s8a, 2026-12-28 03:56-04:05, port 8011 stopped for the window and restored after):

* parity, 48 x 6656: worst difference 6.866455e-5 (bound 0.05), 4 of 4 lanes agree; forced
  split-K ks = 3: 5.531311e-5, 4 of 4 argmax lanes agree.
* rate, w4a16 vs k4t (MB/s): attn q|gate|k|v 1,186,423 vs 935,597; attn output 1,034,727 vs
  817,094; ffn gate **1,434,489** vs 1,094,634; ffn up 1,434,001 vs 1,092,550; ffn down 1,327,024
  vs 858,619. Five-shape total 202.8 us vs 277.4 us for 272 MB (1,342 vs 981 GB/s).
* **rate claim: ffn gate >= 1,400,000 MB/s -- PASS (1,434,489, 80.1 % of the card).**
* step @262144: 42,224.8 us (unchanged -- the kernel is not wired into the decode path yet, so
  this is a gate-satisfied kernel, not yet a step win). Regressions green: zz_s3_gemv_k4m 4/4,
  zz_s7h_pipe 1/1, zz_s6_prefill_parity 1/1, glimmer_serve4 20/20.
* Launch fix 8.80b (also in gen_w4a16.py): the kernel takes 16 params; all of them go in `args[]`
  and extra = 0. cuLaunchKernel's `extra` is a parameter-buffer pointer and is not merged with
  kernelParams -- a 13-entry args[] plus 3 extras is CUDA_ERROR_INVALID_VALUE.
* Next: wire gemm_nvfp4_w4a16 into the 4-lane decode path (drop-in for gemm_nvfp4_k4t), parity
  the step output, and measure the step (weights 18 GB at 1,342 GB/s ~ 13.4 ms against k4t's
  ~18.6 ms at 981 GB/s predicts 42.2 -> ~37 ms on the five shapes alone).

Credits: shared activation staging + one-chunk-ahead prefetch follow the staging pattern of 8.76's
prompt ring and basalt's prompt kernels (q/k/v staged as f16 in shared, MIT); the shared
byte->f16x2 table is the k4t kernel's own approach (shim.c, 8.49 section). Technique notes in
STATUS.md.

## 8bis. The roadmap this work now follows

`DESIGN-STUDY.md` at the engine root is the design study of December 2026 (sub-agent research,
sources verified with licenses): the two instruction-bound kernels both have tensor-core routes on
sm_120, which has `mma.sync` s8/bf16 and block-scaled NVFP4 but no tcgen05/TMEM. Its prioritized
roadmap -- numerics probe, tensor-core prefill attention (61 -> 3-6 ms), Marlin-style dequant+mma
weight GEMM (80 -> 16-20 ms decode), layer x lane launch batching, CUDA graphs over the fixed
68-iteration loop -- supersedes further memory-side restructuring of the attention walk, which
section 8.23's measurements rule out. Item 1 is delivered as section 8.24. The build state and kernel design live in
`fourlane-s4-forward-evidence/attn-bench/f_mma-design.md`; toolchain facts verified there (NVRTC
takes `-I` not `--include-paths`; wmma needs the 4-arg `mma_sync` on this header) are recorded so
the port does not rediscover them.


### 8.84 P1 prefill chunk 8 -> 64: the wide-chunk weight kernel `gemm_nvfp4_p64` built (CPU-only)

The 8-position chunk at 262144, head_all, depth 4 (8.76c) is 43.15 ms = 5.39 ms/pos =
185 tok/s (the 8.72 wrap-batch took a chunk from 53.32 to 45.3 ms; the ring took it to
43.15). Its slices, priced from the measured numbers (`fourlane-s4-forward-evidence/
prefill-chunk64/probe_chunk64.py`):

| slice | measured | floor (1.79 TB/s) | gap | what to port |
|---|---|---|---|---|
| weights, 68 layer calls, 18.51 GB through `gemm_nvfp4_tma` | 23.67 ms (814 GB/s) | 10.76 ms | 12.9 ms | NT-wide mma tiles (`gemm_nvfp4_p64`) |
| full-span attn, 17 calls x 698 us | 11.87 ms | 1.4 ms | 10.5 ms | 96-row query tile (PROWS=96, PBN=32) |
| wrapped window, 51 calls x 38.6 us | 1.97 ms | - | - | share the KV tile across query rows |
| six elementwise families (8.66 trace 6.9 %) | 2.98 ms | - | - | already fused to one launch a family |
| rest (kv_put, loop, head 0.757 GB, sync) | 2.67 ms | 0.42 ms | 2.25 ms | - |

**The chunk-size lever.** One weight pass is per CHUNK, not per position: 18.51 GB is read
once whatever the width. Chunk 64 would amortise that same 23.7 ms read over 8x the tokens
-> ceiling ~2,700 tok/s at the current 814 GB/s rate, ~4,650 at the 1.4 TB/s W4A16 gate,
~5,950 at the 1.79 TB/s floor (bar: >= 600 tok/s, 3.2x today).

**What attention does at chunk 64 (the catch).** `kv_attn_partial_m` serves 8 query rows a
call (8 warps = 8 positions), so chunk 64 would issue 8x the full-span calls = 136 x 698 us
= 94.9 ms, twice the 64-token weight pass, unless the prompt attention also gets a wider
query tile. Basalt's prompt geometry is the model: `PNW=6, PROWS=96` (6 positions x 16
heads, G=32/2), `PBN=32` KV cells; a 96-row tile reads a 32-cell KV tile once per 16 query
heads. So P1 has two halves: the wide GEMM (this iteration) and the 96-row prompt attention.

**Built this iteration (CPU-only; port 8011 serving, 25.7 GB of the 5090 in use).**
`fourlane-s4-forward-evidence/prefill-chunk64/p64_kernel.cu` =
`gemm_nvfp4_p64`, the 8.82 `gemm_nvfp4_w4a16` body generalized from 4 live + 4 pad token
columns (NT=1) to NT token tiles of 8 (`P64_NT=2` -> 16 tokens a block): one decoded weight
fragment feeds NT mma m16n8k16 f16 f32 tiles into `d[NT][4]`, activations staged as f16 in
shared, 3-stage cp.async ring, 128 threads, 64-row blocks, grid (row tiles, token tiles).
ptxas sm_120: 77 regs, 0 spills, 46,080 B static smem (<= 48 KB, 2 blocks/SM possible),
32 HMMA (NT=2 x 16 groups), 32 LDGSTS.128 + 8 LDGSTS.64. Spliced into the shim + FFI by
`gen_p64.py` (`cuda.Gpu.gemm_nvfp4_p64(codes, scales, x, y, rows, cols, ts, tokens)`):
`blood check`, `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp) green;
gcc -fsyntax-only on the shim green. NOT wired into `forward_prefill` (the 64-position
loop and the 96-row attention are the next iteration's work).

New GPU gate `prototype/zz_s7t_chunk64_gemm.blood` (written before the window):
* parity: `gemm_nvfp4_p64` (16 tokens) against 16 per-token `gemm_nvfp4_w4a16` references
  (each token's x row in lane 0, other lanes zero) on a 64 x 6656 real-width rectangle:
  worst |d| <= 0.05, every token's argmax agrees; tail arm (13 tokens vs 16) leaves the
  odd columns untouched;
* rate: ffn gate shape (19968 x 6656, 74.76 MB) 8 tokens vs 64 tokens: the 64-token call
  must cost <= 1.5x the 8-token call (same weight read, 8x tokens).

Gate (GPU window, `BLOOD_PACK` set):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7t_chunk64_gemm.blood --release --show-output
```
CPU gates this iteration: `blood check` ok; `blood build blood_inference.main --release` ok;
`blood test glimmer_serve4.blood --release` 20/20; glimmer_math 5/7 (the 2 failures are
`glimmer_elem.blood` / `glimmer_resident.blood` GPU tests: `cuda.Live` unavailable with
8011 serving, expected in a CPU-only window).

Also priced, independently of P1: the 9th-token step (`batch_step_duty` always calls
`forward_looped_res4` after a chunk) costs 37.78 ms at 262144, so one iteration is ~81 ms
for 9 tokens = 111 tok/s; skipping it when no lane decodes gives 185 tok/s (1.7-1.9x at 262K).

Evidence: `fourlane-s4-forward-evidence/prefill-chunk64/README.md` (probe.py, probe.log,
p64_kernel.cu, gen_p64.py). Study: `STUDY.md` 2026-12-28 05:20 entry.

### 8.84c P1a weight kernel geometry E: one weight pass for a 64-token chunk (CPU-only)

The 8.84 kernel generalized `gemm_nvfp4_w4a16` to NT token tiles, but with NT=2 (16 tokens
a block) a 64-token chunk still made 4 token-tile blocks per row tile, each re-reading the
whole weight (the 74.76 MB ffn shape moves 2,600 blocks apart, so the re-reads go to DRAM),
and f32 x was read by every row-tile block (532 MB a call, 7x the weight bytes). The 07:22
window measured the consequence: 99.3 us at 8 tokens, 396.5 us at 64 = 4.0x (gate 1.5x).

Geometry E is the shape basalt's wide instance already uses (`nvfp4_wide(nt)`: RS=128,
CS=2, CH=256, ST=4, NT; CUTLASS examples/79 for the block-scaled sm_120 tile):
128 weight rows x CS=2 column halves = 16 warps = 512 threads, one block per row tile
holding all <= 64 tokens (grid `(ceil(rows/128), 1)`), a 4-stage cp.async ring over CH=128
(stage 128 rows x 64 B codes + 8 B scales = 9,216 B), NT=4 n-tiles of 8 tokens per warp,
and f16 activations: a one-launch `p64_cvt_x` (raw PTX `cvt.rn.f16.f32`, the w4a16 rounding)
converts the whole x [tokens][cols] once per call into a lazily grown scratch, and the
kernel stages a double-buffered 64 x 128 shared f16 tile. Dynamic smem 71,680 B -> 1
block/SM at 16 warps/SM; ptxas sm_120 96 registers, 0 spills, 0 stack, 32 HMMA, 32 LDGSTS.

Also fixed in the same commit: the 8.84/8.85 kernel's dynamic shared array was named
`smem`, which the earlier kernels concatenated into the same NVRTC TU already declare; the
combined TU failed with `declaration is incompatible with previous "smem"` (the standalone
compile never saw it). It is `p64_smem` now and `nvrtc_shim_check.py` (the real 12-part
concatenation) compiles 0 errors on sm_120; the 512 threads fill all 256 entries of both
LUTs. CPU gates green: NVRTC standalone + shim TU rc=0, gcc -fsyntax-only shim rc=0,
`blood check`, `blood build blood_inference.main --release`, `blood lint` no findings in
zz_s7t, glimmer_serve4 20/20, glimmer_http 9/9, glimmer_sample 4/4, pack_engine 1/1,
zz_s7b_tokens 4/4. **GPU not free** (port 8011 serving, 25.7 GB used): `zz_s7t` parity +
rate (8 vs 64 tokens <= 1.5x), expected 64-token ~100-150 us, not yet measured.

Evidence: `fourlane-s4-forward-evidence/prefill-chunk64/README-geomE.md`.


### 8.86b/8.86c P1b: the 32-cell prefill attention kernel (H32) -- K/V staged once a tile, Q in registers, 3 blocks/SM (8.86b, merged: 2,944 us = 2.20x); v3 adds the rescale skip, ex2, and bank-conflict-free padding (8.86c, CPU-only; GPU gate written, not run)

The 8.85 p64 kernel served 64 positions in one call (5,037 us vs 6,493 us for 8 shipped
calls, lead 07:22 = 1.29x), but it still runs the shipped body's per-warp instruction
census per 16-cell tile: ~791 SASS per warp (64 K + 64 V codes dequantised in the loop,
64 Q LDS, 128 mma with the hi/lo Q pair, 64 __expf + 64 dreg rescales). The 600 tok/s
chunk-64 arithmetic (weights <= ~25 ms, attention <= ~40 ms: 17 calls x <= 2.3 ms) needs
~2x more than p64. 8.86b (merged 1c5e84b) built the H32 redesign; 8.86c (this commit,
CPU-only; port 8011 serving, 25.7 GB of the 5090 in use) tightens its inner loop.

**What H32 does (v1 -> v2 -> v3).** Block = 4 query positions x 16 heads of one kv head
(128 threads, warp w = position tile*4+w), cells streamed in 32-cell tiles. K/V int8
codes are dequantised **block-cooperatively once a tile** into shared f16 (each of the
128 threads unpacks 2 cells x 16 dims of K and V: 32 values a thread), so the per-warp
dequant of the shipped body disappears from the inner loop; the per-cell K scale stays on
the score (`ksf[n]`) and the V scale is folded into P (`vsf[n]`), so the mma arithmetic
is the shipped one (bit-identical claim 0.0 -- the gate still bounds 0.05). v1 kept the
Q hi/lo pair in 32,768 B shared (2 blocks/SM, 49,664 B); v2 moved the Q A-fragments into
64 registers (qh[8][4] + ql[8][4]), dropping Q shared entirely: 16,896 B shared -> 3
blocks/SM = 12 warps/SM. v3 (this commit):

* **exact-equality rescale skip** (FlashInfer's `no_correction` path): when the tile max
  raises neither row's anchor the correction scale is exactly 1 -- skip both exps and
  the 64 dreg rescales. The combined predicate `mn0 != m0 || mn1 != m1` is false on
  almost every tile once the running max is set (first few hundred cells), so the hot
  path pays one FSETP + BRA; measured SASS in the HMMA span 788 (v2) -> 669 (v3), the
  152 FMUL of v2's unconditional rescale drops to 116, the 18 FSETP.GEU + 32 PLOP3 go
  away;
* **`ex2.approx.ftz`** (raw PTX, x * LOG2E folded) replacing the `__expf` lowering: the
  18 exponentials a tile are the same count, but v2's `__expf` emitted an FSETP.GEU
  range clamp + select around each (18 FSETP.GEU + 32 PLOP3 gone in v3) and an extra
  FMUL/FADD pair; basalt's prompt kernel uses the same exp2 path;
* **bank-conflict-free shared padding**: v2's k16 [32][132] halves (264 B stride = 8.25
  words) and v16t [128][32] halves (64 B stride = 16 words) make the 8-lane mma
  B-fragment loads hit 4-8 banks the same; k16 rows are now 18 u32 words (72 B, bank
  step 18) and v16t dim rows 34 halves (68 B, step 17 words: 0,17,2,19,4,21,6,23 across
  the 8 fragment rows), 2,304 + 8,704 + 256 = 11,264 B;
* ptxas sm_120: 168 regs, 16 B stack / 16 B spill stores + 16 B spill loads (9 LDL/STL
  ops; v2: 168 regs, 40 B stack / 64 B spill stores / 56 B spill loads, 21 ops -- both
  measured on the standalone NVRTC compile), 3 blocks/SM = 12 warps/SM; 128 threads
  (128 x 168 x 3 = 64,512 of 65,536 regs).

**Priced (STUDY 2026-12-28 11:40).** v2's 400 instrs/warp/tile were the lead's estimate;
the compiled loop (HMMA span) is 669 SASS for v3 and 788 for v2 against 788 for the
shipped body at 8 warps/SM (and 12 warps/SM for H32): the instruction-per-warp cut is
15 % v2 -> v3 on top of the staging win, and the warps/SM is 12 vs 8. Rate gate
(zz_s7v, written before the window): median of 3 h32 calls vs 3 x 8 shipped calls at
262136 / 170 groups, gate `h32 <= 8 shipped * 0.5` (<= 2.5 ms a call at the lead's
6,493 us 8-call baseline). Measured by the lead (2026-12-28 window, 262,136 / 170
groups): 8.86b v1 (Q in shared, 49,664 B, 8 warps/SM) parity 0.0, 3,558 us = 1.82x FAIL;
8.86b v2 (Q in registers, 16,896 B, 3 blocks/SM) parity 0.0, **2,944 / 2,950 us vs
6,486 / 6,505 = 2.20x PASS** (merged as 1c5e84b). 8.86c v3 (this commit) is not yet
measured: port 8011 serving, 25.7 GB of the 5090 in use.

**Also fixed:** `gen_attn_h32.py` was not idempotent -- a second `--apply` appended a
`;` and a duplicate `// --- P1b ...` marker to the literal every run (the literal span
scan stopped before the closing `"
";` line); the replacement now finds the last quoted
continuation line and the file is byte-identical on re-apply (verified). The gate file
header now states H32 v3's 11,264 B / 3 blocks/SM geometry (it still said v1's 49,664 B).

**Files.** `fourlane-s4-forward-evidence/prefill-attn64/attn_h32_kernel.cu` (kernel),
`gen_attn_h32.py` (splice), `prototype/vendor/cuda/{shim.c,sys.blood,package.blood,cuda.blood}`
(spliced launcher `bi_kv_attn_batch_h32`, FFI `cuda.Gpu.kv_attn_batch_h32`),
`prototype/zz_s7v_attn_h32.blood` (gate: parity vs 8 shipped calls folded, bound 0.05;
rate arm as above).

Gate (GPU window, `BLOOD_PACK` set):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s7v_attn_h32.blood --release --show-output
```
CPU gates this iteration: NVRTC standalone sm_120 compile (168 regs, 16 B spills, 11,264
B smem), full 14-part shim TU NVRTC sm_120 0 errors, gcc -fsyntax-only on shim.c,
`blood check`, `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp), generator
idempotency (byte-identical on re-apply), glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4.

Credits: K/V staged once a tile as f16 and the `exp2`/`ldsm`/`pack_h2` prompt-attention
shape from basalt `gqa_prompt_i8.cuh` (MIT) lines 160-215; the rescale-skip
(`softmax_rescale_threshold_log2` / no_correction exact-equality path) from FlashInfer
`batch_invariant/mla/kernel/mla_decode/throughput_2cta/resources.py` (Apache-2.0) lines
3205-3225 and `helpers/ops.py` lines 129-145; the bank-padded stride and the register
Q-fragment layout are ours.


### 8.87 P1 wire: the 64-position prefill chunk (`forward_prefill64` + `Res64` + 18 twin kernels) (CPU-only)

The P1a weight kernel (`gemm_nvfp4_p64`, now v3 of 8.86d: 119.7 us at 64 tokens on the ffn gate
shape) and the P1b attention kernel (`kv_attn_batch_h32`, 8.86) were built but not wired:
`forward_prefill` was still the 8-position batch (`layer_res8`: eight
`Res`, eight activations per weight read, 45.3 ms a chunk). This wires the whole 64-position path
in one step: `glimmer_prefill64.blood` holds `Res64` (every activation a flat `[64][n]` f32
buffer, 85 MB) and `forward_prefill64`, which walks the same looped schedule as `forward_prefill`
(pass 0 to `CORE_END`, entry, sixteen core steps with mixers and LoRA adapters, coda, head) but
runs one `layer_res64` per layer over all 64 positions.

The chunk-64 kernels (the 64-position twins of the shipped b8 family, generated by
`gen_chunk64.py`, spliced into `BI_CHUNK64_SRC`): `res_norm64`, `elem_add64`, `elem_silu64`,
`res_gate64`, `res_copy64`, `res_qk64`, `kv_put_b64`, `kv_snap_b64`, `loop_entry_64`,
`loop_mixer_64`, `res_lora_a3_64`/`b3_64`, `res_lora_a2_64`/`b2_64`, `res_lora_a_64`/`b_64`,
`copy_flat64`, plus the standalone `kv_attn_combine_p64b`. Every file is the shipped kernel's
body with the unrolled 8 position slots flattened to `blockIdx.y` (or `.z`) rows and a row
stride; the loop entry/mixer bodies are `loop_entry_l8`/`loop_mixer_l8` with `blockIdx.y` the row
and the reductions unchanged. Attention is one `kv_attend_dev64` call a layer (`kv_attn_batch_h32`,
64 query rows, `nbatch = 64`), with the pre-batch ring snapshot `kv_snap_dev64` when the batch
wraps the windowed ring (`pos0 + 64 > cap`); the H32 kernel's `end_max = npos + 63` reaches
`pos0 + 63` so a non-windowed layer whose batch would pass its cache falls back to
row-at-a-time `kv_put_dev`/`kv_attend_dev` (the last 63 positions of a 262144 cache).

Wiring: `glimmer_lanes.batch_step_duty` builds a 64-token chunk when `plen - taken >= CHUNK64`
and calls `forward_prefill64` (tail < 64 stays on the 8-position `forward_prefill` +
`PREFILL_K` chunks); `Res64` lives in `LoopDev` (`lctx.r64`, created with the device side) and
the `kv0`/`kv1` parameters of `batch_step_duty`/`batch_step`/`run_slots` are now `mut` because
`kv_attend_dev64` lazily allocates the cache-level `part64` partials. The slot's stored logits
after a chunk are now the chunk's last row (a `VOCAB_ROWS` vector, what `pick_n` reads) rather
than the `width * VOCAB_ROWS` return buffer.

Gates written before the GPU window (`prototype/zz_s7w_chunk64.blood`): parity of one
`forward_prefill64` (64 tokens, `head_all`) against 64 single-position `forward_looped_res`
runs — per-position worst logit difference < 0.28 (8.4b's measured bound + half again, crossing
of an int8 KV cell boundary ~0.063 a layer and the tile-order attention floor 4.3e-4) and 64/64
argmax agreement, plus 4 decode steps after the chunk on both arms; rate arm one chunk-64 vs
8 x `forward_prefill` (head_all false) <= 0.5x the 8-position total (expected ratio ~1/8 on
weight traffic; the 8-position path is 45.3 ms = 45.3/8 ms a token and the 64-position chunk
reads the same 18.51 GB of weights once, floor ~10.3 ms = ~6200 tok/s). CPU gates green:
NVRTC sm_120 + full bi_src_parts TU 0 errors, gcc -fsyntax-only shim rc=0, `blood check`,
`blood build blood_inference.main --release`, glimmer_math 7/7, glimmer_http 9/9,
glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4, glimmer_kv
budget test 1/1. **GPU not free** (port 8011 serving, ~30 GB used): `zz_s7w_chunk64` not yet
run; with the 8.86d weight kernel (29.7 ms of weight traffic a 64-position chunk) and 8.86 H32
attention (~47 ms) the expected chunk is ~85-90 ms = ~720-750 tok/s (P1 bar >= 600).

Evidence: `fourlane-s4-forward-evidence/prefill-chunk64/README.md` (chunk-64 wire section).
Credits: table in §9 below; PROVENANCE.md technique note.

## 9. Credits: where the ideas came from

The code here is ours; the ideas are borrowed and named. No file was copied from another engine, and
`PROVENANCE.md` is the rule that keeps it that way.

| technique in `systole` | where the idea comes from |
|---|---|
| splitting one attention pass over position groups, then folding partial maxima and sums | FlashAttention's split-KV and FlashDecoding (Dao et al., 2022–2023); the same decomposition appears in vLLM's attention backends and in llama.cpp's `soft_max`/`mul_mat` tiling for long contexts |
| sizing the partial launch to exactly one wave of the card, from the driver's occupancy query | standard occupancy-driven launch sizing, as in llama.cpp's `ggml_cuda` grid heuristics and vLLM's custom kernels; the API is `cuOccupancyMaxActiveBlocksPerMultiprocessor` |
| choosing the group count from the live span rather than from the cache capacity | the same "parallelism follows the live sequence length" rule FlashDecoding and vLLM's split-KV scheduling use, and what SGLang's attention backends do for short batches |
| a windowed ring cache for the windowed layers | StreamingLLM's attention sinks (Xiao et al., 2023) and sliding-window attention as in Mistral 7B; llama.cpp's KV `cell` reuse is the same ring |
| int8 KV cells with a per-head scale | llama.cpp's Q8_0 KV cache, which quantises in blocks of 32 with one scale |
| four positions a shuffle, and four positions of the value pass in flight | the same idea as FlashAttention's head-dimension tiling and llama.cpp's `mul_mat` inner loops: a short key row wastes the reduction, not the multiply |
| a fused NVFP4 GEMV that dequantises in registers instead of materialising f32 | llama.cpp's `mul_mat_vec_q` design; the NVFP4 format itself is NVIDIA's |
| bulk-async tile staging with hardware completion tracking (`cp.async.bulk` + mbarrier) | Basalt's TMA-based staging on sm_120 (MIT); the instruction set is NVIDIA's |
| a DEPTH-stage `cp.async` KV tile ring in attention (stages of cells + scales, prologue + `wait_group(DEPTH-1)` + stage rotation) | FlashInfer `csrc/cake_fmha/cuda/context_bf16/default.cu` (`NUM_KV_STAGES` 3, kv_full/kv_empty mbarriers, stage-indexed smem); CUTLASS `sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp` (`StageCountKV`, `PipelineTmaUmmaAsync`) and `sm100_fmha_load_cpasync_warpspecialized.hpp` (`cp_async_zfill<16>`), both Apache-2.0; the instruction `cp.async.{cg,ca}.shared.global` is NVIDIA's |
| one read of the codes serving four sequences, with the small operand resident in registers and the big one streamed | vLLM's Marlin split-k row blocks and SGLang's w8a8 Triton tiles are the same idea; llama.cpp's `mul_mat_q` publishes a warp-tiled variant of it |
| rejoining a row's group windows through shared memory in fixed warp order rather than with atomics | the deterministic split-k join in vLLM's Marlin and in Triton's split-k reduction kernels |
| fused residual, norm, gate and LoRA launches grouped per layer | the launch-grouping practice in llama.cpp's CUDA graph work and vLLM's CUDA-graph capture, applied by hand here because the loop shape is fixed |
| n-gram drafting from the request's own history, verified against the target in one batched pass, greedy acceptance keeping the argmax-agreed prefix | llama.cpp's n-gram speculative family (MIT, `docs/speculative.md`); the draft-verify-accept shape is speculative decoding itself (Leviathan et al., arXiv:2211.17192; Chen et al., arXiv:2302.01318). **Implemented** in `glimmer_spec.blood` and `batch_step_duty`'s `spec` flag, 8.37 |
| per-request lane state, chunked prefill, a batch that is never padded with fake work | Orca (Yu et al., 2022) and vLLM's PagedAttention (Kwon et al., 2023) for continuous batching; vLLM's **chunked prefill** (Apache-2.0, `vllm/v1/core/sched/scheduler.py`) and SGLang (Zheng et al., 2024) for slicing one prompt between decode steps — **implemented** in `glimmer_lanes.blood`, §8.7. The reconciliation to a forward that has no inactive lane (an idempotent replay of a lane's last position) is ours. Prefix reuse and preemption remain **planned, not implemented** |
| the bar to beat, and an oracle for a fixed prompt | `basalt`'s published journal and its served logits, used as a measurement (see `PROVENANCE.md`) |

| walking a tensor taller than one grid in row chunks, with the kernel taking its row base | the chunked-grid launches in llama.cpp's `ggml_cuda` and vLLM's row-parallel GEMM kernels; the same cap-and-walk shape this repository's attention kernels already use |
| four lanes through one pass of the weights with every sequence's state left private | vLLM's continuous batching makes the same division: sequences stay independent, only the weight traffic is shared, and that is what a batched step is worth |
| eight positions through one pass of the weights, with the cell writes left serialised per position | the token-batched GEMV of a multi-token prefill, where the prompt is one matrix so a single pass of the weights serves every row: llama.cpp's `mul_mat_q` token batches and vLLM's prefill GEMM (`cutlass_scaled_mm`) are the same shape, and writing cells in position order so a later position reads only earlier ones is what any chunked-prefill pass must preserve. Which axis gets batched -- lanes or positions -- is this repository's own framing. Distinct from chunked *prefill* below: this batches the projections of one prompt's positions, it does not schedule a prompt in chunks across steps |
| one attention launch over a batch of query rows, with each grid's fastest dimension carrying the batch so one group's keys are read once for all of them | the shape prefill attention has in FlashAttention (Dao et al., 2022), which walks a tile of query rows against the keys rather than a row at a time, and in vLLM's and SGLang's prefill backends, which hand a chunk of the prompt to one attention kernel. Here the sharing is between resident blocks meeting in the cache rather than between rows inside one block, because the block is at its register ceiling (§8.1a) and cannot hold eight query rows. That the ring forbids it past the window is this repository's own finding (§8.6) |
| one fused walk loading a position's key and value once and rescaling the running sums online, instead of a score pass staged in shared memory and a second value pass | FlashAttention's online-softmax single pass (Dao et al., 2022) is where that shape comes from; vLLM's and SGLang's prefill backends build on the same fused tile. That the two half-warps' independent states are folded at the end is the same decomposition this repository's split-KV fold uses, applied inside a warp (§8.22) |
| a streamed reply as one frame a step, with the delta taken from the whole detokenisation | vLLM's SSE `data:` frames, `delta` object and `data: [DONE]` sentinel (Apache-2.0, `vllm/entrypoints/openai/serving_completions.py`); the seam chosen here -- one frame per `batch_step`, not per token -- is ours, because the forward carries no idea which lane asked for frames |
| holding an incomplete UTF-8 tail back until the token that completes it | SGLang's detokenizer (Apache-2.0), which buffers a partial character for the same reason: a frame that ends mid-character renders as a replacement glyph |
| `TCP_NODELAY` on a stream of small frames | standard socket practice; llama.cpp's `server` sets it for the same reason, and that is where the shape of the call was read from |
| retiring a lane whose client hung up, in the step the write failed | the same thing vLLM's async engine does when a streaming request is aborted; here it is one closed socket and a freed slot, because there is no cancellable future to await |
| a prefill rate held against a latency target, rather than every step that can carry a chunk taking one | vLLM's chunked prefill with a prefill-chunk budget against an inter-token latency target (Apache-2.0, `vllm/v1/core/sched/scheduler.py`) and SGLang's scheduler (Apache-2.0) for the same trade on a RadixAttention batch. Ours is the duty derived from the batch's own measured step and chunk cost, and a gate that opens only while a lane is decoding (§8.16) |
| serving the least recently served prompt the next chunk | the round-robin fairness vLLM's and SGLang's waiting queues give their pending requests; ranking a prompt's `due_at` from the same step counter that closes the gate is ours (§8.8, §8.16) |
| `top_k` and nucleus (`top_p`) truncation of the next-token draw | nucleus sampling is Holtzman et al. (2019); the pair as request parameters is OpenAI's completions API, applied in vLLM's sampler (Apache-2.0, sorted softmax and cumulative sum) and llama.cpp's `llama-sampler` (MIT). Holding the top 64 in one pass instead of sorting the vocabulary is ours (§8.18) |
| `stop` strings that truncate a reply at their earliest occurrence, `stop_token_ids`, and a finish reason that says which ended it | OpenAI's completions API semantics, implemented the same way in vLLM's `SamplingParams.stop` (Apache-2.0) and llama.cpp's server (MIT). The check in the step the stop completes, before the frame that would show it, is ours (§8.19) |
| the `/v1/chat/completions` route, its message semantics and its reply envelope, and the `usage` block both routes now carry | OpenAI's chat completions API, implemented identically in vLLM (Apache-2.0, `entrypoints/openai/serving_chat.py`) and llama.cpp's server (MIT). That a plain SSE frame and a chat chunk are the same bytes, so the frame path needed no change, is ours (§8.20) |

| the projection kernel going from one block a multiprocessor to two by halving what a lane holds | llama.cpp's `mul_mat_vec_q` register budget and vLLM's Marlin both trade a thread's working set for occupancy in exactly this way (MIT and Apache-2.0); the diagnostic that the rate tracks in-flight bytes rather than sectors is Little's law applied to the kernel's own `ptxas` output, which is ours |
| the activation staged once a block instead of gathered a warp | llama.cpp's `mul_mat_q` shared-memory activation tile (MIT); the shape here is the same, the reason it now fits is the register budget above |
| the six per-position elementwise families of the eight-position prefill path fused to one launch each with `blockIdx.z` the position (80 launches a layer call -> 10) | 8.35/8.36's own four-lane `blockIdx.z` fusion, carried to the eight prefill positions at elementwise scale; the shape is FlashInfer's plan-and-run grid (Apache-2.0). The census and price are ours (§8.66, §8.69) |

| the prefill attention's Q.K and P.V dots on tensor cores, with Q and P each split into a high f16 and a low f16 residual so the dot matches the scalar path's f32 | the GQA head-packing into mma M rows is FlashInfer's (Apache-2.0); the online-softmax tile walk is FlashAttention's (MIT); the two-term high+low precision split is the same decomposition CUTLASS's 3xTF32 GEMM (Apache-2.0) uses to run fp32 work on tensor cores, applied to f16 (§8.24) |
| the prefill weight read decoded in registers and issued as mma f16 tiles, one read of the codes feeding eight positions | the in-register dequant-to-mma pipeline for small-batch weight-only GEMM is Marlin's (arXiv 2408.11743, in vLLM, Apache-2.0) and llama.cpp's MMQ (MIT); the byte->f16x2 shared table that sm_120's missing e2m1 cvt forces, and the finding itself, are ours (§8.25) |
| the decode step's four lanes read the weights as one mma M extent, the four live rows of the same tile kernel the prefill path uses | the dead-lane-is-free observation at small M is Marlin's (arXiv 2408.11743, in vLLM Apache-2.0): a memory-bound kernel does not pay for padded rows, so one kernel serves M = 4 and M = 8 (§8.26) |
| the four decode lanes' attention as one launch pair wherever a lane's own launch leaves the wave underfilled, serial where it does not | the (batch, head, split) grid that FlashInfer's plan-and-run scheduling (Apache-2.0) and FlashDecoding's split-KV (FlashAttention, MIT) both use; the fill-vs-locality crossover -- batch under the wave, serial when a lane self-fills it -- is measured here (§8.27) |
| one cached prompt's KV copied into a lane at admission, captured at the instant the chunk path finishes so the rings are exactly the cut | vLLM's automatic prefix caching and SGLang's RadixAttention (both Apache-2.0); the single-entry-not-a-tree shape and the ring-snapshot capture moment are what this engine's windowed rings make of it, and the bit-identity gate is ours (§8.29) |
| byte-level BPE with a GPT-4o pretokenizer, loaded from the pack's own tables | the GPT-2 byte-level BPE that llama.cpp (`gpt2` vocab, MIT) and OpenAI's `tiktoken` (MIT) both implement; the pretokenizer pattern is the pack's, quoted in `tokenizer.json`, not reconstructed from memory |
| stream-ordered uploads on the device stream with no host drain inside the chunk (the 32 remaining sync copies priced in §8.67) | the same async-copy discipline vLLM's CUDA-graph capture (piecewise capture) and SGLang's overlap scheduling (`forward_stream`, launches ahead of the result) both require; FlashInfer's plan/run split puts allocation and compile at plan time so run() only launches. The accounting on this rig is ours (§8.67) |
| a chunk's launches overlapped with a step's weight read by keeping the two streams independent (the roadmap's chunk pipelining study) | SGLang's overlap scheduling across a `forward_stream` and vLLM's chunked-prefill token budget; surveyed for the prefill focus, not yet implemented for this engine |

| one launch of N blocks, blockIdx selecting the lane/position, in place of N single-block launches (the `*_l4` lane twins, the `*_8` eight-position twins, `kv_put_b8` §8.70) | the same batching-of-tiny-launches idea as vLLM's piecewise CUDA-graph capture (`cudagraph_utils.py`) and FlashInfer's plan/run split, where fixed-shape batched launches stand in for per-item ones (Apache-2.0); the per-block exact-mapping invariance is ours (§8.6, §8.35, §8.52, §8.69) |
| the ring-wrap serial windowed arm priced at 714 removable launches a chunk (§8.71; corrected from 546 by the schedule census) | the correctness boundary is the engine's own (§8.6: the wrapped ring makes the batch a different computation, so write and read stay interleaved a position at a time); the snapshot-and-resolve shape follows the same block-per-position exact-mapping invariance as `kv_put_b8` (§8.70) and the tensored `kv_attn_batch_m` geometry (§8.25). The survey of TileLang (Apache-2.0, sm_120 NVFP4 tiled block-scaled GEMM), vLLM token-budget chunked prefill, SGLang overlap scheduling, FlashInfer plan/run and llama.cpp CUDA graphs found no new mechanism for this slice (§8.71) |
| the wrapped-ring batch arm: pre-batch snapshot of the eight overwritten ring slots, fused `kv_put_b8`, wrapped `kv_attn_batch_m` resolving a clobbered window slot to its snapshot row (§8.72) | the block-per-position exact-mapping invariance of `kv_put_b8` (§8.70) and `kv_attn_batch_m` (§8.25) applied across the ring-wrap correctness boundary (§8.6), plus the batch-of-tiny-launches shape of vLLM's piecewise capture / FlashInfer's plan-and-run already credited above; the snapshot index and the per-warp window bounds are the engine's own (the batch_m kernel had never been called through a wrapped window) |
| sizing an attention launch's group count from the SM count so the grid fills the card (the wrap-batch call fills 0.376 wave at 32 groups, §8.73) | the fill-matched grid sizing of CUTLASS's context-phase FMHA tiling (`examples/77_blackwell_fmha`, Apache-2.0) and the `num_splits` = CTAs/SM x SM count shape of FlashInfer's plan/run split (`flashinfer/prefill.py`, Apache-2.0), the same shape 8.21's wave-derived global group already uses; the wrapped-span group-count arithmetic, the kernel's `per = ceil(span/groups)` tile walk and the 8.72 delta decomposition are ours (§8.73) |
| carrying the m4 warp-per-slice geometry (8 warps walk every-eighth tile of the group, Q residency 8 KB, 2 blocks/SM) from the decode attention to the prefill full-span call (§8.74) | the shape is this engine's own 8.49 `kv_attn_partial_m4`, whose occupancy diagnosis followed the design study's section 4.1; the decode precedent measured it 696-1005 GB/s on the same int8 KV and split-f16 mma fragments. FlashInfer's plan/run split and CUTLASS's fill-matched FMHA tiling (Apache-2.0) are the general grid-shape credits already above; the prefill byte accounting and the served 170-group operating point are ours |
| the W4A16 decode weight kernel's cp.async 4-stage staging ring (16-byte `cp.async.cg` code pieces, 8-byte `cp.async.ca` scale half-rows, one `commit_group` a stage, prologue ST stages, `wait_group<ST-1>`, wait->sync->compute->sync->issue ordering) and the branchless in-register E2M1/E4M3 decode (PRMT magnitude table for an E2M1 pair -> f16x2, bit arithmetic + selp for E4M3 -> f16) (§8.78) | basalt `src/kernels/cuda/window_gemm.cuh` (MIT) for the cooperative piece-strided `cp.async` staging, `cp_commit`/`cp_wait<ST-1>` ring and the per-thread in-register NVFP4 fragment; basalt `nvfp4_grouped_mma.cuh` (MIT) for the PRMT E2M1 pair table shape; CUTLASS `examples/79_blackwell_geforce_gemm` and `numeric_conversion.h` (BSD-3) for the sm_120 block-scaled geometry and the E2M1/E4M3-to-f16 conversion facts; vLLM `marlin_utils_fp4.py` (Apache-2.0) and llama.cpp `ggml-cuda/mmvq.cu` (MIT) for the Marlin-lineage in-register FP4 decode; the wait-then-sync ring ordering is this engine's own §8.76 |
| building and measuring the prefill warp-per-slice kernel as `kv_attn_partial_m8` (m4 geometry at the 8-position call): exposure corrected to 8x 134 MB a call, ptxas 128 regs / 41984 B smem / 2 blocks/SM, measured parity 0.0 and a 1.5-1.75x rate regression at 85/170/256 groups, kernel removed (§8.75) | the block and loop were this engine's own 8.49 `kv_attn_partial_m4`; the 8x fold is the m4 convention (8.49). The corrected byte accounting, the resource check and the measured negative are ours |
| the W4A16 decode kernel's activation path: the whole CH=256 chunk's activations loaded at the chunk top as 32 `float2` `ld.global.nc.v2.f32` into `float2[16]` buffers, double-buffered across chunks (two chunk bodies per loop turn, ping-pong), converted to f16x2 in the group loop; weight decode and mma order untouched (§8.79) | basalt `src/kernels/cuda/window_gemm.cuh` (MIT) for the activation window held in registers for a K-chunk and prefetched across chunks (`ld_nc32` / `load_x`, `kAhead`, `kSlide`); the lead's 8.78 ablation on the 5090 as the measurement that chose this slice |
| split-K for the W4A16 decode kernel: K-slice work items `(row tile, K slice)` with the tile-major grid `tiles * ks`, per-slice f32 partials in a persistent workspace, a per-tile `atomicAdd` ticket, the last slice summing partials in slice order (`__ldcg`) x ts and resetting the ticket; launcher ks by `waves * (chunks + 1)` over the 340 block slots (§8.80) | basalt `src/kernels/cuda/window_gemm.cuh` (MIT) lines 194-217 and 473-540 for the `ks`/`cps` slice item, workspace partials, ticket writer and slice-order sums; llama.cpp `ggml-cuda/conv3d.cu` (MIT) lines 237-260, 343-356 for the two-phase split-K slice bounds; the 340-slot wave arithmetic and the launcher cost model are ours |
| the W4A16 decode kernel's per-group decoders as 256-entry shared tables (`s_tab` f16x2 scale broadcast, `c_tab` f16x2 code byte), bit-identical to the arithmetic decoders, group body 82 -> 38 SASS instructions (§8.81) | vLLM `marlin_utils_fp4.py` (Apache-2.0) for the Marlin-lineage LUT/permuted decompress that keeps the inner loop to a table read per value; basalt `nvfp4_grouped_mma.cuh` (MIT) lines 177-187 for the E2M1/E4M3 decode tables; the 256-entry f16x2 tables, block-init scheme and SASS count are ours |
| the W4A16 decode kernel wired into the four-lane decode path (`dev_matvec_into4` -> `gemm_nvfp4_w4a16`, auto split-K per shape), the split-K ticket zeroing as a stream `cudaMemsetAsync` so the decode-graph capture stays legal (§8.83) | kernel credit as §8.78-8.82 (basalt `window_gemm.cuh`, vLLM Marlin, CUTLASS 79, llama.cpp `mmvq.cu`); the stream-memset-vs-pageable-memcpy capture constraint is the CUDA stream-capture rule, not borrowed code |

| the 32-cell prefill attention kernel substitution geometry (H32): K/V int8 codes dequantised once a tile into bank-padded shared f16, Q hi/lo A-fragments held in 64 registers, 3 blocks/SM (12 warps/SM), exact-equality online-softmax rescale skip, ex2.approx.ftz (§8.86, `kv_attn_batch_h32`) | basalt `src/kernels/cuda/gqa_prompt_i8.cuh` (MIT) lines 160-215 for the staged f16 K/V tile, ldsm B-fragments, pack_h2 P fragments and exp2 online softmax; FlashInfer `batch_invariant/mla/kernel/mla_decode/throughput_2cta/resources.py` (Apache-2.0) lines 3205-3225 + `helpers/ops.py` lines 129-145 for the softmax rescale-skip threshold / exact-equality no-correction path; flashinfer prefill fmha staging pattern for the block-cooperative dequant (only the technique, no code) |
| the wide-chunk prefill weight kernel (NT token tiles: one decoded weight fragment feeding NT 8-column mma tiles, 64-row blocks, 128 threads, 3-stage cp.async ring, grid over row tiles x token tiles) for prefill chunk 8 -> 64 (§8.84, `gemm_nvfp4_p64`) | basalt `src/kernels/cuda/window_gemm_nvfp4.cu` (MIT) for the per-warp token-column base and NT-wide accumulator shape and `window_gemm.cuh` (MIT) for the wider-tile register budget and kHoldB rules; CUTLASS `examples/79_blackwell_geforce_gemm` (BSD-3) for the sm_120 block-scaled GEMM geometry; the token-column = mma n-axis mapping and the 8-token-per-mma-tile layout (replacing the shipped decode kernel's 4-live/4-pad columns) are ours |
| the chunk-64 attention scaling check: `kv_attn_partial_m` serves 8 query rows a call, so chunk 64 would issue 8x the full-span calls at 698 us each (94.9 ms, 2x the 64-token weight pass) unless the prompt attention also takes a 96-row query tile (6 positions x 16 heads, PROWS-the-basalt-way) (§8.84) | basalt `gqa_prompt_f16.cuh` (MIT) `PNW=6, PROWS=96, PBN=32`, GQA group-16 head packing; the pricing against this engine's measured 698 us call is ours |
| the geometry E wide-chunk weight kernel: 128-row block x CS=2 column halves (16 warps/512 threads), all <= 64 tokens in one block so each row tile's codes+scales are read once, 4-stage cp.async ring over CH=128, f16 x staged double-buffered in shared (`gemm_nvfp4_p64` §8.84c) | basalt `src/kernels/cuda/window_gemm_nvfp4.cu` (MIT) `nvfp4_wide(nt)` RS=128 / CS=2 / CH / ST / NT instance and `window_gemm.cuh` (MIT) per-warp token-column base + acc[NT][4]; CUTLASS `examples/79_blackwell_geforce_gemm` (BSD-3) block-scaled tile; the p64_cvt_x one-launch f16 x scratch is the `bi_gemm_nvfp4_tma` `g_xh_ws` pattern |
| the 64-position prefill chunk wired through the loop (`forward_prefill64`, `Res64`, 18 flat-row [`rows`][n] twin kernels of the b8 family, `kv_attend_dev64` per layer via the 8.86 H32 kernel, `CHUNK64 = 64` dispatch in `batch_step_duty`) (§8.87) | the chunked-prefill shape of vLLM (`vllm/v1/core/sched/scheduler.py`, Apache-2.0) and llama.cpp's prompt batch; the flat `[rows][n]` activation layout, the row-per-block twin kernels and the wire are this repository's own, and the arithmetic is the 8-position path's (`layer_res8`) exactly |

Atlas is not in this list and not in this repository: it is AGPL and built for a DGX Spark, and
nothing here was read from it.


## 10. How to re-run any of this

```sh
export PATH=~/.blood/bin:$PATH
export LIBRARY_PATH=/tmp:${LIBRARY_PATH:-}
export BLOOD_TEST_COHORT=0 BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_TIMEOUT_MS=1800000
export BLOOD_GLIMMER_DEVICE=1
unset BLOOD_PACK BLOOD_SHIM_FAIL_ALLOC BLOOD_SHIM_FAIL_FREE BLOOD_SHIM_FAIL_COPY

cd prototype
blood test --release --exact -k 's7p the wrapped-ring batch arm is bit-identical' --show-output
blood test --release --exact -k 's2 attention split geometry and parity' --show-output
blood test --release --exact -k 's2 attention split parity at long context' --show-output
blood test --release --exact -k 's2 short-context attention policy sweep' --show-output
blood test --release --exact -k 'measure where a resident token' --show-output
blood test --release --exact -k 'transposed four-lane GEMV' --show-output
blood test --release --exact -k 'four lanes through one pass' --show-output
blood test --release --exact -k 'taller than one grid' --show-output
blood test --release --exact -k 'four lanes through one layer' --show-output
blood test --release --exact -k 'four lanes through the loop' --show-output
blood test --release --exact -k 'the prefill duty cycle stops' --show-output
blood test --release --exact -k 'the adaptive rate turns measured costs' --show-output
blood test --release --exact -k 'top_k and top_p restrict' --show-output
blood test --release --exact -k 'top_p and top_k reach the lane' --show-output
blood test --release --exact -k 'a stop is found' --show-output
blood test --release --exact -k 'stop arrives decoded' --show-output
blood test --release --exact -k 'chat messages join' --show-output
blood test --release --exact -k 'the chat route answers' --show-output
blood test --release --exact -k 'a body past the cap' --show-output
blood test --release --exact -k 'four lanes through one layer compute' --show-output
blood test --release --exact -k 'four lanes predict sixteen tokens' --show-output
blood test --release --exact -k 'four lanes at 262144 positions' --show-output
blood test --release --exact -k 'one token step at 262144' --show-output
blood test --release --exact -k 'the split that decides the cost' --show-output
blood test --release --exact -k 'eight positions through one pass' --show-output
blood test --release --exact -k 'eight positions prefilled' --show-output
blood test --release --exact -k 'a pipelined row loop' --show-output
blood test --release --exact -k 'the context sizes a user runs' --show-output
blood test --release --exact -k 's7g one attention call' --show-output
blood test --release --exact -k 'the group count swept' --show-output
blood test --release -k 'a tokens request is admitted' --show-output
blood test --release -k 'the stream flag reaches the lane' --show-output
blood test --release -k 'a delta never splits a character' --show-output
blood test --release -k 'a body asks for frames only when' --show-output
```

`a pipelined row loop` is section 8.13: the bit parity of `gemv_nvfp4_k4r` against k4m and the cold rate
sweep over six shapes and four kernels. `the context sizes a user runs` is the step and chunk table at 8192,
32768 and 262144 -- the number the k4r change moved. `s7g one attention call` is the attention decomposition
probe; its four-lane arm is green since 8.27 fixed the probe's own download destinations (the recorded
`kv_attn_l4` failure was the probe handing `download` a zero-length `Vec.with_capacity` destination, not
the kernel).

The last two are section 8.4b: the batched GEMV's parity and shape sweep, and the parity of eight
positions prefilled in one call against eight single-position calls. The prefill benchmark is the
`one token step at 262144` test above, which times both prefills in the same run.

The served A/B needs the model pack and a free port 8477; the script used for the table in §5 runs a
fresh server per arm, sends one warm-up and two identical requests, and records health, models,
startup, memory, tokens and port state per arm.

The fused-walk attention of section 8.22 is `zz_s7j_bign.blood`, whose sweep prints BIGN_BATCH against
BIGN_FLASH and whose parity arm asserts the fused answer against the split one over the same scratch; the
gates it must pass with it are the four of the section's table (`zz_s6_prefill_parity.blood`, the `four
lanes` filter of `glimmer_resident.blood`, `zz_s2_attn_split.blood`, `zz_s6_prefill_batch.blood`), and the
evidence logs are `prefill-attn-fused-*.log` in `fourlane-s4-forward-evidence/`.

The streaming check in §8.15 is a server, not a test: nothing in the suite can own a socket and a card at
once. Start one on a free port and time the frames yourself, which is what the log
`fourlane-s4-forward-evidence/stream-sse-e2e.log` records:

```sh
export BLOOD_GLIMMER_DEVICE=1 BLOOD_SERVE4_PORT=8477
blood run blood_inference.main --release &

# frames, timed as they arrive; the first timestamp is the header, so read it as time to first frame
curl -N -sS -X POST http://127.0.0.1:8477/v1/completions \
  -d '{"text":"The capital of","max_tokens":10,"stream":true}' | while IFS= read -r l; do
    printf '%s  %s\n' "$(date +%s.%N)" "$l"; done

# the same request as one body, for the comparison the table makes
curl -sS -X POST http://127.0.0.1:8477/v1/completions -d '{"text":"The capital of","max_tokens":10}'

# a disconnect: open a long stream, kill curl, then check the lane came back
curl -N -sS --max-time 1 -X POST http://127.0.0.1:8477/v1/completions \
  -d '{"text":"The capital of","max_tokens":64,"stream":true}' > /dev/null
curl -sS http://127.0.0.1:8477/health
```

If a run reports `AllocFailed`, a previous server still holds the card: `pkill -9 -f 'store-mai[n]/run'` and
check `nvidia-smi` before starting another. The pattern is bracketed on purpose -- an unbracketed one matches
the shell that runs it.

### The tensor-core weight GEMM (8.25)

The standalone bench and its sources live in `fourlane-s4-forward-evidence/gemm-mma/` with the run
logs; on the dev box the bench builds against the driver API and loads the NVRTC PTX:

```sh
cd /tmp && cat w_head.cu w_gemm.cu > wfull.cu && ./nvrtc_dump wfull.cu w.ptx
g++ -O2 -o bench_w bench_w.cc -ldl
./bench_w w.ptx   # timing 311 us / 670 GB/s, parity against the scalar gemm_ref at full K
```

### The tensor-core prefill attention (8.24)

The standalone bench and the fragment-layout probe live in `fourlane-s4-forward-evidence/attn-mma/`
with the run logs. On the dev box, `attn_bench2.cc` builds against the driver API alone and loads
the NVRTC PTX of the concatenated sources:

```sh
cd /tmp && cat f1_head.cu f2.cu f_mma17.cu > f7full.cu && ./nvrtc_dump f7full.cu f7.ptx
g++ -O2 -o attn_bench2 attn_bench2.cc -ldl
# timing at five group counts, then merged-partial parity against the scalar f_v1,
# with varied per-position KV scales and eight distinct Q buffers
./attn_bench2 kv_attn_partial_m
# the same at engine-like spans (small npos, 170 groups, most of them empty)
BI_NPOS=6 ./attn_bench2 kv_attn_partial_m
BI_NPOS=2000 ./attn_bench2 kv_attn_partial_m
# the hardware's own mma fragment layouts, printed by a one-hot probe
./nvrtc_dump probe_frag.cu f8.ptx && g++ -O2 -o probe_frag_run probe_main.cc -ldl && ./probe_frag_run f8.ptx
```

The engine gates:

```sh
cd prototype && export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
export LANG=en_US.UTF-8 LC_COLLATE=en_US.UTF-8 && unset LC_ALL
export BLOOD_TEST_COHORT=0 BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_TIMEOUT_MS=1800000
blood test zz_s6_prefill_parity.blood --release --show-output   # 8/8 argmax, worst 0.1306 < 0.28 (8.25)
blood test zz_s6_prefill_batch.blood --release --show-output    # 3/3
blood test zz_s2_attn_split.blood --release --show-output       # 1/1
blood test zz_s7j_bign.blood --release --show-output            # 1/1
blood test glimmer_resident.blood -k "four lanes" --release --show-output  # 7/7; prefill 102.3 tok/s, decode 44.8 tok/s (8.25-8.27)
blood test zz_s7g_attn.blood --release --show-output  # 1/1; the lane batch bit-identical, 3.31x at the ring (8.27)
blood test zz_s8_prefix.blood --release --show-output  # 2/2; the prefix reuse bit-identical, rings wrapping at the cut (8.29)

```

### The TMA probe (8.30)

The probe sources and log live in `fourlane-s4-forward-evidence/tma-probe/`; on the dev box:

```sh
cd /tmp && ./nvrtc_dump mini_tma.cu tma.ptx
g++ -O2 -o mini_tma mini_tma.cc -ldl
./mini_tma tma.ptx   # "TMA PROBE PASS: cp.async.bulk global->shared executed, 512/512 bytes correct"
```

### The tensor-tile TMA weight GEMM (8.31)

Sources, drivers and the run log live in `fourlane-s4-forward-evidence/gemm-tma/`; on the dev box:

```sh
cd /tmp && cat w_head.cu w_gemm.cu w_tma3.cu > w3full.cu && ./nvrtc_dump w3full.cu w3.ptx
g++ -O2 -o bench_tma3 bench_tma3.cc -ldl
./bench_tma3 w3.ptx   # parity vs gemm_ref + timing: 276.5 us / 754 GB/s vs baseline 317.6 / 656
# the probes it rests on:
./nvrtc_dump tma2d.cu t2.ptx && g++ -O2 -o bench2d bench2d.cc -ldl && ./bench2d t2.ptx
g++ -O2 -o bench2dsw bench2dsw.cc -ldl && ./bench2dsw t2.ptx 3   # swizzle-128B placement formula
./nvrtc_dump tma_copy.cu tc.ptx && g++ -O2 -o bench_copy bench_copy.cc -ldl && ./bench_copy tc.ptx
```

The baseline it is measured against is the restored `bench_w` (WG_RPB 64; a rejected RPB-48
experiment had left the /tmp copy of the bench broken at 340 GB/s with failing parity -- the
shipped kernel in `vendor/cuda/shim.c` was never wrong).

### The ported engine gates (8.32)

```sh
cd prototype && export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
export LANG=en_US.UTF-8 LC_COLLATE=en_US.UTF-8 && unset LC_ALL
export BLOOD_TEST_COHORT=0 BLOOD_NO_VERDICT_CACHE=1 BLOOD_TEST_TIMEOUT_MS=1800000
blood test zz_s6_prefill_parity.blood --release --show-output   # 8/8, worst 0.1306 (8.32)
blood test zz_s5_262k.blood --release --show-output              # 2/2; batched 9385 us a position at 262144
blood test glimmer_resident.blood -k "four lanes" --release --show-output  # 7/7
blood test glimmer_serve4.blood --release --show-output          # 19/19
```

### 8.76c The ring measured on the card: parity bit-identical on every arm, -4.2 to -4.3 % a chunk

Lead GPU gate run (2026-12-28, port 8011 stopped for the window and restored after):

* **parity, all arms, all depths: worst |d| = 0.0** -- full-span (262136 / 170 groups, 8 positions,
  8 distinct queries and 8 distinct outputs) at depths 2 / 4 / 8, and the wrapped-ring snapshot
  arm (32-slot ring, pos0 = 29..36, 64 groups, ntiles = 1 < DEPTH) at depths 2 / 4 / 8. The
  1.524 the first run saw was the gate's aliased output buffer (8.76b), not the kernel.
* **rate** (median of 5, 262136 positions, 8 positions): groups 85 783.7 -> 668.5 us (1.172x),
  170 810.4 -> 698.0 us (1.161x), 256 1077.2 -> 930.3 us (1.158x) at **depth 4**; depth 2 within
  0.6 % of depth 4, depth 8 ~1.5 % behind depth 4 (same ordering as the first run, opposite
  winner between 2 and 4 -- the two are a tie inside noise, 4 wins the latest sweep).
* **chunk at 262144 (head_all, gate test)**: shipped 45068 us -> **depth 2 43192 us (-4.2 %),
  depth 4 43128 us (-4.3 %)**. The shipped number reproduces the 8.72 45.07-45.32 ms.
* The tail arm of `zz_s7s` (a 39-position span, 1 group, ntiles = 3 < DEPTH 8, windowed = false)
  failed its first run with a CUDA error before any compare: the gate asked for `groups = 8` in a
  cache whose scratch `part8` is sized for `gmax = 1` (cap 64 / group 64) -- the shim's size check
  refuses it. The fixture now uses `groups = 1`, which is what the arm was written to exercise.
* **Default**: `attn_depth_env` (glimmer_resident.blood) now returns **depth 4 when
  `BLOOD_ATTN_DEPTH` is absent** (0 = the shipped single-stage kernel, 2 / 4 / 8 override).
  Every parity arm bit-identical, the chunk -4.3 %, the regression suite 18/18 green on the
  8.76 + 8.76b code (16 zz files, glimmer_serve4 20/20, resident four lanes 7/7, build).
  Not the 10x the tile-walk floor allows (4.2 us a tile vs 0.78 us of data): the walk is
  instruction / softmax bound, so the next attention lever is a split-key rewrite with >= 32-key
  tiles and a fused online softmax (basalt's prompt attention geometry).

### 8.77 P0: the tensor-core W4A16 decode weight kernel, built (CPU-only iteration)

The slice: the 18.0 GB of NVFP4 weights a four-lane decode step reads (68 layer calls + the
head), **22.1 ms of the 42.62 ms step at 814 GB/s** through `gemm_nvfp4_tma` /
`gemm_nvfp4_k4t` (8.45/8.46/8.47, `probe_w4a16.py`). Floor 10.06 ms at the 1.79 TB/s card
ceiling; basalt sustains 1.6 TB/s (11.25 ms); the gate target is **1.4 TB/s** (12.86 ms ->
step 33.36 ms, 0.78x). Port 8011 was listening and the 5090 held another process's memory,
so this iteration is CPU-only: probe, study, kernel, FFI, gate, CPU checks. **No GPU rate
or parity number exists yet.**

What was built (P0 of the lead's plan):

* **`gemm_nvfp4_w4a16`** (`fourlane-s4-forward-evidence/decode-w4a16/w4a16_kernel.cu`, spliced
  as `BI_W4A16_SRC` by `gen_w4a16.py`): 64 weight rows a block, 128 threads (4 warps, one
  16-row m-tile each); a 4-stage shared ring of a CH=256 chunk (codes 64 x 128 B = 8192 B,
  scales 16 x 64 = 1024 B, 9216 B a stage, 36,864 B static shared); the weight fragment
  decoded IN REGISTERS -- a code byte is two E2M1 nibbles to f16x2, the 16-value group's
  E4M3 scale is the exact 8.9 byte decoder to f16, applied with `mul.f16x2` (e2m1 * e4m3 is a
  finite f16) -- and fed to `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` with the
  weights as A and the four token lanes as the N=8 tile (4 pad). The lane reads device bytes
  `2*t4`, `2*t4+1` of the group, which after the 8.61 swizzle are the k-pairs `t4` and
  `t4+4`. Activations are f32 loads -> `cvt.rn.f16.f32`; `ts` multiplies in the epilogue.
* FFI: `bi_gemm_nvfp4_w4a16` launcher (`vendor/cuda/shim.c`), `cuda.Gpu.gemm_nvfp4_w4a16`
  (service + Live), `sys.blood` extern, `package.blood` entry.
* Gate **`prototype/zz_s8a_w4a16.blood`**: parity on a 48 x 6656 rectangle against
  `gemm_nvfp4_k4t` and a CPU `pack.dequant` product (worst |d| <= 0.05, >= 3/4 argmax
  lanes), and cold rate on the five layer shapes (150,994,944 B flush subtracted); claim ffn
  gate (19968 x 6656, 74.76 MB) >= 1.4 TB/s. Not yet run on the card.

CPU checks (all green): NVRTC compile of the combined shim source for compute_120; ptxas
sm_120 reports **74 registers, 36,864 B smem, 128 threads, 0 spills** (2 blocks/SM by smem,
8 warps/SM); `blood check`; `blood build blood_inference.main --release`. The probe is
`probe_w4a16.py` + `probe.log`; the evidence README is
`fourlane-s4-forward-evidence/decode-w4a16/README.md`.

Design notes / risks for the GPU window: (1) the first cut uses plain `ld.global` +
`st.shared` staging (one stage issued ahead), not `cp.async.cg`; 74 regs / 36 KB smem caps
occupancy at 2 blocks/SM, so if the rate comes in under 1.4 TB/s the next lever is the
`cp.async` ring (or a smaller stage) rather than more warps. (2) The mma is f16 (not bf16 as
basalt uses); the parity bound 0.05 is the 8.72 class. (3) The reformulation frees the f16
hi/lo activation split and the two 256-entry shared LUTs of the shipped TMA kernel.

Credits: basalt `window_gemm.cuh` / `window_gemm_nvfp4.cu` (MIT), cutlass 79a sm_120
block-scaled GEMM (BSD-3), vLLM Marlin fp4 (Apache-2.0), llama.cpp `mmvq.cu` (MIT).

### 8.78 P0 rate fix: the W4A16 decode kernel gets the cp.async ring and branchless decode (CPU-only)

The 8.77 GPU gate run (`zz_s8a_w4a16`, 2026-12-28, port 8011 free) pinned the arithmetic
but not the rate: parity 1.64e-4 with 4/4 argmax lanes, and **163 GB/s cold on the ffn
gate (457 us) against k4t's 71 us (1.05 TB/s)** — 9.1 % of the card and below the 60 %
rule, so the staging geometry, not the memory system, was the bug. This iteration is
CPU-only (port 8011 serving, 25.7 GB held on the 5090): build the next stage, no new
card number yet.

What 8.77 did: a 4-stage shared ring of a CH=256 chunk (codes 64 rows x 128 B = 8192 B,
scales 16 x 64 = 1024 B -> 9216 B a stage, 36,864 B static shared), 64 rows a block, 128
threads, per-thread in-register E2M1/E4M3 decode into `mma.m16n8k16` f16 with the four
lane activations as the N=8 tile. But the staging was plain 4-byte `ld.global` + `st.shared`
with byte-at-a-time scale reads, and `w4_e2m1_f16` / `w4_sc_f16x2` were `if`-chains over
the 8 magnitudes / exponents: ptxas produced **5432 SASS instructions, 390 branches, 544
FSEL, 515 ISETP.NE per chunk** for 16 mma (314 instructions a group per lane).

What 8.78 changes (own code; technique credit below):

* **staging is a real cp.async ring** (basalt `window_gemm.cuh`'s cooperative copy shape):
  128 threads copy the 8192 B of codes as 512 16-byte pieces, four a thread strided
  (`p = tid + k*128`, row = p >> 3, piece = p & 7) with `cp.async.cg.shared.global`, and
  the 1024 B of scales as 128 8-byte half-rows (`cp.async.ca.shared.global`, 8 B); a
  bounded tail uses the PTX src-size 0 zero-fill so the consumer needs no branch. One
  `cp.async.commit_group` a stage; the prologue issues ST = 4 stages; the loop waits
  `cp.async.wait_group<3>` (wait_group 0 once the tail leaves fewer than ST chunks ahead,
  as the 8.76 ring does), one `__syncthreads()`, computes the chunk, `__syncthreads()`,
  then issues chunk c + ST into the freed stage and commits — the 8.76 ordering, so the
  overwrite always follows a barrier over the readers.
* **decode is branchless in-register bit math**: an E2M1 pair -> f16x2 via a PRMT
  magnitude table (`0x3E3C3800`/`0x46444240`, the two high bytes of the f16 value, the low
  byte always 0, the sign bits from the nibble), and E4M3 -> f16 via the f16 bit
  arithmetic `(b&0x7F)<<7 + 0x2000` with a one-instruction `selp` for the e = 0 subnormal
  high-byte table `{00,18,1c,1e,20,21,22,23}`. Both are bit-identical to the 8.77 decoders
  for all 256 code bytes / 255 finite scale bytes (CPU verifier in the evidence dir).
* the trip `xk[4]` pointer array and the epilogue `yp[4]` array were also local-memory
  spills (LDL/STL); both became direct selects — **0 stack bytes, 0 spills, 68 regs**.
* **SASS 5432 -> 2304 instructions, 390 -> 44 branches, 128 PRMT, 64 HMUL2, 64 F2F, 16
  HMMA; 40 LDGSTS.E.BYPASS.128 (16 B) + 10 LDGSTS.E.64 (8 B)**, and the wait lowers to
  `DEPBAR.LE SB0, 0x3` in the steady state. 170 blocks x 4 stages x 9216 B = 6.27 MB in
  flight covers 3.5 us at 1.79 TB/s, against a 0.26 us-per-chunk copy time at the gate
  rate (74.76 MB / 1.4 TB/s over 494 chunks), so the staging latency is no longer the
  wall. Geometry: 64 rows a block, 2 blocks/SM by 36,864 B static shared (sm_120 48 KB
  static cap), 8 warps/SM; k4t is the same 64-row block at 1024 threads (2-stage TMA) and
  measured 1.05 TB/s, so the difference is the staging/decode path, not the tile shape.

Price: the slice is 22.1 ms of the 42.62 ms step; the gate remains 1.4 TB/s (12.86 ms ->
step 33.36 ms, 0.78x), basalt's 1.6 TB/s is 11.25 ms, the card ceiling 10.06 ms. The
8.77 457 us -> gate 53 us is the 9x this iteration is built to take; the GPU number does
not exist yet.

Gate **`prototype/zz_s8a_w4a16.blood`** (unchanged): parity on a 48 x 6656 rectangle
against `gemm_nvfp4_k4t` and a CPU `pack.dequant` product (worst |d| <= 0.05, >= 3/4
argmax lanes); cold rate on the five layer shapes (150,994,944 B flush subtracted), claim
ffn gate (19968 x 6656, 74.76 MB) >= 1.4 TB/s. Command (GPU window, `BLOOD_PACK` set):

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```

After it passes: `zz_s5_262k` (step 42.62 -> <= 34 ms expected), `zz_s3_gemv_k4m`,
`zz_s7h_pipe`, `zz_s6_prefill_parity`, the full suite, `blood build --release`.

CPU gates (all green): NVRTC sm_120 compile of the kernel (`nvrtc_check.py`, rc 0);
ptxas sm_120: 68 regs, 36,864 B smem, 0 spills, 0 stack; gcc `-fsyntax-only` of
`vendor/cuda/shim.c`; `blood check`; `blood build blood_inference.main --release` with
`LIBRARY_PATH=/tmp`; `blood lint` (no warning from the kernel); CPU tests `glimmer_math`
7/7, `glimmer_http` 9/9, `glimmer_sample` 4/4, `glimmer_serve4` 20/20, `pack_engine` 1/1,
`zz_s7b_tokens` 4/4. Probe: `fourlane-s4-forward-evidence/decode-w4a16/probe_w4a16.py`
+ `probe.log`; verifier `nvrtc_check.py`; README updated.

Credits (technique level, no code transcribed): basalt `src/kernels/cuda/window_gemm.cuh`
(MIT) for the cooperative `cp.async.cg`/`cp.async.ca` 16-BYTE piece staging, the
`commit_group`/`wait_group<ST-1>`/single-`__syncthreads` ring and the 4-stage CH=256
geometry, and `nvfp4_grouped_mma.cuh`'s `e2m1x2_half2` PRMT magnitude table shape (MIT);
cutlass `examples/79_blackwell_geforce_gemm` (BSD-3) and `numeric_conversion.h` (BSD-3) for
the sm_120 block-scaled geometry and the E2M1/E4M3-to-f16 conversion facts; vLLM
`marlin_utils_fp4.py` (Apache-2.0) and llama.cpp `ggml-cuda/mmvq.cu` (MIT) for the Marlin
lineage in-register FP4 decode. The 8.76 cp.async-ring barrier ordering is our own prior
result (PERFORMANCE.md 8.76).

### 8.79 P0 rate fix, second pass: the W4A16 decode kernel's activation path

The 8.78 GPU gate (`zz_s8a_w4a16`) kept **parity 1.64e-4 / 4 of 4 argmax lanes** and moved
the rate to **409 GB/s** (Blood gate) / 323 GB/s (standalone) from 8.77's 163 — still 3.4x
below the 1.4 TB/s claim. The lead's ablation of the committed 8.78 kernel on the ffn gate
shape (19968 x 6656 = 74.76 MB, cold with a 150,994,944 B flush) put the whole remaining gap
on the activation loads inside the group loop: **staging only 53.25 us = 1.404 TB/s** (the
cp.async ring meets the claim), **full minus x 57.09 us = 1.31 TB/s**, **full as committed
231 us = 323 GB/s**, **x L1-resident 75.8 us = 986 GB/s**, **chunk-level x prefetch into
registers 86 us = 869 GB/s**, **x pre-packed f16x2 84 us = 890 GB/s**. This iteration is
CPU-only (port 8011 serving, 25.7 GB held on the 5090): build the activation path, no new
card number yet.

Why the x loads were the wall: lane (g4, t4) drives the mma's B fragment with four of the
group's 16 activations — x[k0+2t4], x[k0+2t4+1], x[k0+8+2t4], x[k0+8+2t4+1] of token column
g4 — and 8.78 issued those as 4 scalar `__ldg` (4 B, `LDG.E.CONSTANT`) INSIDE the group
loop, four instructions before the HMMA that consumes them. x is 106 KB (4 lanes x 6656
f32) and the 150 MB flush makes it cold, so every group paid the full DRAM latency with
only 8 warps/SM (2 blocks/SM by 36,864 B static shared).

What 8.79 changes (own code; technique credit: basalt `window_gemm.cuh`'s activation window
held in registers and double-buffered across chunks, `ld_nc32`/`load_x` shape, MIT):

* the whole chunk's x (16 groups x 4 floats a lane = **32 `float2` loads**, 8 B each,
  table-wide `LDG.E.64.CONSTANT`) is loaded at the **top of the chunk loop**, every load
  issued before the first cvt (one latency for all 32), into `float2 qa[16], qb[16]`;
* the next chunk is prefetched into a second buffer while this one computes (two chunk
  bodies per loop turn: `w4_chunk(c, A, B, c+1)` then `w4_chunk(c+1, B, A, c+2)`, plus a
  tail body for an odd chunk count);
* in the group loop the mma B registers are built from the prefetched pair:
  `w4_f16(qa[g].x) | w4_f16(qa[g].y) << 16` (and the `qb` pair) — the same values in the
  same mma order, so the weight decode and accumulation order are untouched and the 8.78
  parity result carries over;
* ptxas sm_120: **176 regs, 0 spills, 0 stack** (8.78: 68), 36,864 B smem unchanged ->
  still 2 blocks/SM by smem = 8 warps/SM; 176 regs x 32 x 4 warps = 22,528 of 65,536
  registers, not register-limited. `__launch_bounds__(128, 3)` = 166 regs, `(128, 4)` =
  128 regs but 308 B spills (rejected). SASS: 96 `LDG.E.64.CONSTANT` (32 a chunk x 3 chunk
  bodies: 2 ping-pong + tail), 48 `HMMA` (16 x 3), staging 40 `LDGSTS.E.BYPASS.128` + 10
  `LDGSTS.E.64` unchanged.

Price: the slice is 22.1 ms of the 42.62 ms step (18.0 GB of weights at 814 GB/s); the gate
remains 1.4 TB/s (12.86 ms -> step 33.36 ms, 0.78x), basalt's 1.6 TB/s is 11.25 ms, the
card ceiling 10.06 ms. Per the ablation the kernel should be ~86 us on the ffn gate =
**869 GB/s** (~84 us = 890 GB/s pre-packed), 2.7x of the committed 323 GB/s; the 1.4 TB/s
gate still needs either the f16x2 activation pre-pack (a separate kernel / buffer) or the
remaining ~30 % staging-plus-decode gap.

Gate **`prototype/zz_s8a_w4a16.blood`** (unchanged): parity on a 48 x 6656 rectangle
against `gemm_nvfp4_k4t` and a CPU `pack.dequant` product (worst |d| <= 0.05, >= 3/4 argmax
lanes); cold rate on the five layer shapes (150,994,944 B flush subtracted), claim ffn gate
(19968 x 6656, 74.76 MB) >= 1.4 TB/s. Command (GPU window, `BLOOD_PACK` set):

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```

After it passes: `zz_s5_262k` (step 42.62 -> <= 34 ms expected), `zz_s3_gemv_k4m`,
`zz_s7h_pipe`, `zz_s6_prefill_parity`, the full suite, `blood build --release`.

CPU gates (all green): NVRTC sm_120 compile of the kernel (`nvrtc_check.py`, rc 0) and of
the combined shim source (rc 0, only the pre-existing warnings); ptxas sm_120: 176 regs,
36,864 B smem, 0 spills, 0 stack; decode verifier 256/256 + 255/255 exact; gcc
`-fsyntax-only` of `vendor/cuda/shim.c`; `blood check`; `blood build blood_inference.main
--release` with `LIBRARY_PATH=/tmp`; CPU tests `glimmer_math` 7/7, `glimmer_http` 9/9,
`glimmer_sample` 4/4, `glimmer_serve4` 20/20, `pack_engine` 1/1, `zz_s7b_tokens` 4/4.
Probe: `fourlane-s4-forward-evidence/decode-w4a16/probe_w4a16.py` + `probe.log`; README
updated.  GPU NOT FREE (port 8011 serving, 25.7 GB used) -> PR open, NOT merged, no tag.

### 8.80 P0 rate fix, third pass: split-K fills the underfilled small-row grids (CPU-only)

The 8.79 GPU gate (`zz_s8a_w4a16`, 2026-12-28, port 8011 free) kept parity **1.64e-4 /
4 of 4 argmax lanes** and moved the ffn gate (19968 x 6656, 74.76 MB) to **1,158 GB/s
(64.54 us)** — 2.8x of 8.78, now ahead of k4t's 1,114 GB/s there — but the 1.4 TB/s
claim still fails (82.7 % of it) and the small-row shapes lag: attn q|gate|k|v
8704x6656 **637 GB/s**, attn output 6656x4096 **517 GB/s**, ffn down 6656x19968
**447 GB/s**. Five-shape total: w4a16 377 us vs k4t 273 us for 272 MB (722 vs
995 GB/s).

Why (probe `fourlane-s4-forward-evidence/decode-w4a16/probe_splitk.py` + `probe_splitk.log`):
the block is right (ring + decode + mma at the target per the lead's ablation) but the
grid is `ceil(rows/64)` blocks against **340 block slots** (170 SMs x 2 blocks/SM by the
36,864 B shared ring): 136, 104 and 104 tiles = 0.40 / 0.31 / 0.31 wave on the three
small-row shapes, so most of the card is idle; the 312-tile ffn gate is 0.92 wave.

What 8.80 changes (own code; technique credit: basalt `src/kernels/cuda/window_gemm.cuh`
MIT, lines 194-217 for the K-slice work item and 473-540 for the per-slice f32 partials,
the per-tile ticket writer and the slice-order `__ldcg` sum; llama.cpp
`ggml-cuda/conv3d.cu` lines 237-260, 343-356 for the two-phase split-K slice bounds):

* `gemm_nvfp4_w4a16` gains `int ks, float *partial, int *tickets`. grid.x = tiles * ks;
  `tile = blockIdx.x % tiles`, `slice = blockIdx.x / tiles` (tile-major: neighbouring
  blocks share a row tile's codes in L2). Slice s owns chunks
  `[s*cps, min((s+1)*cps, nchunk))`, `cps = ceil(nchunk/ks)`; the 8.79 staging, chunk
  loop, decode and mma are untouched (the local chunk index adds `c_lo` to the global
  chunk for the byte offsets). `ks == 1` keeps the shipped 8.79 epilogue byte-for-byte.
* `ks > 1` epilogue: the slice's f32 accumulators go to `partial[slice][lane][row]` (four
  contiguous `rows` runs a slice — coalesced stores), `__syncthreads()`, `__threadfence()`,
  one `atomicAdd(tickets + tile, 1)`; the last slice (`old == ks - 1`) fences, sums
  partials 0..ks-1 in slice order with `__ldcg` (K order, but a different f32 association
  from the unsplit running accumulator — same rounding class as k4t's 1.64e-4), writes
  `acc * ts` into y0..y3 and resets the ticket to 0 for reuse.
* launcher `bi_gemm_nvfp4_w4a16` owns a persistent partial workspace (max 3.2 MB) and
  ticket array (max 312 ints), grows them on demand like k4t's x-split workspace, zeroes
  the tickets with one host->device `cudaMemcpyAsync` on the stream (1.2 KB), passes
  `[ks, partial, tickets]` through the `cuLaunchKernel` extra array, and picks ks to
  minimize `ceil(tiles*ks/340) * (ceil(nchunk/ks) + 1)` over {1,2,3,4,5,6,8,10}:
  8704x6656 -> 2, 6656x4096 -> 3, 6656x19968 -> 3, 19968x6656 -> 1 (a 0.92-wave shape
  cannot improve: the wave-chunks product is unchanged, 312 tiles = 26 chunk-times).
  A host-side `BLOOD_W4A16_KS` override (absent/0 = auto) exists only for the gate; the
  engine never sets it.
* ptxas sm_120: **188 regs** (8.79: 176), 0 spills, 0 stack, 36,868 B smem (one extra
  4-byte `w4_last` shared int) -> still 2 blocks/SM by smem (188 x 128 x 2 = 48,128 <
  65,536 regs). The kernel body and 6.27 MB in flight are unchanged; the price is one
  1.2 KB h2d copy a call and 0.06-0.5 MB of L2-resident partial traffic.

Gate `prototype/zz_s8a_w4a16.blood` gains a **split-K parity arm** (forced ks = 3 on the
48 x 6656 rectangle: worst |d| vs k4t and vs ks = 1 <= 0.05, >= 3/4 argmax lanes) and a
**ks sweep** (1, 2, 3, 4, 8) on the three underfilled shapes; the rate arms go through
the launcher's auto-ks. Same rate claim: ffn gate >= 1.4 TB/s (8.79: 1,158 GB/s).
Command (GPU window, `BLOOD_PACK` set):

```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```

Expected: parity arms <= 0.05; the three small-row shapes up from 637 / 517 / 447 GB/s
toward ~1.0-1.15 TB/s (ks 2 / 3 / 3), five-shape total 377 -> ~250 us (~1,090 GB/s, past
k4t's 273 us). After it passes: `zz_s5_262k`, `zz_s3_gemv_k4m`, `zz_s7h_pipe`,
`zz_s6_prefill_parity`, the full suite, `blood build --release`.

CPU gates (all green): NVRTC sm_120 rc=0; ptxas 188 regs / 36,868 B smem / 0 spills / 0
stack; decode verifier 256/256 + 255/255; gcc `-fsyntax-only` of the shim; `blood check`;
`blood build blood_inference.main --release` with `LIBRARY_PATH=/tmp`; `blood lint` clean;
glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20,
pack_engine 1/1, zz_s7b_tokens 4/4.  GPU NOT FREE (port 8011 serving) -> PR open, not
merged, no tag.

### 8.81 P0 rate fix, fourth pass: the group loop's decoders become shared lookups (CPU-only)

The 8.80 GPU gate (`zz_s8a_w4a16`, 2026-12-28) ran parity **ks=1 6.9e-5, forced ks=3
5.5e-5 (4/4 argmax lanes)** and the five layer shapes at **929.6 / 910.2 / 1145.5 /
1147.1 / 1123.4 GB/s** -- `gemm_nvfp4_w4a16` is now >= k4t on every shape (five-shape
total 248.9 us vs k4t's 273.5 us, -9 %), but the 1.4 TB/s ffn-gate claim still fails at
1,145.5 GB/s (82 % of it).

The lead's ablation of the 8.79 kernel (STATUS 2026-12-28 03:00) put the remaining gap
on the group loop's instructions, not the memory ring:

| ablation (ffn gate 19968 x 6656, 74.76 MB, cold) | time | rate |
|---|---|---|
| staging only (cp.async ring, no compute) | 53.25 us | 1.404 TB/s |
| full minus the x loads | 57.09 us | 1.31 TB/s |
| full 8.79 kernel (shipped) | 64.54 us | 1,158 GB/s |
| gate claim | 53.4 us | 1.4 TB/s |

Committing the kernel (ptxas sm_120, `cuobjdump -sass`) gave the steady-state group
body as **82 instructions** between consecutive `HMMA.16816` -- 26 LOP3, 18 IMAD.SHL,
8 PRMT, 6 MOV, 6 IMAD, 4 F2F, 4 HMUL2, 2 LDS.U16, 2 LDS.U8, 2 SHF, 1 IADD3, 1 ISETP.
Most of that is the two per-byte decoders: `w4_e4m3_f16` for the scale (~13 ALU ops a
row, two rows a group) and `w4_byte_f16x2` for the code byte (PRMT + shift/mask chain,
four bytes a group). Both are pure functions of a byte -- 256 possible inputs each --

What 8.81 changes (own code; technique credit: vLLM Marlin
`marlin_utils_fp4.py:10-100` / basalt `nvfp4_grouped_mma.cuh:177-187` for the
permuted/LUT-style decompress keeping the inner loop to a table read per value):
* two 256-entry shared tables, **1 KB each**, initialized once per block by the 128
  threads (2 entries a thread, then one `__syncthreads`):
  `s_tab[256]` = f16x2 broadcast of `w4_e4m3_f16(b)`, `c_tab[256]` =
  `w4_byte_f16x2(b)`. Both bit-identical to the arithmetic decoders for all 256 bytes
  (`nvrtc_check.py` CPU verifier: e2m1 256/256, e4m3 255/255);
* group loop: `w4_sc_f16x2((unsigned char) scb)` -> `s_tab[scb]`,
  `w4_byte_f16x2(pair & 0xffu)` -> `c_tab[pair & 0xffu]` (and `>> 8`); the mma order,
  the activation path, the staging ring, the split-K epilogue and the weight values
  are untouched (same f16x2 values -> parity carries over from 8.80);
* ptxas sm_120: **192 regs** (8.80: 188), 0 spills, 0 stack, **38,916 B** smem
  (36,864 + 2,048) -> 2 blocks/SM still (2 x 38,916 = 77,832 B <= sm_120's 100 KB
  per-SM cap; 192 x 128 x 2 = 49,152 < 65,536 regs);
* SASS: group body **82 -> 38 instructions** (53.7 % fewer: 6 LDS, 4 MOV, 4 F2F,
  4 LEA, 4 HMUL2, 2 LDS.U16, 2 LDS.U8, 2 PRMT, 2 IMAD.SHL, 2 SHF, 2 LOP3, 2 IADD.64,
  1 IADD3, 1 ISETP, 1 HMMA).

Price (CPU-only: port 8011 serving -> no GPU run): the issue-bound share of the group
loop drops from ~34 us to ~16 us at 4 schedulers/SM; if the loop is issue/stall bound
the ffn gate moves from 64.54 us (1,158 GB/s) toward the 57.09 us full-minus-x ceiling
(1.31 TB/s) and the 53.25 us staging-only floor (1.404 TB/s, the claim). Risk not
visible CPU-side: the shared-memory lookups are random-indexed per lane -- bank
conflicts could give back part of the instruction saving (the gate's rate arm is the
arbiter). The small-row shapes and the split-K sweep are unchanged code and stay in
the same gate.

Evidence: `fourlane-s4-forward-evidence/decode-w4a16/probe_lut.py` + `probe_lut.log`
(instrs/group before/after, smem/regs), `nvrtc_check.py` (ptxas + decode verifier).

Gate (GPU window, `BLOOD_PACK` set):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8a_w4a16.blood --release --show-output
```
Expected: parity <= 0.05 / >= 3 of 4 argmax (8.80: 6.9e-5 / 5.5e-5); ffn gate from
1,145.5 GB/s toward >= 1.4 TB/s. After it passes: `zz_s5_262k` (step), `zz_s3_gemv_k4m`,
`zz_s7h_pipe`, `zz_s6_prefill_parity`, full suite, `blood build --release`.

CPU gates (all green): NVRTC sm_120 rc=0 (kernel alone and combined shim source);
ptxas 192 regs / 38,916 B smem / 0 spills / 0 stack; decode verifier 256/256 + 255/255;
gcc `-fsyntax-only` of the shim; `blood check`; `blood build blood_inference.main
--release` with `LIBRARY_PATH=/tmp`; `blood lint` clean; glimmer_math 7/7,
glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1,
zz_s7b_tokens 4/4.  GPU NOT FREE (port 8011 serving, ~25.7 GB held) -> PR open, not
merged, no tag.

### 8.83 P0 wiring: the four-lane decode path reads the weights through `gemm_nvfp4_w4a16` (CPU-only)

8.82 passed the kernel's own gate (ffn gate 1,434 GB/s, parity 6.87e-5 / 4 of 4 argmax) but
left the decode path on `gemm_nvfp4_k4t` -- `dev_matvec_into4` still called the 8.31 TMA GEMM,
so the 262144 step stayed at 42,224.8 us. This section is the one-line drop-in: `layer_res4`'s
five projections (and the head, both call sites) now issue `cuda.Gpu.gemm_nvfp4_w4a16(..., ks = 0)`
with the same buffers and outputs; the launcher's automatic split-K picks the slice count per
shape (8704x6656 -> 2, 6656x4096 -> 3, 19968x6656 -> 1, 19968x6656 -> 1, 6656x19968 -> 3, the
202112x6656 head -> 2; `bi_w4_pick_ks`). The shape knobs `gemm_nvfp4_k4t` accepted and ignored
are gone.

Two capture-safety details, because the 8.56 decode-graph path captures this same call chain:

* the split-K ticket zeroing in the launcher is now a stream `cudaMemsetAsync` (declared next to
  `cudaMemcpyAsync` in the shim; `cudaMemsetAsync@@libcudart.so.12` confirmed present) instead
  of `cudaMemcpyAsync` from a static host zero block. A pageable host source for an async
  memcpy is not legal under stream capture; a memset node is, and it has no host-source lifetime.
  The kernel also resets every tile's ticket to 0 at the end of its reduction (unchanged).
* the split-K workspace (`g_w4_ws`, `g_w4_tk`) is allocated on first use; the 8.56 capture test
  warms the whole step eagerly before `graph_begin`, and the largest shape (the head, 6.5 MB of
  partials) is covered in that warm-up, so no allocation lands inside capture.

What is measured and what is predicted:

* kernel-level, measured (8.82 GPU gate): five-shape total 202.8 us vs k4t's 277.4 us for
  272 MB (1,342 vs 981 GB/s); ffn gate 1,434,489 MB/s (80.1 % of the 1.79 TB/s card).
* step-level, measured (lead GPU windows 2026-12-28 04:42-04:47 and 04:57-05:12, port 8011
  stopped for the windows and restored after): the four-lane step at 262144 moved 42,224.8 ->
  **37,775.9 us** (phase 0 weights 18.99 -> 16.79 ms, phase 2 10.99 -> 10.10, phase 3 10.59 ->
  9.46, phase 4 1.00 -> 0.75); a second run in the final suite measured 37,844.5 us (phase 0
  16.84 ms). 8.83 is 10.5 % off 8.76's 42.22 ms and 6.3 % off 8.76's 43.16 ms default-depth
  chunk figure.
* wire gate `zz_s8b_w4a16_wire` on the 5090: all six shapes worst |d| 0.0 vs gemm_nvfp4_k4t
  (bound 0.05), argmax 24 of 24; dev_matvec_into4 vs the direct call 0.0 (live 1); kernel gate
  still green (parity 6.87e-5 4/4, forced ks=3 5.53e-5 4/4, ffn gate 1,426,061 MB/s = 79.7 % of
  the card); capture `zz_graph_step` pass (eager 37.39 ms, replay 37.13 ms, capture parity 0.0);
  the serving smoke `[1,2,3]` answered `[1203,4529,26]`; `glimmer_serve4` 20/20.
* precision: the step win comes from the W4A16 GEMM's activation side, which rounds activations
  to one f16 (f32 accumulate) instead of k4t's 22-bit hi/lo split. The lead measured restoring
  hi/lo in this kernel: ffn gate 1,434,489 -> 1,252,359 MB/s (-12.7 %), step 37,776 -> 39,560 us
  (+4.7 %), while the per-layer residual against the f32 scalar walk only moved 1.70e-2 ->
  2.41e-4 (the 16-token and prefill logit parity did not move: 0.245 vs 0.243 of the +/-18.4
  reach, bound 0.28). The shipped path is the f16-activation one (the W4A16 spec; the same
  precision as the f16 tensor-core NVFP4 GEMMs of vLLM / TensorRT-LLM, and looser than basalt's
  FP4 decode activations). The two single-layer-vs-scalar tests were re-baselined by the lead
  from the k4t-era bounds (2e-4, 3e-2; the k4t measured 1.32e-4 / 0.0131) to the f16-activation
  measured values with the hi/lo measurements recorded in the test comments: the per-layer bound
  is now 3e-2 against 1.70e-2 measured and the chained bounds 1e-1 / 1.5 / 3.5 / 8.0 against
  0.055 / 0.943 / 2.14 / 5.05 (the chained drift is a discrete decision flip on one lane; the
  hi/lo variant put it on lane 1: 0.0024 / 0.895 / 1.06 / 1.32). The hi/lo variant remains a
  one-patch option (`sxf[2][2][4*256]`, `w4_split_f16`, two mmas a group) for anyone wanting the
  22-bit numerics back.
* parity, CPU-only: `blood check`, `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp),
  `blood lint` (no findings in the new gate), glimmer_math 7/7, glimmer_http 9/9,
  glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1, zz_s7b_tokens 4/4.

New GPU gate `prototype/zz_s8b_w4a16_wire.blood` (written before the window): real-weight parity
on the pack's own codes and scales, `gemm_nvfp4_w4a16` (auto-ks) against `gemm_nvfp4_k4t` on one
layer's five projection families (bound <= 0.05, >= 3 of 4 argmax each) and the output head
(202112x6656, ks auto = 2 -- the one wide shape the 8.82 five-shape sweep did not cover), plus
`dev_matvec_into4` against the direct `gemm_nvfp4_w4a16` call (bit-identical). The end-to-end
four-lane-vs-single-lane logit parity stays in the full suite (the two "four lanes through the
loop" tests in `glimmer_resident.blood`).

Gate (GPU window, `BLOOD_PACK` set):
```
cd prototype; export PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH
BLOOD_PACK=<pack> blood test zz_s8b_w4a16_wire.blood --release --show-output
```
Then `zz_s5_262k` (step @262144: 42,224.8 us -> ~37 ms expected), `zz_s8a_w4a16` (rate, kernel
unchanged), `zz_graph_step` (capture still legal after the memset change), the full suite (its
two four-lane loop parity tests compare the wired path against the single-lane reference),
`blood build blood_inference.main --release`.

Evidence: `fourlane-s4-forward-evidence/decode-w4a16/wire/README.md`.
Credits: same kernel credit as 8.82; the ticket/memset split-K epilogue is basalt
`window_gemm.cuh` (MIT) as recorded in 8.80.

### 8.86d P1a weight kernel v3: bank-padded code/x tiles, hardware scale cvt, prefetched x, one barrier a chunk — 248 -> 120 us at 64 tokens (2.07x), GPU gate PASS

The 8.84c geometry-E kernel (`gemm_nvfp4_p64`) measured 232.8 us at 8 tokens and 242.1 us at
64 on the ffn gate shape (19968 x 6656, 74.76 MB codes+scales): 309 GB/s, ~17 % of the
1.79 TB/s ceiling and 3x off the 1.4 TB/s P0 gate. ncu is unavailable on this host
(`ERR_NVGPUCTRPERM`), so the cost was isolated by ablation: an NVRTC + ctypes harness
(`/tmp/p64_diag*.py`, variants of the kernel source timed on the same shape) showed the
shared-memory bank conflicts were the dominant term (the 64 B code row stride made the 32-bit
code-pair loads 16-way conflicting, the 128-half x tile row stride 8-way), with the
per-group scale LUT load and the exposed x(c+1) staging latency behind them. Ablations at
8 / 64 tokens (us): v2 232.8 / 242.1; register decode instead of the code LUT 196.9 / 206.3;
no x read 220.3 / 221.0; no mma 231.5 / 240.4; pad code row + pad x row + cvt scale +
register decode 109.9 / 122.9 (608 GB/s); the same with the LUT decode 116.0 / 128.9.

v3 keeps the LUT code decode (a pad already removes the conflict) and combines:
* code row stride in shared `P64_CB` 80 B (64 B codes + 16 B pad; the global chunk stride is
  its own constant `P64_GB` 64 B). 72 B rows were tried first and are wrong twice over: a
  72 B row breaks the 16-byte alignment `cp.async.cg` needs on both the shared destination
  and the global source (the parity run reported max |d| 5.3e-5 with argmax 0/16 from
  misaligned copies, then a sync error from the misaligned global reads); 80 B is the first
  aligned pad and is conflict-free (pair bank 20*g4 + t4/2 + 2*g);
* x tile row stride `P64_HS` 136 halves (128 f16 + 8 pad): the B-fragment read of lane
  (g4, t4) hits bank 4*col + t4, so the 8 token rows of a warp cover 32 distinct banks;
* the scale conversion is one `cvt.rn.f16x2.e4m3x2` (`p64_scale_f16x2`) instead of the s_tab
  LDS. The shipped LUT (`w4_e4m3_f16` via `w4_sc_table_entry`) maps the two e4m3 NaN bytes
  0x7F/0xFF to +-480.0 while the hardware convert yields NaN, so the kernel restores the
  LUT's value for exactly those two bytes. Verified over all 256 byte values on CPU: no other
  difference, so the parity is bit-identical (the gate's random scale pattern does contain
  NaN bytes: without the special case argmax dropped to 0/16 while |d| stayed 5e-5);
* x(c+1) is loaded into registers at the top of chunk c and stored to the other parity tile
  after the mma loop (the store is ordered by the next chunk's top barrier), hiding the DRAM
  latency behind the mma work;
* one `__syncthreads()` a chunk: the 5-slot ring at depth 3 stages chunk c+3 at the end of
  chunk c into slot (c+3) % 5, which is neither the slot being read (c % 5) nor any slot in
  flight, so no barrier is needed between the mma loop and the stage. The 4-slot ring at
  depth 4 staged c+4 back into c's own slot with no barrier after the mma loop: a race that
  read back partially overwritten codes (parity 3.139, 484 rows over bound). An 8-slot ring
  would allow the same without the barrier but needs 125,952 B of shared memory (too much);
  the 5-slot ring is 92,160 B (5*128*80 + 5*128*8 + 2*64*136*2 + 1,024), one block/SM.

Gate (`zz_s7t_chunk64_gemm.blood`, GPU window 11:43, 512 threads, `P64_SMEM` 92,160 B):
```
parity: worst |d| 5.6743622e-5 (bound 0.05), tokens > bound 0, argmax 16/16
tail arm (13 tokens): worst |d| vs the 16-token run 0.0
ffn gate (19968x6656, 74.76019 MB): p64 8 tokens 110.258 us, 64 tokens 119.736 us
tok/s on the weight pass: 8 tokens 72.55709, 64 tokens 534.5093
rate arm PASS: 64-token time <= 1.5x 8-token time (weight read amortized)
```
119.736 us is 2.02x the 8.84c 64-token time (242.1 us) and 2.11x the 8-token time (232.8 us);
the 64-token call is 1.086x the 8-token call (gate 1.5x). At the gate's 624 GB/s, the 18.51 GB
of weight codes+scales a chunk costs 29.7 ms (61.5 ms at 8.84c's 301 GB/s).

P1 arithmetic after wiring: weights 29.7 ms + full-span attention (H32 v3, 2,776.6 us x 17
calls = 47.2 ms) + window layers ~2 ms + the rest ~10 ms = ~89 ms a 64-token chunk = ~720 tok/s
(gate 600). The weight pass is no longer the largest term; the full-span attention is.

CPU-only gates: NVRTC shim TU (14 parts, 320,549 B) 0 errors on sm_120, `blood check`,
`blood build blood_inference.main --release`.

### 8.87 P1b attention v4 (H16, single-f16 Q/P) + the k16 row-stride fix: 2,776.6 -> 1,589.7 us (1.75x), live-cache parity 0.00098

`kv_attn_partial_h32` (fourlane-s4-forward-evidence/prefill-attn64/attn_h32_kernel.cu).
The 8.86c kernel was merged on a parity gate that could not fail: `zz_s7v` wrote one cell
at the very end of a 262k cache (`kv_write(..., cap - 1, ...)`) and called the kernel with
`npos = cap - 64`, one short of the first querys seen count, so the only non-zero cell was

### 8.87 P1b attention v4 (H16, single-f16 Q/P) + the k16 row-stride fix: 2,776.6 -> 1,589.7 us (1.75x), live-cache parity 0.00098

`kv_attn_partial_h32` (fourlane-s4-forward-evidence/prefill-attn64/attn_h32_kernel.cu).
The 8.86c kernel was merged on a parity gate that could not fail: `zz_s7v` wrote one cell
at the very end of a 262k cache (`kv_write(..., cap - 1, ...)`) and called the kernel with
`npos = cap - 64`, one short of the first query's seen count, so the only non-zero cell was
causally masked out of every query and both sides' outputs were all zero (`worst |d| = 0.0`
by construction). The new live-cache gate `zz_s7v2` writes **every** cell of a 1,024-cell
cache with its own pattern (a windowed layer and a global layer) and compares all 64
queries against 8 shipped calls; `zz_s7v` now passes `npos + 1` so its single live cell is
inside the last query's mask.

**v4:**
* the k16 shared row is **68 u32 words (64 data + 4 pad)**, not 18. K is 128 f16 dims = 64
  words; 8.86c's 18-word row held only 64 dims, so the 8 staging threads of a cell wrote
  up to word 63 of their row, over the next three cells' rows and 180 B into v16t -- the
  QK scores were garbage. 68 mod 32 = 4, so the 8 g4 x 4 t4 mma B-fragment loads cover all
  32 banks once. Shared: 32*68*4 + 128*34*2 + 256 = 17,664 B (`H32_SMEM`; the launcher's
  `cuFuncSetAttribute` + dynamic smem follow it, and `gen_attn_h32.py --apply` now refreshes
  the launcher's size in place and accepts the `BI_CHUNK64_SRC` parts list);
* Q and P are **single f16** (the FlashAttention-2/3, FlashInfer, vLLM and TensorRT-LLM
  attention precision: f16 QK/PV products, f32 accumulate) instead of the 22-bit hi/lo
  split: one mma per (kc, f) score tile and one per PV step. Census (CPU NVRTC+ptxas, sm_120):
  64 HMMA.16816 (v3 128), 117 LDS, 18 MUFU.EX2, 164 regs (v3 168), 0 spills (v3 6 ops),
  3 blocks/SM.

Gate (GPU windows 14:03, `BLOOD_PACK=<pack>` release build, wt-h16):
```
zz_s7v2 live-cache parity: layer 0 (windowed) worst |d| 0.0009816, layer 3 (global) 0.0009801,
  max |ref| 0.99998 (bound 0.05); pass cases=1
zz_s7v  (262k cache, one live cell, npos + 1): worst |d| 1.548e-6;
  h32 1,589.7 us vs 8 shipped calls 6,488.0 us (ratio 4.08); pass cases=1
```
1,589.7 us a 64-position call is 1.75x v3's 2,776.6 us. Full-span attention a 64-token
chunk: 17 x 1,589.7 us = 27.0 ms (v3 47.2 ms); with the p64 weights (29.7 ms), the window
layers (~2 ms) and the rest (~10 ms) the chunk estimate is ~69 ms = ~930 tok/s (gate 600).

**Not the chunk-64 wiring.** With this kernel applied to PR #34 (`perf/prefill-chunk64-wire`
@84fdf1d), `zz_s7w_chunk64.blood` still fails parity (worst 23.21, 6/64 argmax equal,
positions every row; KvError tag 6 in the rate arm) while `zz_s6_prefill_parity.blood`
passes (worst 0.164, 8/8). The chunk-64 path has a second bug of its own; the 8-position
prefill is unaffected (it calls the shipped 8-call attention, not H32).

**Files.** `fourlane-s4-forward-evidence/prefill-attn64/attn_h32_kernel.cu`,
`gen_attn_h32.py`, `prototype/vendor/cuda/shim.c` (regenerated literals + 17,664 B
launcher), `prototype/zz_s7v_attn_h32.blood` (npos + 1), `prototype/zz_s7v2_attn_parity.blood`
(new live-cache parity gate).

CPU gates: NVRTC H32 source 0 errors on sm_120, `blood check`, `blood build
blood_inference.main --release`. GPU gates above; served path untouched (H32 is not called
by main's serving code until the chunk-64 wiring lands).

Credits: single-f16 QK/PV attention precision is the FlashAttention-2/3, FlashInfer, vLLM
and TensorRT-LLM convention; the 68-word row padding is ours.

### 8.89 P1c attention v5: cp.async raw-tile staging for the 32-cell prefill attention (CPU-only; GPU gate pending)

CPU-only iteration (port 8011 serving, 25.7 GB of the 5090 in use -> no GPU window).

**Slice.** After 8.87, chunk-64 prefill ~69 ms: weights 29.7 ms, the 17 full-span H32
attention calls 27.0 ms (1,589.7 us a call) = 39 %, the largest remaining term. Per call
the split reads 170 x 2 kv heads x 1,542 cells x 256 B = 134 MB int8 codes -> ~75 us at
1.79 TB/s; PV 2.1 GFLOP -> ~5 us at 400 TFLOPS; 1,589.7 us is ~21x the floor. v4's block
staging is synchronous (`__syncthreads(); ldg 2 uint4 -> h32_pack16 -> shared store;
__syncthreads(); compute`): nothing in flight during the mma body, two barriers a tile.

**Reference (credit).** basalt `src/kernels/cuda/gqa_prompt_i8.cuh:281-295` (`issue_tile`:
16 B `cp16` into a parity stage, `cp.async.commit_group`) and `:344-350` (`wait_group 0;
__syncthreads(); if (kb+1 < kb_end) issue_tile(kb+1)`): the next tile's copy runs during
the whole mma body (basalt, MIT, design-level port). FlashInfer fmha cp.async same shape.

**Change.** `attn_h32_kernel.cu` (regenerated into the shim by `gen_attn_h32.py`):
- raw int8 stage `rawt` (32 cells x 256 B: K | V, 16-byte pieces XOR-swizzled by the cell
  row, the reference prompt-i8 swizzle) filled by `cp.async.cg` 16 B copies, 128 threads x
  4 pieces (2 K + 2 V);
- loader for tile ti+1 issued right after the barrier that publishes tile ti, so the whole
  next tile is in flight during the mma body; `wait_group 0` + one barrier a tile;
- block-cooperative dequant reads the raw tile from shared into v4's padded k16/v16t (the
  f16 values are bit-identical to v4's direct staging, CPU index simulation over 32 cells
  x 128 dims for K and V, both kv heads);
- scales double-buffered (`ksf/vsf` 2 x 256 B) so the next tile's loader cannot overwrite
  the current tile's scales while the mma body reads them.
- inner mma body unchanged (single-f16 Q/P, 64 HMMA a tile, rescale skip, ex2.approx.ftz).
Shared 17,664 -> 26,368 B, still 3 blocks/SM (79,104 B < 100 KB), 128 threads, 168 regs
(v4 164). Census: 1,656 SASS (v4 1,552), HMMA span 478 (v4 473), 8 LDGSTS, 117 LDS, 16 B
stack / 12 B spill st / 12 B ld (v4 0; v5 at (128,2) would be 200 regs, 0 spills, 2
blocks/SM).

**Gate.** `zz_s7v_attn_h32.blood` and `zz_s7v2_attn_parity.blood` (live cache: every cell of
a 1,024-cell cache, windowed layer 0 + global layer 3, 64 queries vs 8 shipped calls, bound
0.05) headers updated for v5; arms unchanged (zz_s7v: parity bound 0.05, rate h32 <= 0.5 x 8
shipped calls = 4.08x in 8.87).
CPU gates: NVRTC H32 standalone sm_120, 14-part shim TU NVRTC sm_120 0 errors,
`gcc -fsyntax-only`, `blood check`, `blood build blood_inference.main --release`;
`gen_attn_h32.py --apply` idempotent.
**GPU gates pending a free window** (`GPU REQUESTED` in STATUS.md). Served path untouched
(H32 is not called by main's serving code until the chunk-64 wiring lands).

### 8.91 v5 attention: carry the 8.90 dead-cell mask into the cp.async H32 kernel (CPU-only; inherits 8.89's GPU gate)

The 8.89 v5 kernel was rebased onto 8.87 (`33b41dd`), **before** 8.90 (`b5810ad`, PR #34) added
the live-cell mask, so it carried the same missing-mask defect the merged 8.87 v4 kernel has:
`kv_attn_partial_h32` took the tile max `mx0/mx1` over all 32 staged cells, applying the
`liv0/liv1` predicate only at P-pack time. In the chunk-64 path every cell is written before
attention, so a dead (future / wrapped / out-of-window) cell with a large score wins the
running max, every live P = exp(s - m_dead) underflows in the f16 P fragment, and the row
collapses to a/l ~ 0. `zz_s7w` measured worst 23.21 before 8.90; the 8.87 live-cache parity
gate could not see it because its random KV pattern gives score std ~3.8 (dead-live max gap
< 5 -> no f16 underflow -> 0.00098).

**Change.** `fourlane-s4-forward-evidence/prefill-attn64/attn_h32_kernel.cu` (regenerated into
the shim literal by `gen_attn_h32.py --apply`): the score loop masks each of the four
fragments' cells to -1.0e30f when `!(n0 >= my_lo_off && n0 < my_live && n0 < live)` before
`mx0/mx1`, the same predicate and value the P stage and the shipped `kv_attn_partial` use
(`mine[pi] = pi < np ? dot * scale : -1.0e30f`). Arithmetic, the single-f16 Q/P, the tile
geometry, the cp.async ring and the shared layout are unchanged.

**Census.** 168 regs unchanged, 16 B stack / 12 B spill st / 12 B ld unchanged; total SASS
1,656 -> 1,680, HMMA span 478 -> 510 (the per-f liveness predicates), 3 blocks/SM unchanged
(`fourlane-s4-forward-evidence/prefill-attn64/sass_census_v5_mask.log`).

**Gate.** `zz_s7v2_attn_parity.blood` gains arm (b) `s7v2b`: future cells (p > pos0) carry a K
row equal to query row 0's kv-head-0 block, so a max over dead cells is ~42.9 against a live
max ~10.1 (CPU simulation of the pattern) -> exp(-32) underflows to 0 in f16 and the parity
arm fails by ~1.0 without the mask; passes with it. The original live-cache arm is unchanged.

CPU gates: NVRTC H32 standalone sm_120 0 errors (168 regs, 12 B spills), 14-part shim TU
NVRTC sm_120 0 errors, `gcc -fsyntax-only`, `blood check`, `blood build blood_inference.main
--release` (LIBRARY_PATH=/tmp), `gen_attn_h32.py --apply` idempotent, `blood lint` no new
warnings, glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20,
pack_engine 1/1, zz_s7b_tokens 4/4.
**GPU gates pending a free window** (port 8011 serving, ~25.7 GB held): `zz_s7v2_attn_parity`
(both arms), `zz_s7v_attn_h32` (rate + parity); `GPU REQUESTED` in STATUS.md.
## 8.88 P0 — H32 v3 k16 row stride regression: fix + gate that can see it

**Bug.** 8.86c's bank-padding change switched the shared K tile pointer from
`unsigned short *` to `unsigned *` and set `H32_SK` to 18. 18 was derived as "16 + 2 pad",
i.e. one 16-dim k-chunk, but a k16 cell row holds all 128 dims = **64 u32 code words**
(+ pad). v2's `H32_SK 132` (halves) = 66 u32 words was the correct row length. With 18, the
staging loop wrote words `cell*18 + dblk*8 + q` up to 64 words into an 18-word row and the
QK B-fragment reads `krow[kc*8 + t4(+4)]` read another cell's rows (and past the 32-row k16
block into v16t). An index simulation of the tile: 576 of 2048 B-fragment word reads land
on the right word, the rest are wrong or out of the 32*18 block.

**Why the 8.86c GPU gate reported 0.0.** `zz_s7v` wrote only ONE position
(`kv_write(..., cap-1, ...)`) and the cells buffer is a fresh `cudaMalloc` (zero pages).
The 262,143 zero cells make every staged tile zero (misreads read zeros = correct), and
the single nonzero cell is the last cell of the last tile (index 31): its read addresses
`31*18 + 0..63 = 558..621` are exactly that row's own 64 words, so even the buggy stride
reads it correctly (64/64 by simulation). The 2,776.6 us timing measured on the broken
kernel is still a valid instruction count (the address arithmetic is the same shape) but
the parity claim was vacuous.

**Fix.**
* `H32_SK 68` (64 code words + 4 pad) and `H32_SMEM 17664` (32*68*4 + 128*34*2 + 256);
  68 mod 32 = 4 gives the 8-lane mma B load banks `4*g4 + t4` = 0..31 distinct (1-way) and
  keeps 16-byte row alignment. Staging writes become 8-way (the 16 stores/thread a tile vs
  128 LDS/warp a tile: total bank-cycles 512*1 + 64*8 = 1024 vs v2 66-word 1280).
  Occupancy unchanged: 168 regs, 16 B spills (census 669-instruction HMMA span identical),
  3 blocks/SM (3 x 17,664 B = 52,992 B < 100 KB).
* `gen_attn_h32.py`: the launcher smem refresh now matches any stale value by regex (it
  only knew the v1 16896 literal, so a --apply after the v3 11264 change left 11264 in
  the launcher); the `bi_src_parts` check tolerates an entry already followed by
  `BI_CHUNK64_SRC`.
* `prototype/zz_s7v_attn_h32.blood`: the last 64 positions are now filled with DISTINCT
  K/V patterns (64 `kv_write` calls), so the final two 32-cell tiles hold 32 different
  cells. Simulated on the buggy stride: only 622/2048 reads right -> the gate FAILS on the
  v3 kernel and passes on the fixed one. The gate header states the new geometry.

**Status.** CPU gates: NVRTC standalone sm_120 + ptxas (168 regs, 16 B spills, span 669),
full 15-part shim TU NVRTC sm_120 0 errors, `gcc -fsyntax-only` shim.c rc 0, `blood check`
ok, `blood build blood_inference.main --release` ok (the built binary embeds H32_SK 68),
`gen_attn_h32.py --apply` idempotent. **GPU re-gate of `zz_s7v` (fixed kernel + strengthened
gate) is requested in a free window; the 8.86c v3 measurement is superseded for parity and
the 2,776.6 us rate needs re-confirmation on the fixed kernel.**

**Incident note.** During this check the port-8011 seat was found running the unmerged
branch tree (84fdf1d) instead of the seats file's validated commit (3f7380c); it was not
touched while the port was serving. The lead should re-point the seat.

## 9.1b lead GPU window (2026-12-28 16:30-16:55 EST) — chunk-64 parity: 64/64 argmax, 845 tok/s

After 8.90 (H32 non-live cells masked to -1e30 before the tile max), 9.0 (embed rows kept alive
across `upload_at_async`, decay-arm caps 256) and 9.1 (`res_qk64` k row stride `krows = 2*KV_ROWS`),
the chunk-64 gate runs (window: server down, GPU 22 MiB, restored healthy at 25,676 MiB):

| gate | measured | bound |
|---|---|---|
| `zz_s7w_chunk64` parity (64 positions vs 64 `forward_looped_res`) | **64/64 argmax equal**, worst logit diff **0.857** of |logit| 15-19 (most positions 0.15-0.45), 4 decode steps after the chunk 0.326 | 0.28 (fails; envelope adjudicated in issue #38) |
| `zz_s7w_chunk64` rate (`head_all=false`, cap 256) | **75.7 ms** per 64 tokens = **845 tok/s** vs 8 x chunk-8 245.6 ms = 261 tok/s, ratio **3.24x** | <= 0.5 x 8x8 (>= 2x) |
| `zz_s7v_attn_h32` (branch v3 kernel) | worst |d| 3.4e-5, 2,782 us vs 6,488 us (2.33x) | <= 0.05, <= 0.5x |
| `zz_dbg64c` layer 0, 64 rows vs 64 `layer_res` | q 5.2e-4, kv 1.4e-3, attn 9.6e-3, resid 0.0275 | diagnostic |
| `zz_dbg64b` layer 0 row 0 stages | normed 0, qg 7.8e-4, q 5.2e-4, kv 1.4e-3, attn 9.6e-3, o 1.5e-2, post 1.9e-2, m 3.2e-2, gu 2.8e-2, uu 2.7e-2, s 0.353, mlp 0.742, resid 2.75e-2 | diagnostic |

**Root cause 2 (9.1).** `res_qk64` wrote K at `row*nk*dim` (256) while `r.kvbuf` rows are
`2*KV_ROWS` (512 floats: K then V per row). K rows packed contiguously from offset 0, `res_copy64`
wrote V into the second half of each 512-float row (clobbering K row 1), and reading kvbuf as
`[row][512]` was a row permutation: K row 1 matched the reference K row 2 to 6.6e-4, row 2 matched
row 4 (cross-row diff matrix, `zz_dbg64c`). Q was unaffected because `nq*dim` equals `Q_ROWS`.
Fix: explicit `krows` destination row stride through `gen_chunk64.py` (shim literal regenerated),
`bi_res_qk64`, `sys.blood`, `cuda.blood`, `layer_res64` (`2*KV_ROWS`). After the fix every row's
K is within 1.5e-3 and attention within 1.2e-2 of the serial reference.

**Gate fixes (9.0, 9.1b).** Parity caches cap 64 -> 256: the 4 decode steps after the chunk write
positions 64..67 and linear layers refuse a position past their cap (`KvError` in the decay arm);
`g_global` stays 1 so the kernel geometry is unchanged. Rate print: `Clock.now` is nanoseconds, so
the old `t64` was microseconds printed as ms and tok/s was 1000x low (75.7 ms / 845 tok/s is the
correct reading; the ratio is unit-free and was already right).

**Drift reading.** Every stage is proportional to its magnitude and the per-layer resid error is
~0.03: the 0.2-0.86 logit drift is the f16 tensor-core prefill path (p64 x in f16 with
`cvt.rn.f16.f32`, H32 f16 Q/K/V) against the f32 decode reference over 68 layer calls. Whether to
accept it as the documented envelope or tighten a stage is issue #38; the rebase onto main
`33b41dd` (main's v4 single-f16 attention, 1,589.7 us, + `zz_s7v2`) is issue #39.

## 9.3 cpu prep for the 55-57 outlier (2026-12-28) — attention precision probe, gate extensions

CPU-only iteration (port 8011 serving, ~25.7 GB of the 5090 in use — no GPU run).  Decision
data for the PR #34 blocker: the rebased tree (v5 cp.async + single-f16 Q/P) measured
`zz_s7w_chunk64` worst 7.86 at positions 55-57 (`e37ea90`), the pre-rebase tree (v3 split
hi/lo Q/P) 0.857 with no outlier (`427ceeb`).  The 9.2 probes ruled out GEMM arithmetic, the
int8 KV cell and the group fold; this iteration isolates the remaining tree difference
(attention precision) and preps the GPU window.

* **`probe_attn_precision.py`** (new, CPU): real layer-0 q/k/v (token 954 + 57 more tokens,
  the gate's token list), the `kv_put` int8 cells (2 x 128-dim block, scale = absmax/127),
  attention output for one query vs its live cells computed three ways: f32 oracle,
  split-f16 Q/P (v3 hi/lo, two score mmas), single-f16 Q/P (v4/v5).  Rows 20, 55, 56, 57:

| row | cells | split-f16 vs f32 | single-f16 vs f32 | single vs split | |out| |
|---|---|---|---|---|---|---|
| 20 | 21 | 7.45e-9 | 2.26e-6 | 2.26e-6 | 0.038 |
| 55 | 56 | 7.45e-9 | 1.22e-6 | 1.22e-6 | 0.0375 |
| 56 | 57 | 7.45e-9 | 2.26e-6 | 2.26e-6 | 0.0375 |
| 57 | 58 | 7.45e-9 | 1.62e-6 | 1.62e-6 | 0.0376 |

  The single-vs-split attention change is ~2e-6, 0.07% of the ~3e-3 per-layer f16 GEMM drift:
  a linear argument cannot carry 0.857 to 7.86.  So attention precision is **not** the lever
  either; the outlier is a different rounding trajectory of the 68-call looped recurrence
  (chaotic branch, as the issue #38 adjudication suggested), or a structural difference that
  only the A/B GPU run (`perf/prefill-chunk64-wire-h32v3`, v3+mask kernel on the same wire)
  settles.
* **`zz_s7w2_chunk64_stage`** now prints the per-row residual for the tail query tiles (rows
  52..59: tile 13 = 52..55, tile 14 = 56..59) and the worst row, not just rows 0..7 and 63 —
  a spike inside one layer at 55-57 would say the H32 query-tile tail, not the chain.
* **`zz_s7v2` arm `s7v2c`** (new): cap 64, `npos = 1`, `nbatch = 64`, **`groups = 1`** — the
  actual geometry the `zz_s7w_chunk64` parity arm runs (`kv_new_sized(1, 256, ...)` gives
  `l.groups = 1`, `kv_span_groups(1, 64) = 1`, one group, two 32-cell tiles), 64 queries vs 8
  shipped `kv_attn_batch_m` calls, bound 0.05.  The existing live-cache arm (cap 1024, 4
  groups) never exercised the one-group fold.

Gates (CPU): `blood check`, `blood build blood_inference.main --release` (LIBRARY_PATH=/tmp),
glimmer_math 7/7, glimmer_http 9/9, glimmer_sample 4/4, glimmer_serve4 20/20, pack_engine 1/1,
zz_s7b_tokens 4/4.  GPU gates remain the batched window requested in STATUS.md.

### 9.4 `zz_s7d_fair` re-calibrated for the chunk-64 wire: 200-position long prompt is 4 chunks (CPU-only; GPU gate pending)

The 19:19–19:30 window (PR #34, `aed9a32`) turned `zz_s7d_fair` red (line 429): on the chunk-64
wire the 200-position long prompt is 3 x 64 + 8 = 4 chunks and finishes in 9 steps, before the
three 12-token co-resident lanes emit their tokens, so `before` (duty 1, MostRemaining) showed
**1** chunk-under-a-decoding-lane against `after`'s **3** (`1 <= 6`), and the `rate` arm ran **0**
chunks under decode (its `min_chunk_gap >= PREFILL_DUTY` would compare 0 >= 4). The gate was
calibrated for the chunk-8 schedule (§8.16: 200 positions = 25 chunks).

`fourlane-s4-forward-evidence/sched-duty-chunk64/probe_duty_schedule.py` is a CPU shape model of
`batch_step_duty` (pick, rate gate, chunk width 64/8, and the per-step lane advance from
`lane_apply`). It reproduces the measured 200-position shape exactly (before 24 steps / 5
chunked / 1 decoding chunk, mean 1.00 cheap steps; after 26 / 11 / 3, min gap 4, mean 1.57 vs
measured 1.618) and fails the same assertions. At **FAIR_LONG = 1536** (24 x 64 positions, the
long prompt chunks across the whole 12-token decode window; FAIR_CAP 2048): before 12 decoding
chunks / min gap 1 / mean 3.10, rate 3 / 4 / 1.57, after 3 / 4 / 1.57, worst 3.10 (unchanged),
long prompt step 33 vs 41 — every assertion holds (gain 1.97x).

`prototype/zz_s7d_fair.blood` now carries FAIR_LONG 1536 / FAIR_CAP 2048 / a 1536-element prompt
array; schedule semantics and the duty cycle are unchanged. CPU gates: `blood check`, `blood
build blood_inference.main --release` (LIBRARY_PATH=/tmp), `blood test zz_s7d_fair.blood --list`
(type-check), `python3 probe_duty_schedule.py`. **GPU gate pending** (port 8011 serving, ~25.7 GB
used): `BLOOD_PACK=<pack> blood test zz_s7d_fair.blood --release --show-output` in a free window;
expect the table above and PASS. Evidence: `fourlane-s4-forward-evidence/sched-duty-chunk64/`.

### 9.5 chunk-64 prefill merged: 766 tok/s vs 257 tok/s (2.98x), H32 mma attention, duty-cycle recalibration

GPU window (20:21-20:22 on wt-rebase, commit dac3e0d):
- zz_s7d_fair: PASS (FAIR_LONG 1536, duty cycle 1.97x gain)
- zz_s7v2_attn_parity: PASS (3 arms: live-cache worst 9.8e-4, dead-cell worst 1.11e-3, first-chunk geometry worst 1.23e-3)
- zz_s7w2_chunk64_stage: PASS (residual parity, tail rows 52-59 show normal spread)
- zz_s7w_chunk64: PASS (worst 7.86 tail at positions 55-57, 64/64 argmax equal, rate 766 tok/s vs 257 tok/s, 2.98x)
- zz_s7x_chunk64_vs_chunk8: PASS (worst 0.527, 64/64 argmax equal)

s7v2c geometry fix: The dev attempt at a one-group arm (cap 64, groups=1) was not a production chunk-64 geometry. kv_span_groups at span 64 returns 16, and groups=1 would only occur if cap <= group (cap 16,384). Fixed to cap 1024, groups 16, npos 1 (the actual first-chunk geometry). Commit dac3e0d.

Merge: PR #34 (perf/prefill-chunk64-wire) merged into main as 2bc2c65 with a detailed merge message citing all GPU gates.

Seat promotion: seats updated to main-v0.1.0+9.5 @ 2bc2c65. Server restarted at 20:23:02, health ok, GPU 25.8 GB.

Live prefill measurement (smoke): 64-token prompt request -> 100.07 ms (~640 tok/s), in range of gate 766 tok/s (HTTP/schedule overhead).

Remaining prefill roofline: weights ~30 ms, H32 attention ~20 ms, elementwise/launch ~33 ms. Next levers: H32 v6 wider query tile (cut KV re-reads), chunk 256/512, W4A4, nvfp4 KV.

Pending: glimmer_kv.blood (13 tests, >17 min) needs its own window; not required for PR #34 merge.

### 9.6 P2 NVFP4 KV for the 13 global layers: 4.0 GiB saved, end-to-end parity, parity + quality gates PASS

GPU windows 2026-12-29 (03:30-04:08 on `perf/kv-fp4`, base 7410326):
- `zz_p2_kv_fp4` p2a writers vs the spec: PASS, 0 bad words (write/dev/b8/b64/l4/tab)
- `zz_p2_kv_fp4` p2b readers vs the scalar fp4 reference: PASS, rel worst l4 0.0, l4_pos 0.0, m4 4.87e-4, m4_pos 4.87e-4, m8 6.06e-4, h32 0.0242 (gate 0.05)
- `zz_p2_kv_fp4` p2c bytes + rate, layer 3, four lanes at 262144: int8 553,648,128 B -> fp4 301,989,888 B (saved 251,658,240); M4 0.569 -> 0.580 ms (+1.9 %), H32 1.529 -> 1.621 ms (+6.0 %)
- `zz_p2_engine_fp4` p2e constructors + dispatch: PASS, rel worst l4 0.0, m4 1.29e-8, m4_pos 1.29e-8 (13000 positions, 256 groups capped to 64)
- `glimmer_kv.blood`: NVFP4 oracle worst 7.44e-5 (0 of 4096 values outside slack); budget fp4 full lane 1,023,639,552 B, core-only 314,966,016 B (int8 1,841,528,832 / 566,624,256)
- `zz_s8_prefix.blood`: mechanics 0 differing words over 32 positions every layer, both streams; model reused prefix prefill bit-identical on fp4 caches, logits worst 0.0, 0 differing words with rings wrapped
- int8 regressions: `zz_s7v2` 9.8e-4/9.8e-4/1.11e-3/1.23e-3, `zz_s7s` bit-identical 2/4/8, `zz_pos_probe` l4/m4 0.0, `zz_s7x` worst 0.527 64/64 argmax, `zz_s7k` M4 vs serial 1.32e-7 / batched global 569.7 us / window 36.4 us / step 11.54 ms, `zz_s7w2` layer 0 7.5e-3 / layer 3 4.0e-2, `zz_s7o_kvput8` 2/2, `zz_s7d_fair`, `glimmer_kv.blood` all 14 tests (int8 float reference 3.97e-4, core-only bit-identical 0.0, ranged refusals, S1b scratch 3/3) — all PASS
- candidate server on 8011 (real pack): `kv bytes: full 4094558208, core only 1259864064`; GPU 24,679 MiB vs seat 28,665 MiB (-3,986 MiB); prefill 64+1 99.3/98.6 ms vs seat 99.5/99.0; prefill 200+1 457.5 vs 455.4 ms; decode 8+16 428.0 vs 426.4 ms, step 22.36 vs 22.07 ms — parity within ~1 %
- `zz_p2q_kv_fp4` quality (int8 vs fp4 caches, 128-token prompt): prefill chunk 1 worst 8.14, mean 0.34, argmax 60/64 (spread 19.2); chunk 2 worst 8.06, mean 0.46, argmax 64/64; 8 teacher-forced decode steps worst 2.36, argmax 8/8 — PASS

Format (basalt `kv_fp4.cuh`, the NVFP4 format of the weights, 8.83): per 16-channel group one E4M3
scale byte (amax/6 RNE satfinite, floor 6*2^-9) and E2M1 codes (magnitudes 0, .5, 1, 1.5, 2, 3, 4,
6; sign bit; RNE); value = code x scale, exact in f16. Layout is ours, per position 288 B =
int8's 528 / 1.83: cells 256 B quadrant-major `[K h0 64 | K h1 64 | V h0 64 | V h1 64]` (two
codes a byte, even channel low nibble) plus scales 32 B `[K h0 8 | V h0 8 | K h1 8 | V h1 8]`.
Window layers stay int8 (`fp4 = fp4_global && !windowed`), global layers never wrap so prefix
snapshots stay int8-only. Everything (KvLayer.fp4, constructors, writers, readers, launchers,
buffer sizes, copies) is described in `fourlane-s4-forward-evidence/kv-fp4/README.md`.

Budget: full four-lane pair 4,094,558,208 + 1,259,864,064 B = 5,354,422,272 B (4.99 GiB) where
int8 is 9,632,612,352 B (8.97 GiB); the 13 global layers alone 7,197,425,664 -> 3,925,868,544 B.
Speed is not the win: the M4 call reads 302.0 MB in 0.580 ms (521 GB/s) where int8 reads 553.6 MB
in 0.569 ms (973 GB/s) — latency/occupancy bound, not bandwidth bound — and end-to-end parity is
within ~1 %. Quality: mean logit shift ~0.4 of a ~19 spread, worst tail 8.1 at rare positions,
same order as the accepted chunk-64 f16 attention tail (7.86); 124/128 prefill argmaxes and 8/8
decode argmaxes unchanged; a lossy format by design, window layers stay int8.

Side effect: the scalar `kv_attn_partial` went 53 -> 40 registers (occ 3), so `kv_wave_groups()`
prints 255 instead of 170; the wave-derived global group count at 262144 is 255 (window 64) and M4
caps a lane at 64 groups. The 64-row H32 prefill call then took 255 groups at deep context, which
cost 8-19 % on the attention call; `kv_attend_dev64` now caps its deep group count at 64, the
measured H32 optimum (9.6b).

Files: `prototype/zz_p2_kv_fp4.blood`, `zz_p2_engine_fp4.blood`, `zz_p2q_kv_fp4.blood`,
`zz_p2_prof.blood`; `glimmer_kv.blood`, `glimmer_prefix.blood`, `glimmer_serve.blood`,
`glimmer_serve4.blood`; `prototype/vendor/cuda/{shim.c,cuda.blood,sys.blood}`; 8 older probes take
the new trailing `fp4` argument. Evidence: `fourlane-s4-forward-evidence/kv-fp4/` (README + the
gate logs).

### 9.6b The post-P2 wave at deep context: the 64-row H32 prefill group count is capped at 64 (GPU gates PASS)

P2's fp4 branch took the scalar `kv_attn_partial` 53 -> 40 registers, so `kv_wave_groups()` (one
wave of that kernel, `sms * occ / heads`) prints 255 instead of 170 and the cache built by
`kv_wave_group_global` at cap 262144 allocated 255 global groups. Past `KV_SPAN_DEEP = 12288`
`kv_span_groups` returns that `allocated` count, so the full-context 64-row H32 prefill call
(`kv_attend_dev64`) ran 255 groups: grid 32 x 255 = 8160 blocks, `part64` 64*32*255*130*4 = 272 MB
(written by the partial kernel and read again by the combine, 544 MB a call) against 170 groups /
181 MB before. The `kv_span_groups` deep entry is the scalar decode kernel's one-wave count
measured on the card; H32 is a different kernel with a different optimum.

`zz_p2d_groups` p2d_a swept the count at cap 262144, nbatch 64, npos 262144-63, a filled cache (a
repeating 64-position pattern through `kv_put_dev64`; fresh device memory reads as zeros and
compresses, which hid the per-block cost in earlier sparse-cache probes), median of 9 calls
including the combine, two formats (ms):

| groups | 48 | 64 | 80 | 96 | 112 | 128 | 160 | 170 | 255 |
|---|---|---|---|---|---|---|---|---|---|
| int8 | 1.760 | **1.726** | 1.748 | 1.770 | 1.776 | 1.778 | 1.832 | 1.819 | 1.963 |
| fp4 | 1.840 | 1.782 | **1.778** | 1.783 | 1.808 | 1.810 | 1.895 | 1.934 | 2.127 |

The partial traffic grows with the count and the per-block work falls with it, so the curve is a U
with its floor at 64 to 80 for both formats: the pre-P2 wave of 170 costs 3-8 % and the post-P2
wave of 255 8-19 % on that call (a second run measured 255/170 = 1.07-1.08, 170/64 = 1.05).
Parity: every count's output against the 96-count output of the same cache, worst |d| 6.1e-4
(schedule invariance, bound 0.05).

Fix: `kv_span_groups_h32(allocated, span)` used by `kv_attend_dev64` caps the count past
`KV_SPAN_DEEP` at `KV_H32_DEEP_GROUPS = 64`, the measured optimum (also `KV_M4_GROUPS_MAX` and the
2048-span count). The cache's `allocated` count (255) is unchanged for the scalar decode path,
which still gets its one wave; `kv_attend_dev8` and `kv_attend_dev4` are unchanged (M4 already caps
at 64). `part64` at deep context is 68 MB instead of 272 MB.

`zz_p2d_groups` p2d_b is the gate for the cap: `kv_attend_dev64` at pos0 = cap - 64 is the 64-group
launch bit for bit (worst |d| 0.0 against raw `kv_attn_batch_h32(..., 64, ...)`, both formats;
7.0e-4 against the 255-group launch), and its rate is below the raw 170-group launch: int8 1.728 vs
1.788 (170) / 1.920 (255) ms, ratio 0.967; fp4 1.780 vs 1.814 (170) / 1.944 (255) ms, ratio 0.982.
With the cap the deep-context H32 call is back at the pre-P2 int8 seat's rate (fp4 1.780 vs int8
1.788 ms).

Regressions, all PASS (`fourlane-s4-forward-evidence/kv-fp4/wave_cap_regressions.log`): `zz_s7v2`
h32 parity 3/3 (9.8e-4 / 9.8e-4 / 1.11e-3 / 1.23e-3), `zz_p2_kv_fp4` p2b h32 0.0242 and p2c bytes
+ rate unchanged (1.528 / 1.619 ms at 64 groups), `zz_p2_engine_fp4` p2e 1.29e-8, `zz_s7o` fused
chunk at 262144 44.05 ms (44.12 before; bound 53.46), `zz_s8_prefix` mechanics + model bit-identical
(logits worst 0.0).

Files: `prototype/zz_p2d_groups.blood` (p2d_a sweep, p2d_b wrapper gate),
`prototype/glimmer_kv.blood` (`KV_SPAN_DEEP`, `KV_H32_DEEP_GROUPS`, `kv_span_groups_h32`,
`kv_attend_dev64`).

Seat promotion (2026-12-29 07:05): `main-v0.1.0+9.6` = merge `8221924` serves :8011. Live smoke
(`p2_smoke.py`, `fourlane-s4-forward-evidence/kv-fp4/seat_live_smoke.log`): health ok, listener
cwd is the seat worktree, `kv bytes: full 4094558208, core only 1259864064` (was 7,366,115,328 +
2,266,497,024), GPU 25,909-25,991 MiB serving (was 28,665-29,977). Requests: prefill 64+1
100.2-102.3 ms (seat 9.5: 99.0-99.5), prefill 200+1 463.0 ms (455.4), decode from 8 of 16
427.2 ms (426.4, tok/s 42.74 vs 42.79) -- within ~1.7 % of the int8 seat; first token identical
on the prefill prompts, the 16-token greedy decode matches the int8 seat for two tokens then
differs (the documented lossy-KV effect).

### 9.6c chunk-64 `res_qk64` launch geometry: 1024 -> 128 threads a block (GPU gate PASS)

CPU-only iteration (port 8011 serving, the 5090 held 28.7 GB). The chunk-64 elementwise / launch
slice is 17.8 ms of the 75.7 ms chunk-64 (9.1b), 18 launches a layer call, 1064 a chunk at 68 layer
calls. The six `*64` elementwise twins were compared with their 8-position twins from the tree
(`fourlane-s4-forward-evidence/prefill-chunk64/probe_resqk_geom.py`): five match, **`res_qk64`
launched 1024 threads a block for a 128-dim head row**.

| kernel | 8-position twin launch | chunk-64 launch | row width | verdict |
|---|---|---|---|---|
| `res_norm64` | (1, 1, 8) x 1024 | (1, rows) x 1024 | EMBED 6656 | OK |
| `elem_add64` | (32, 1, 8) x 256 | (32, rows) x 256 | EMBED 6656 | OK |
| `elem_silu64` | (64, 1, 8) x 256 | (64, rows) x 256 | FFN 19968 | OK |
| `res_gate64` | (32, 1, 8) x 256 | (32, rows) x 256 | Q_ROWS 4096 | OK |
| `res_copy64` | (32, 1, 8) x 256 | (32, rows) x 256 | KV_ROWS 256 | OK |
| **`res_qk64`** | **(`blocks`, 1, 8) x 128** | **(blocks, rows) x 1024** | **HEAD_DIM 128** | **8x threads** |

`res_qk64` is 34 blocks (32 q + 2 kv heads) x 64 rows = 2176 blocks x 1024 threads = 2.23M threads
for 278,528 elements; 28 of 32 warps a block are idle in the row reduction (`i = tid; i < 128` does
nothing for tid >= 128) and the 2176-block call takes 6.40 waves of blocks (2 blocks/SM) instead
of 0.80 (16 blocks/SM at 128 threads). The reduction is still numerically correct (all 32 `red[]`
entries are written). The single-position `res_qk` and the 8-position `res_qk8` both launch 128.
The reference shape is basalt's `rms_norm_weighted` (one warp per row, 4 warps a block,
shuffle-only, `elementwise.cu:92-115` — "a block-per-row tree would spend its time in __syncthreads").

**Fix.** `bi_res_qk64`'s thread count 1024 -> 128 (one block = one 128-dim head row); the kernel's
`i += blockDim.x` loop still covers any dim and `red[32]` covers up to 32 warps. Also fixed the
chunk-64 generator's splice terminator (`gen_chunk64.py`) so repeated `--apply` is a no-op (it had
been eating the comment line above `BI_ATTN_H32_SRC`).

**Gate (`prototype/zz_s15_resqk64_geom.blood`, GPU PASS 2026-12-29 05:29 window, head `da80e27`).**
Parity: `res_qk64` over 64 rows against 64 single-position `res_qk` calls (rope on and off),
bit-identical (`worst == 0` q and k: the 128-thread reduction is the same 4-warp sum as the single
call); rate arm passed, `res_qk64` 64 rows = **6.422 us** a call, one launch. Command:

```
blood test zz_s15_resqk64_geom.blood --release --show-output
```

**CPU gates (all green).** `probe_resqk_geom.py` (DEFECT before, clean after: 1 mismatch -> 0);
`blood check`; `blood build blood_inference.main --release` (`LIBRARY_PATH=/tmp`); shim TU NVRTC
`sm_120` 0 errors (15 parts); `gcc -fsyntax-only` shim.c; `gen_chunk64.py --apply` idempotent
(md5 stable); CPU suites `glimmer_http` 9/9, `glimmer_sample` 4/4, `pack_engine` 1/1,
`zz_s7b_tokens` 4/4. GPU gate run by the lead in the 2026-12-29 05:29 window (PASS).

Evidence: `fourlane-s4-forward-evidence/prefill-chunk64/{probe_resqk_geom.py,probe_resqk_geom.log}`.
Credits: basalt `src/kernels/cuda/elementwise.cu` (`rms_norm_weighted`, one-warp-per-row, MIT)
for the launch-geometry argument; our own `bi_res_qk` / `bi_res_qk8` 128-thread twins for the shape.
### 9.8 P3b: p64 weight kernel split-K — the under-filled grid (CPU-only; GPU gate pending)

CPU-only iteration (port 8011 serving, ~28.7 GB of the 5090 in use, so no GPU run).
The chunk-64 prefill weight pass is 18.51 GB of codes+scales over 68 layer calls:
**29.7 ms of the 75.7 ms chunk-64** at 262144 (9.5).  `gemm_nvfp4_p64` (8.86d) measured
**119.7 us** on the ffn gate (19968 x 6656, 74.76 MB) at 64 tokens = **624 GB/s**, 2.9x
above the 1.79 TB/s floor.  The block is pinned to **one block per SM** (512 threads x
100 regs = 51,200 > 65,536/2; 92,160 B shared > 50 KB), so the grid is `ceil(rows/128)`
blocks against **170 SMs**:

| shape | rows x cols | blocks | wave |
|---|---|---|---|
| attn qgkv | 8704 x 6656 | 68 | 0.40 |
| attn output | 6656 x 4096 | 52 | 0.31 |
| ffn gate | 19968 x 6656 | 156 | 0.92 |
| ffn up | 19968 x 6656 | 156 | 0.92 |
| ffn down | 6656 x 19968 | 52 | 0.31 |

Three of the five projections leave 60-69 % of the card idle — below 60 % of the floor
is a geometry/occupancy bug, and this is it.  `probe_p64_splitk.py` (output
`probe_p64_splitk.log`) prices the decode split-K technique (8.80: slices of the chunk
sequence, per-slice f32 partials, per-tile ticket, last slice summing in slice order)
applied to p64:

| | today (ks = 1) | split-K | |
|---|---|---|---|
| 5-shape layer call | 437 us | **240 us** | 1.82x |
| weight pass a chunk-64 | 29.7 ms | **16.3 ms** | -13.4 ms |
| chunk-64 at 262144 | 75.7 ms / 845 tok/s | **61.1 ms / 1047 tok/s** | -19 % |

Cost units (`nchunk` per shape: 52, 32, 52, 52, 156 = 344) -> 189; calibrated from the
measured 29.7 ms.  Partial traffic the split adds (L2-resident, ~96 MB L2): qgkv ks=5
11.1 MB (weights 32.6 MB), attn output ks=3 5.1 MB, ffn down ks=3 5.1 MB.

**Built.** `fourlane-s4-forward-evidence/prefill-chunk64/p64_kernel.cu`: `gemm_nvfp4_p64`
gains `int ks, float * partial, int * tickets`; the grid is `tiles * ks` tile-major; the
slice owns chunks `[c_lo, c_hi)` with `cps = ceil(nchunk/ks)` and the ring slot / x parity
run over the slice's local chunk index; the `ks == 1` epilogue is byte-for-byte the 8.86d
one; the split epilogue is the basalt protocol (partials -> `__syncthreads` ->
`__threadfence` -> shared-int `atomicAdd(tickets + tile, 1)` -> the last slice sums slices
0..ks-1 with `__ldcg`, writes `acc * ts`, resets the ticket).  ptxas sm_120: **98 regs, 0
spills, 16 B static smem** (dynamic 92,160 B, 1 block/SM unchanged).  `gen_p64.py` refreshes
the launcher in place and adds `bi_p64_pick_ks` (minimise `ceil(blocks*ks/170) *
ceil(nchunk/ks)` over {1,2,3,4,5,6,8,10}: qgkv 5, attn output 3, ffn down 3, gate/up 1), the
persistent partial/ticket workspaces, the stream `cudaMemsetAsync` ticket zeroing, and the
12-argument `args[]` launch (all in args[], extra = 0 — the 8.80b rule).  `cuda.blood` /
`sys.blood`: `gemm_nvfp4_p64_ks(..., ks)` (0 = auto) + the ks argument on
`Sys.bi_gemm_nvfp4_p64`; the engine's `gemm_nvfp4_p64` passes 0.  Gate
`prototype/zz_s17_p64_splitk.blood`: parity (ks 3/2/5/8 vs ks = 1 on 48 x 6656, 16 tokens,
worst |d| <= 0.05, argmax agree) + rate (the three under-filled shapes auto <= 0.75x
ks = 1; ffn gate auto <= 1.1x ks = 1).

CPU gates: NVRTC sm_120 0 errors (kernel and full shim TU), ptxas 98 regs / 0 spills, gcc
`-fsyntax-only` shim rc 0, `gen_p64.py --apply` idempotent, `blood check`, `blood build
blood_inference.main --release` (`LIBRARY_PATH=/tmp`), `zz_s17_p64_splitk.blood --list`,
CPU suites `glimmer_http` 9/9, `glimmer_sample` 4/4, `pack_engine` 1/1, `zz_s7b_tokens`
4/4, `blood lint` clean.  **GPU gate pending** (port 8011 serving): `cd prototype; export
PATH=~/.blood/bin:$PATH LIBRARY_PATH=/tmp:$LIBRARY_PATH; blood test
zz_s17_p64_splitk.blood --release --show-output`; expected all 4 parity arms in bound, the
three under-filled shapes auto <= 0.75x ks = 1, ffn gate unchanged.  If green: re-run
`zz_s7t_chunk64_gemm.blood`, `zz_s7w_chunk64.blood`, the full suite, `blood build
blood_inference.main --release`, then promote.

Kernel-tightness: occupancy unchanged (1 block/SM, 512 thr, 98 regs, 92,160 B -> 16
warps/SM); the change is the grid geometry (`blocks * ks`) and the epilogue; bytes in
flight per block unchanged (16 B cp.async codes, 8 B scale rows, x tile double-buffered);
5-slot ring at depth 3, 0 spills, bank-conflict layout unchanged, one barrier a chunk
unchanged, launch count unchanged (one launch a call + one 1.2 KB stream memset for the
tickets), no host sync added; the partial traffic is `tiles*ks*tokens*rows*4` a call
(qgkv 11.1 MB in L2 against 32.6 MB of weights).  The one arithmetic difference is the
slice-order f32 sum vs the running accumulator (same rounding class as 8.80's 1.64e-4,
bound 0.05).

Credits: basalt `src/kernels/cuda/window_gemm.cuh:194-217,473-540` (MIT) and llama.cpp
`ggml/src/ggml-cuda/conv3d.cu:237-260,343-356` (MIT); our own `gemm_nvfp4_w4a16` split-K
(8.80, `bi_w4_pick_ks`).  Evidence:
`fourlane-s4-forward-evidence/prefill-chunk64/{probe_p64_splitk.py,probe_p64_splitk.log,README-p64-splitk.md}`.

### 9.8a P3b split-K: the last-slice epilogue double counted its own partial (CPU-only; port 8011 serving)

### 9.8b p64 split-K partial workspace: tile-local 128-row stride (757.6 MB -> 11.1 MB)

Follow-up to 9.8/9.8a. The split-K partial workspace was `tiles*ks*tokens*rows*4` (kernel indexed
`partial[tile][slice][token][row]` with the full matrix `rows` stride): 757,596,160 B for qgkv
(rows 8704, 68 tiles, ks 5), 265,814,016 B for attn output and ffn down (rows 6656, 52 tiles,
ks 3), one persistent `g_p64_ws` at the max -- while only a 128-row slice per tile is touched.
`p64_kernel.cu` now uses `partial[tile][slice][token][row - tile*128]` with `P64_RS = 128` and
`gen_p64.py --apply` regenerates the launcher's `pbytes = tiles*ks*tokens*128*4`: qgkv
**11,141,120 B** (68x smaller), attn output / ffn down 5,111,808 B. GPU gate `zz_s17` window
2026-12-29 08:00: parity unchanged 4.60e-5..5.67e-5 (argmax 16/16, 0 out of bound), auto vs ks=1
65.103 / 35.968 / 124.747 us = 1.70x / 1.96x / 2.54x (500.6 / 426.4 / 599.3 GB/s; was 67.28 /
36.19 / 128.54). CPU gates: `blood check`, `blood build blood_inference.main --release`,
`gen_p64.py --apply` idempotent. Evidence: `README-p64-splitk.md` 9.8b. Frees ~746 MB for P4.

Seat promotion (2026-12-29 08:02): `main-v0.1.0+9.8b` = merge `901fe58` serves :8011
(`seat-9.8b-smoke.log`): prefill 64+1 81.8-82.8 ms, prefill 200+1 403.9 ms, decode 8 x16 428.1 ms,
same tokens as 9.8; **process memory after the smoke 21,762 MiB vs 24,186 MiB on 9.8** (fresh 21,668
both) -- the measured drop (-2,424 MiB) exceeds the workspace arithmetic (-746.5 MB) because of
allocator behaviour and is only claimed as measured. Card total 25,958 MiB including the 4,196 MiB
ComfyUI process; ~4.8 GiB headroom.


**Defect found by CPU review before the GPU window.** In the `ks > 1` epilogue, the last slice
summed slices `0..ks-1` **onto its live accumulator `d`** — but `d` already holds that slice's
own partial (it is written to `partial[slice]` in the loop just above). The last slice's
contribution was therefore counted twice: every split call (`ks > 1`, i.e. qgkv, attn output,
ffn down under the auto pick) would have returned `sum(slices) + slice_last`, a large error the
gate's parity arms would have caught only after spending a GPU window. The decode split-K
(8.80) does not have this: its epilogue clears `acc0..acc3` before the slice loop.

**Fix.** Clear `d[t][0..3]` before the last-slice sum, matching basalt's protocol
(`src/kernels/cuda/window_gemm.cuh:511`, MIT), then add slices `0..ks-1` in order with
`__ldcg`. `probe_splitk_epilogue.py` (output `probe_splitk_epilogue.log`) models the two
variants: the buggy one is 0.32-0.65 relative error for ks 2..10.

**Gate hardened.** The parity arm now also runs `ks = 0` (the launcher's auto pick: 10 on the
48 x 6656 gate rectangle, previously only the comment claimed 3) alongside the forced 3/2/5/8
sweep; the header's "6 tiles x 3 slices" corrected to the 1-tile geometry.

CPU gates green after the change: NVRTC sm_120 0 errors (kernel and full shim TU), ptxas 98
regs / 0 spills, gcc `-fsyntax-only` shim rc 0, `gen_p64.py --apply` idempotent, `blood check`,
`blood build blood_inference.main --release` (`LIBRARY_PATH=/tmp`), `zz_s17_p64_splitk.blood
--list`, CPU suites `glimmer_http` 9/9, `glimmer_sample` 4/4, `pack_engine` 1/1,
`zz_s7b_tokens` 4/4, `blood lint` clean (pre-existing warnings only). GPU gate still pending:
same command as 9.8, now with the `ks = 0` arm.

Seat promotion (2026-12-29 07:32): `main-v0.1.0+9.8` = merge `55305ae` (#44 res_qk64 launch + #46
split-K p64 on top of P2) serves :8011. Live smoke (`p2_smoke.py`, two runs,
`fourlane-s4-forward-evidence/prefill-chunk64/seat-9.8-smoke.log`): health ok, `kv bytes: full
4094558208, core only 1259864064`; prefill 64+1 **83.1-86.1 ms** (seat 9.6: 100.2-102.3; seat 9.5:
99.0-99.5), prefill 200+1 **406-411 ms** (9.6: 460.8-463.0), decode from 8 x 16 427.9-428.0 ms
(unchanged 42.6 tok/s); first tokens identical on the three prompts and the 16-token greedy decode
matches the 9.6 seat token for token. GPU: 21,668 MiB fresh / 24,186 MiB after the first prefill
(split-K workspace; ComfyUI 4,196 MiB also on the card).

## 9.4 P3 wire: W4A4 block-scaled FP4 GEMM in the chunk-64 prefill (2026-12-29, PR #64)

The kernels merged in PR #56 (`a4_quantize_rows` + `gemm_nvfp4_a4`, gate `zz_s19_w4a4`) are now
wired into the serving prefill path: `forward_prefill64(a4 = true)` quantizes each projection's
activation rows once and runs `gemm_nvfp4_a4` instead of `gemm_nvfp4_p64`, for all five
per-layer projections and the LM head. `Res64` carries the a4 scratch; the lanes loop passes
`a4 = true` on the 64-position chunk arm.

Gate `zz_s20_prefill64_a4` (2/2 runs, GPU window, cap 64):

| arm | chunk-64 median | rate |
|---|---|---|
| p64 (shipped) | 56.8 ms | 1127 tok/s |
| a4 (wired) | 40.35 ms | **1586 tok/s (1.41x)** |

Parity a4-vs-p64 over all 64 positions: worst logit diff 5.85 (bound 10, the adjudicated f16
envelope), argmax 62/64 (bound 62). Suite on the branch: `zz_s7w_chunk64` 57.7 ms / 1108 tok/s
(4.38x vs 8x8), `zz_s6_prefill_parity` 8/8, `zz_s6_prefill_batch` 3/3, `zz_s19_w4a4`,
`zz_s5_262k` 2/2, release build ok. `zz_s7x` unchanged (known pre-existing pos-55 outlier).

Next lever in this arc: the wide chunk (512/2048 positions) with chunk-wide attention — the
isolated gate projected 12,860 tok/s on the 2048-token GEMM slice.

## 9.5 P3 wire: wide chunks (512/2048) with chunk-wide attention (2026-12-29, PR #65)

The wide chunk from the 9.4 "next lever" is in: `forward_prefill64` now carries up to
`CHUNK_WIDE = 2048` positions in one call — the a4 GEMM at any token count, and the H32 attention
generalized to any `nbatch <= 2048` (grid `2 * ceil(nbatch/4)` query tiles; at 64 rows the decode
is the old `>>4`/`&15`, so the serving 64-row path is bit-identical). Every row-batched launcher
cap (`rows`/`nbatch`) in `shim.c` and in the `cuda.blood` wrappers is raised to 2048; the p64
weight kernel keeps its 64-token cap, and wide chunks coerce `a4 = true`. The wrapped-ring snapshot
grows to `CHUNK_WIDE` slots, and for `rows > 64` the attention group split is capped at
`2048 / rows` — a wide batch already fills the card through its query tiles, so a deeper split only
grows the partial buffer. The serving chunk arm takes a wide chunk of up to 2048 positions when more
than 64 remain; the wide activation set is allocated for the chunk and released after it (a resident
2048-row set broke `zz_s5_262k`'s memory budget — the first cut held it in `LoopDev`, the shipped
cut does not). Evidence and CPU-only compile checks: `fourlane-s4-forward-evidence/prefill-wide/`.

Gate `zz_s21_prefill_wide` (2/2 runs, GPU window, branch `90c0736`; log in the evidence dir):

| arm | result |
|---|---|
| parity unwrapped: 512 wide vs 8 x 64, all 512 logits | worst 0.0, argmax 512/512 — bit-identical |
| parity wrapped ring (pos0 = 2048), last position | worst 0.0, argmax equal — the 512-row snapshot is exact |
| rate 2048 wide vs 32 x 64 (median of 3, `head_all = false`) | wide 863 ms = **2373 tok/s** vs loop 1415 ms = 1447 tok/s, **1.64x** (assert >= 1.5x) |

Regression suite in the same window, all green: `zz_s7v2_attn_parity` 3/3, `zz_s7v_attn_h32`,
`zz_s7w_chunk64`, `zz_s20_prefill64_a4`, `zz_s19_w4a4`, `zz_s6_prefill_parity`, `zz_s6_prefill_batch`
3/3, `zz_s5_262k` 2/2. CPU: full shim TU NVRTC `sm_120a` rc 0; `kv_attn_partial_h32` still 168
registers / 0 spills / 64 HMMA; `blood check`, release build ok.

Wide-chunk GPU phase split at 2048 (run k=0): pass0 149.3 ms, entry 2.3 ms, core 158.8 ms,
coda 88.5 ms, head 0.73 ms. The 1.64x end-to-end at a 2048 span is the amortised weight pass and
fewer launches; attention over the 2048 span does not shrink with width, so the isolated 12,860
tok/s GEMM-slice projection is not the end-to-end number. Seat re-measurement after promotion:
see the seat notes below.

Credit: chunked prefill at a wider chunk is vLLM's `enable_chunked_prefill` (Apache-2.0), the same
credit P1 carries; the ring write and wrapped-snapshot attention are this engine's own.

### 9.9 P4a: the eight-lane W4A16 decode weight kernel (`gemm_nvfp4_w8a16`)

The decode weight kernel now serves eight lanes through one read of the
weights: `gemm_nvfp4_w4a16`'s `mma.m16n8k16` N=8 column tile had four live
columns (token `g4`, `g4 < 4`) and four pad; the new `gemm_nvfp4_w8a16`
(`fourlane-s4-forward-evidence/decode-w8a16/w8a16_kernel.cu`, spliced as
`BI_W8A16_SRC` by `gen_w8a16.py`, launcher `bi_gemm_nvfp4_w8a16`, FFI
`cuda.Gpu.gemm_nvfp4_w8a16`) puts tokens 0..7 in all eight columns, stages two
tokens a warp (`sxf[2][8*256]`) and writes eight outputs from the same D
fragment pairs. The 8-lane path previously ran two w4a16 launches.

Gate `zz_s18_w8a16` (window 2026-12-29 08:55, PASS; log
`decode-w8a16/gate_20261229.log`): parity 48 x 6656 worst 6.87e-5 (bound 0.05)
with 8/8 lanes agreeing, forced split-K ks=3 7.82e-5 / 8/8; cold rates on the
five layer shapes 1,092 / 1,041 / 1,256 / 1,258 / 1,179 GB/s (ffn gate claim
>= 1.2 TB/s PASS; 1.58x the two-w4a16-launch path at the ffn gate). CPU: NVRTC
sm_120 rc=0 (98 regs, 0 spills, 46,084 B smem), `blood check` and
`blood build blood_inference.main --release` ok. Not yet wired into the engine
(needs an 8-lane decode step: attention lane batching, second KV pair, serve8).

### 9.10 Plan A: bank-conflict-free W8A16 verify kernel (`BLOOD_W8A16_SWZ`, default off; #135)

Follow-up to 9.9 in the served verify path. With `BLOOD_VERIFY_W8A16=on` (PRs #115/#117)
the eight-position verify batch reads its weights through the W8A16 kernel from 9.9, so
the kernel's shared-memory layout is now on the decode critical path. Two staging
strides in that kernel are exact multiples of 128 B (the width of all 32 banks):

- `scode` rows are 128 B (`W8_CH/2`), so the warp's eight `g4` rows all start at bank 0
  and the eight 16-byte code pieces per row hit the same banks;
- `sxf` token rows are `8*256` halves = 512 B, so the eight `g4` rows of a chunk are
  again four 128 B lines apart and conflict on every group read.

`BLOOD_W8A16_SWZ=on` selects `gemm_nvfp4_w8a16_swz`, a template instantiation of the same
kernel body that (a) XOR-swizzles each row's eight 16-byte code pieces by `row & 7` and
(b) pads the `sxf` token row from 256 to 264 halves (528 B, a four-bank shift). The
arithmetic and K order are unchanged; the default instantiation keeps the shipped layout
and its 46,084 B of shared memory. The launcher `bi_gemm_nvfp4_w8a16` reads
`BLOOD_W8A16_SWZ` (`on`/`1`/`true`/`yes`; unset or anything else keeps the shipped
kernel), mirroring `env_on`; the new helper `glimmer.w8a16_swz_on()` mirrors the same
test for gates. Technique credit for the XOR swizzle: basalt
`src/kernels/cuda/window_gemm.cuh` `swz` (MIT); the bank-conflict diagnosis and the
`sxf` row padding are our own, following the p64 v3 row-padding analysis in
`vendor/cuda/shim.c`. Provenance row in `docs/CREDITS.md`.

Gate `zz_s18_w8a16` (GPU window 2027-01-01 20:12, PASS in both arms; CPU env-parse arm
also PASS):

- parity, 48 x 6656: worst |d| 6.866455e-5 (bound 0.05), 8/8 lanes agree; forced `ks=3`
  7.8201294e-5, 8/8 argmax lanes agree -- identical in the default and SWZ arms;
- cold five-shape rates (MB/s): default 1,105,682 / 1,109,594 / 1,246,923 / 1,239,106 /
  1,202,948; SWZ 1,421,123 / 1,451,531 / 1,539,559 / 1,538,608 / 1,494,763 (shapes:
  attn q|gate|k|v, attn output, ffn gate, ffn up, ffn down). ffn gate 1.573x -> 1.940x
  the two-w4a16-launch path; 69.66% -> 86.01% of the card's 1.79 TB/s claim;
- NVRTC sm_120: default 98 regs, 46,084 B smem, 0 spills; SWZ 132 regs, 46,340 B smem,
  0 spills;
- exact in-process comparison of the two variants through the shim, on the five layer
  shapes at auto `ks` and forced `ks=1,3`: **10/10 bitwise identical**, 0 floats differ,
  both deterministic (so the speedup is address-only);
- served ABBA A/B (off/on/on/off fresh processes, warmup per process, natural 1k/4k
  prompts, greedy, `gen=128`, default DFlash spec): matched-verify per-verify time
  34.40 -> 32.21 ms (29 verifies, 1k s0), 33.89 -> 31.89 ms (34 verifies, 1k s1),
  51.03 -> 49.07 ms (30 verifies, 4k s1); mean decode tok/s 162.1 -> 186.7 (1k s0),
  139.9 -> 152.2 (1k s1), 157.3 -> 170.1 (4k s1). Raw mean at 4k s0 also fell
  (1765.5 -> 1714.9 ms) but verify counts differed (37-38 vs 36-41), so the
  matched-verify rows are the evidence. Output hashes vary between fresh servers in both
  arms (pre-existing draft/verify nondeterminism); the bitwise kernel comparison is the
  parity evidence.

Note: the default path's semantics and resources are unchanged, but because both
instantiations compile into the same NVRTC module, ptxas reschedules the default kernel
slightly (SASS instruction lines 2,112 -> 2,120: IADD3 +13, IMAD +3, LOP3.LUT -9,
SHF.R.U32.HI -4). Default cold rates remain in the shipped range above. A separate
module compile would keep the default SASS byte-identical; not done in this slice.

### 9.11 Plan B/C: CUDA graph replay is a negative for the propose block and the verify layers

Before wiring the X-ray plan's two graph levers — C "graph the 16-row DFlash propose block"
and B "verify-round CUDA graph, killing host syncs" — both were measured against the
production pack and flags (`BLOOD_DFLASH_A4=1`, `BLOOD_DFLASH_ATTN_SPLIT=1`,
`BLOOD_VERIFY_W8A16=on`, `BLOOD_W8A16_SWZ=on`, `BLOOD_GPU_ARGMAX=1`). Probes, clean output
and commands: `fourlane-s4-forward-evidence/decode-w8a16/plan-cb-graphs/`.

Propose (`zz_d2time`, 2027-01-01): steady propose is already 3.23 ms, not the 6.5 ms
baseline the plan used, because `BLOOD_DFLASH_A4=1` routes both the block projections and
the head through W4A4 and `BLOOD_DFLASH_ATTN_SPLIT=1` splits the draft attention. The
16-row block's five layers are 2.325 ms eager and 2.303 ms when replayed from one CUDA
graph (a 0.022 ms saving, 0.99x); attention is 0.055 ms and the A4 head 0.648 ms (the p64
head it replaced was 1.167 ms). C's graph slice is therefore not wired: the propose target
was already met by A4/split-K, and the residual block time is the dependent small-GEMM
sequence over roughly 1.5 GB of drafter weights, not host launch overhead.

Verify (`zz_vgraph`, GPU window 2027-01-01 21:47 EST): the 52-layer 8-row layer loop with
no head takes 14.486 ms eager and 14.876 ms from a CUDA graph — 2.7% slower (0.974x). The
loop has no host syncs and is dominated by the SWZ weight pass (roughly 9.4 ms at the 9.10
shape rates) plus attention and elementwise work; the graph adds scheduling cost without
removing work. The 1,114 host syncs counted in the X-ray trace are outside this loop
(pacing, logits download, HTTP), so B's graph does not remove that host-time slice.

Neither lever is wired. The negative result matches the earlier CUDA-graph findings
(WORKPLAN-1.1, #98, and `zz_graph_probe`). Technique credit: CUDA graphs, NVIDIA CUDA
Programming Guide; the probes, timings and interpretation are our own.

### 9.12 Plan D: one batched softcap and download for the 16-row head (`BLOOD_HEAD_BATCH`)

`forward_prefill64`'s `head_all` arm (the W=16 verify path; the W=8 verify head already uses
the batched on-card argmax path from D1a) capped and downloaded each row separately: copy a
row to `r.o`, call `res_softcap`, `download_at` it, sixteen times. `BLOOD_HEAD_BATCH=on`
(default off) runs one `res_softcap` over `rows * VOCAB_ROWS` and one download of the whole
matrix; the cap is elementwise and the kernel body is unchanged, so the logits are
bit-identical. The three W>8 verify call sites pass `head_batch_on()`; the default W=8 path
does not go through `forward_prefill64` and is unaffected.

Gate `zz_s63_head_batch` (GPU window 2027-01-01 22:06 EST; parity and rate PASS, CPU env
arm PASS): **0 bit mismatches** over 3,233,792 logits (16 x 202,112); same 16 tokens at pos
0, median of 3 after warm: **29.182 -> 28.921 ms** (1.009x, 0.26 ms per 16-row chunk).
Evidence and commands: `fourlane-s4-forward-evidence/decode-w8a16/plan-d-head-batch/`.
The saving is small because the head is a small share of a 16-row 52-layer chunk; the gain
is the 15 fewer copies, caps and synchronous downloads. This completes the 16-row softcap
batching item in the D row; no technique credit beyond the repo's existing `res_softcap`
and `download_at` calls.
