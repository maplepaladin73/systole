#!/usr/bin/env python3
"""Shape model of batch_step_duty for the chunk-64 wire: re-prices zz_s7d_fair's long prompt.

zz_s7d_fair (the prefill duty-cycle gate) was written for the chunk-8 schedule: a 200-token
long prompt = 25 chunks, which starves the three 12-token co-resident lanes through their
whole decode window, so the `before` arm shows many chunks-under-a-decoding-lane and the
`after` arm (duty 4 + least-recent) shows few.  The chunk-64 wire (P1; 8.87) takes 64
positions a chunk, so 200 positions is 3 x 64 + 8 = 4 chunks and the long prompt finishes
in ~9 steps -- before the short lanes have emitted their 12 tokens.  The window at
19:19-19:30 measured `zz_s7d_fair` FAIL at line 429: chunks under a waiting lane
  1 before vs 3 after  (assert before > after * 2)
and `rate` had 0 chunks under decode (its min_chunk_gap assert would compare 0 >= 4).

This model reproduces the measured 200-position schedule shape exactly (before 24 steps /
5 chunked / 1 decoding chunk; after 26 / 11 / 3, min gap 4, mean 1.57 cheap steps vs the
measured 1.618) and evaluates candidate FAIR_LONG values for the chunk-64 gate.

Model (read from glimmer_lanes.blood batch_step_duty + lane_apply, CPU only):
  * `pick_at` = a lane in Prefill with remaining >= PREFILL_K (8); MostRemaining picks the
    largest remaining, LeastRecent the smallest due_at; a chunk is 64 wide when >= 64
    remain, else 8.
  * `allowed` = pick_at is set and (no lane decoding or now - last_chunk >= duty); a chunk
    sets last_chunk = now and due_at = now + duty, and if the prompt is then exhausted the
    lane becomes Decode.
  * the step runs in every iteration: a Decode lane with tokens owed emits one (out+1);
    a Prefill lane advances one position per step (lane_apply: taken+1), and becomes
    Decode at its prompt end.  A chunked iteration costs 3.1 plain steps, a plain one 1.
  * chunk-under-decode counts chunks that ran while a lane was decoding before the chunk;
    the smallest step gap between two of them is min_chunk_gap (1 for before, >= duty after).

Command:
  python3 fourlane-s4-forward-evidence/sched-duty-chunk64/probe_duty_schedule.py
"""
PREFILL_K = 8
CHUNK64 = 64
DUTY = 4
CHUNK_COST = 3.1


class Lane:
    def __init__(self, plen, want, due):
        self.plen = plen
        self.want = want
        self.due = due
        self.taken = 0
        self.out = 0
        self.state = "prefill"


def simulate(long_len, short_len=12, short_want=12, duty=4, pick="most", guard=4000):
    lanes = [Lane(long_len, 2, 0)] + [Lane(short_len, short_want, i) for i in (1, 2, 3)]
    step = last_chunk = dc = ming = chunks = 0
    prev = None
    gaps = [[] for _ in range(4)]
    seen = [0] * 4
    last_t = [0.0] * 4
    spent = 0.0
    pstep = None
    while any(x.out < x.want for x in lanes) and step < guard:
        step += 1
        now = step
        cand = [i for i, x in enumerate(lanes)
                if x.state == "prefill" and x.plen - x.taken >= PREFILL_K]
        pick_at = None
        if cand:
            if pick == "most":
                pick_at = max(cand, key=lambda i: lanes[i].plen - lanes[i].taken)
            else:
                pick_at = min(cand, key=lambda i: lanes[i].due)
        any_dec = any(x.state == "decode" and x.out < x.want for x in lanes)
        allowed = pick_at is not None and ((not any_dec) or (now - last_chunk >= duty))
        chunked = False
        if allowed:
            ci = pick_at
            chunked = True
            chunks += 1
            ln = lanes[ci]
            left = ln.plen - ln.taken
            w = CHUNK64 if left >= CHUNK64 else PREFILL_K
            ln.taken += w
            last_chunk = now
            ln.due = now + duty
            if any_dec:
                dc += 1
                if prev is not None:
                    ming = (now - prev) if ming == 0 else min(ming, now - prev)
                prev = now
            if ln.taken >= ln.plen:
                ln.state = "decode"
        cost = CHUNK_COST if chunked else 1.0
        for i, ln in enumerate(lanes):
            if i == 0 and pstep is None and ln.taken >= ln.plen:
                pstep = step
            if ln.state == "decode" and ln.out < ln.want:
                ln.out += 1
                seen[i] += 1
                if seen[i] > 1:
                    gaps[i].append(spent + cost - last_t[i])
                last_t[i] = spent + cost
            elif ln.state == "prefill" and ln.taken < ln.plen:
                ln.taken += 1
                if ln.taken >= ln.plen:
                    ln.state = "decode"
        spent += cost
    allg = [g for i in (1, 2, 3) for g in gaps[i]]
    return dict(steps=step, chunks=chunks, dc=dc, ming=ming,
                mean=(sum(allg) / len(allg) if allg else 0.0),
                worst=(max(allg) if allg else 0.0), pstep=pstep)


def gate_asserts(b, r, a):
    return dict(
        dc_before_gt_2x_after=b["dc"] > a["dc"] * 2,
        before_ming_is_1=b["ming"] == 1,
        rate_ming_ge_duty=r["ming"] >= DUTY,
        after_ming_ge_duty=a["ming"] >= DUTY,
        after_mean_gain_1_5=(b["mean"] >= 1.5 * a["mean"]),
        rate_mean_gain_1_5=(b["mean"] >= 1.5 * r["mean"]),
        after_worst_ok=(a["worst"] <= b["worst"] * 1.1),
        after_prompt_slower=(a["pstep"] > b["pstep"]),
    )


if __name__ == "__main__":
    print("zz_s7d_fair schedule shape, chunk-64 wire (CHUNK64=64, PREFILL_K=8, PREFILL_DUTY=4)")
    print("measured 200-pos window 19:19: before 24 steps/5 ch/1 dc; rate 24/4/0; "
          "after 26/11/3 ming 4 mean 1.618 cheap steps")
    for L in (200, 512, 1024, 1280, 1536, 2048):
        b = simulate(L, pick="most", duty=1)
        r = simulate(L, pick="most", duty=4)
        a = simulate(L, pick="least", duty=4)
        ok = gate_asserts(b, r, a)
        print(f"FAIR_LONG={L:5d}: before {b['steps']:2d} st {b['chunks']:2d} ch dc={b['dc']:2d} ming={b['ming']} "
              f"mean={b['mean']:.2f} | rate dc={r['dc']:2d} ming={r['ming']} mean={r['mean']:.2f} | "
              f"after dc={a['dc']:2d} ming={a['ming']} mean={a['mean']:.2f} worst={a['worst']:.2f} "
              f"pstep {b['pstep']}->{a['pstep']} | all asserts: {all(ok.values())}"
              + ("" if all(ok.values()) else " FAILED: " + ",".join(k for k, v in ok.items() if not v)))
