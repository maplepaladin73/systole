# zz_s2_short_sweep flake — root cause and fix (2026-12-29)

## What flaked

`zz_s2_short_sweep.blood` failed intermittently at its final asserts: once in the PR #61
gate window (10931 > 10871 ns) and in **2 of 8 back-to-back runs on main** (10710 > 10680,
10721 > 10700). The failing row is `ATTN_SHORT_GLOBAL npos=64`: table policy and static policy
both select 16 groups there, so `assert gmed[table] <= gmed[static]` compared one kernel launch
against itself with zero slack, on the median of five host-clock-bracketed calls.

## Root cause

On the serving card the attention combine is co-tenanted and the SM clock ramps from its idle
floor (195 MHz observed idle vs 3105 MHz max) during a gate window, so the median of a five-call
run swings ~1.7% (measured across the 8 repro runs). In the failing runs the two identical calls
had equal minima (10640 vs 10640 ns) but medians 30 ns apart (10680 vs 10710 ns) — pure timer
noise flipping a zero-slack self-comparison.

## Evidence

- `repro-main-8x.log` — 8 back-to-back runs of the unmodified gate on main in one GPU window:
  2 fail, 6 pass; per-row median/min ranges printed at the top of the analysis (median spread on
  the identical-call row 1.69%, min spread 1.81%).
- `fix-8x.log` — 8 back-to-back runs with the fix: **8/8 pass**, plus `zz_s2_attn_split` and
  `zz_s7g_attn` green, `blood check` ok, `blood build blood_inference.main --release` ok.

## The fix

The asserts now run on the **minimum** of nine timed calls (the median is still printed) with a
2% slack on the global rows and the existing 5% on the windowed rows. The minimum is the
least-contended sample under co-tenancy; the real wins in this table are 2x and up (auto 25.2 us
vs table 10.6 us at npos=64 global), so a genuine regression of more than 2% still fails the gate.
