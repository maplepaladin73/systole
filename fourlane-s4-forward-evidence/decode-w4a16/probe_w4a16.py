#!/usr/bin/env python3
"""CPU-side price of the tensor-core W4A16 decode weight kernel (8.77 / 8.78 / 8.79, P0).

Slice: the decode weight read of the 4-lane step at 262144 -- 18.0 GB of NVFP4
weights per step (68 layer calls + head), measured 22.1 ms of the 42.62 ms step
at 814 GB/s through `gemm_nvfp4_tma` / `gemm_nvfp4_k4t` (8.45/8.47). Card
ceiling 1.79 TB/s (10.06 ms), the rate basalt sustains 1.6 TB/s (11.25 ms),
the gate target 1.4 TB/s (12.86 ms).

What the current kernel does: 64 rows a block, 1024 threads, a 2-stage TMA ring
(codes 8192 B + interleaved x 8704 B), weights dequantised through a 256-entry
shared lut16 (byte -> f16x2) and a 256-entry slut16 (e4m3 -> f16), mma
m16n8k16.f16 with the activations staged as hi/lo f16 split.

The port (basalt, MIT; cutlass 79a, BSD; marlin, Apache): per-thread weight
fragment decoded IN REGISTERS (e2m1 nibble pair -> f16x2, e4m3 scale -> f16x2
via mul.f16x2), one weight fragment reused over NT token tiles (NT=1 first:
8-row window, the 4 lanes occupy 4 of 8 columns), 64-row block, 4-stage shared
ring of raw codes (128 B a row a chunk, CH=256) + scales (16 groups x 64 rows
= 1024 B a stage).

This probe computes:
  * the bytes in flight today vs a 4-stage ring and the latency they cover;
  * the register/occupancy budget of the mma fragment shape;
  * the per-call time at the measured 814 GB/s and at 1.4 / 1.6 / 1.79 TB/s,
    and the step time the slice buys.
"""
CARD_BW = 1.79e12          # bytes/s, RTX 5090 HBM
WEIGHT_BYTES = 18.0e9      # weight bytes a three-token step (68 layer calls + head)
STEP_MS = 42.62            # 8.61 measured, 4 lanes @262144
WEIGHT_MS = WEIGHT_BYTES / 814e9 * 1e3   # 8.45 measured weight-read rate
FLOOR_MS = WEIGHT_BYTES / CARD_BW * 1e3
ROW_BYTES = 6656 // 2 + 6656 // 16        # widest row: 3328 B codes + 416 B scales = 3744 B

# the port's stage geometry (basalt Cfg: CH 256, ST 4, RS 64)
RS = 64
CH = 256
ST = 4
CB = CH // 2                              # 128 B codes a row a chunk
SB = (CH // 16) * RS                      # 1024 B scales a stage (16 groups x 64 rows x 1 B)
STAGE = RS * CB + SB
SMEM = ST * STAGE
REG = 80                                  # k4r's 80 regs (the scalar baseline)
MMA_WARPS = RS // 16                      # 4 warps: one 16-row m tile each = 64 rows


def main():
    print(f"slice: decode weights, {WEIGHT_BYTES/1e9:.1f} GB a step at {STEP_MS:.2f} ms")
    print(f"  measured weight slice 22.1 ms at 814 GB/s -> {WEIGHT_MS:.2f} ms")
    print(f"  floor at {CARD_BW/1e12:.2f} TB/s = {FLOOR_MS:.2f} ms "
          f"(gate target 1.4 TB/s = {WEIGHT_BYTES/1.4e12*1e3:.2f} ms, "
          f"basalt 1.6 TB/s = {WEIGHT_BYTES/1.6e12*1e3:.2f} ms)")
    print()
    print(f"row: {ROW_BYTES} B ({ROW_BYTES/2:.0f} codes + {ROW_BYTES/2/8:.0f} scale bytes)")
    print(f"port stage: RS {RS} rows x CB {CB} B codes + SB {SB} B scales = {STAGE} B a stage")
    print(f"  {ST} stages = {SMEM} B static shared (sm_120 48 KB static cap, 100 KB dynamic)")
    print(f"  a block: {MMA_WARPS} warps x 1 m-tile = 64 weight rows, {MMA_WARPS*32} threads")
    print()
    for name, bw in [("measured 814 GB/s", 814e9), ("gate 1.4 TB/s", 1.4e12),
                     ("basalt 1.6 TB/s", 1.6e12), ("ceiling 1.79 TB/s", CARD_BW)]:
        ms = WEIGHT_BYTES / bw * 1e3
        print(f"  {name:18s}: weight slice {ms:6.2f} ms -> step {STEP_MS - WEIGHT_MS + ms:6.2f} ms "
              f"({(STEP_MS - WEIGHT_MS + ms)/STEP_MS:.2f}x of 42.62)")
    print()
    # bytes in flight: blocks x stages x stage bytes
    print("bytes in flight (the 8.45 floor probe: pure TMA stream ~115 us of 256):")
    for st in (2, 4):
        inflight = 170 * st * STAGE
        cover_us = inflight / CARD_BW * 1e6
        print(f"  {st} stages: {inflight/1e6:.2f} MB in flight -> covers {cover_us:.2f} us at 1.79 TB/s")
    print()
    # ---- 8.77 GPU gate (the only card measurement so far) -----------------------------
    w_mb = 19968 * 6656 // 2 + 19968 * 6656 // 16
    print("8.77 GPU gate (zz_s8a_w4a16, cold ffn gate 19968 x 6656 = 74.76 MB):")
    print(f"  gemm_nvfp4_w4a16 (plain ld.global staging) 457 us -> {w_mb/457e-6/1e9:.0f} GB/s")
    print(f"  gemm_nvfp4_k4t  (f16-mma reference)         71 us -> {w_mb/71e-6/1e9:.0f} GB/s")
    print(f"  parity 1.64e-4, 4/4 lanes; rate claim 1.4 TB/s missed by {1.4e12/(w_mb/457e-6):.1f}x")
    print()
    print("8.77 SASS (ptxas sm_120): 5432 instrs, 390 BRA, 544 FSEL, 515 ISETP.NE, 224 F2F, 64 HMUL2")
    print("  root cause: w4_e2m1_f16/w4_sc_f16x2 were if-chains over the 8 magnitudes (branches per nibble)")
    print()
    print("8.78 (CPU-built, GPU gate pending):")
    print("  staging: cp.async.cg 16 B codes (4 pieces/thread strided), cp.async.ca 8 B scales (1/thread),")
    print("           4-stage ring, prologue ST=4 stages, wait_group<3> (wait_group 0 at the tail),")
    print("           commit_group each stage; 8.76 ordering: wait -> sync -> compute -> sync -> issue c+ST")
    print("  decode: branchless PRMT e2m1x2 table (2 codes -> f16x2) + bit-math e4m3 -> f16 (selp for e=0)")
    print("  SASS: 2304 instrs, 44 BRA, 128 PRMT, 64 HMUL2, 64 F2F, 40 LDGSTS (16B) + 10 LDGSTS (8B), 16 HMMA")
    print("  ptxas: 68 regs, 36,864 B smem, 0 spills, 0 stack; 2 blocks/SM by smem (8 warps/SM)")
    print("  bytes in flight: 170 blocks x 4 stages x 9216 B = 6.27 MB -> covers 3.5 us at 1.79 TB/s")
    print("  (k4t 71 us for 74.76 MB = 1.05 TB/s at its 1024-thread 2-stage TMA shape)")


def eight79():
    print()
    print("8.79 (CPU-built, GPU gate pending): the activation path")
    print("  8.78 GPU gate: 409 GB/s (Blood) / 323 GB/s (standalone) vs k4t 1053 GB/s; lead ablation:")
    print("    staging only 53.25 us = 1.404 TB/s; full minus x 57.09 us = 1.31 TB/s;")
    print("    full as committed 231 us = 323 GB/s; x L1-resident 75.8 us = 986 GB/s;")
    print("    chunk-level x prefetch 86 us = 869 GB/s; x pre-packed f16x2 84 us = 890 GB/s")
    print("  cause: the group loop read x as 4 scalar __ldg (4 B) per group, 4 instructions")
    print("    before the HMMA -> every group paid DRAM latency (x 106 KB, cold after the")
    print("    150 MB flush; 8 warps/SM under 2 blocks/SM by 36,864 B shared)")
    print("  8.79: whole chunk x loaded at the chunk top as float2 (8 B, 32 loads a lane),")
    print("    issued before the first cvt; next chunk prefetched into a second float2[16]x2")
    print("    buffer while this one computes (2 chunk bodies per loop turn, ping-pong)")
    print("  ptxas: 176 regs, 0 spills, 0 stack; smem 36,864 B -> 2 blocks/SM (8 warps);")
    print("    176 regs x 32 x 4 warps = 22,528 of 65,536 -> not register limited")
    print("  96 LDG.E.64.CONSTANT (32 a chunk x 3 chunk bodies), 48 HMMA, staging 40+10 LDGSTS")
    print("  expected per the ablation: ~86 us ffn gate = 869 GB/s (2.7x today's 323), ~84 us")
    print("    pre-packed = 890 GB/s; gate 1.4 TB/s remains the target (shipped k4t = 1.05)")
    print("  parity: the weight decode and mma order are byte-identical to 8.78 (1.64e-4),")


if __name__ == "__main__":
    main()
    eight79()
