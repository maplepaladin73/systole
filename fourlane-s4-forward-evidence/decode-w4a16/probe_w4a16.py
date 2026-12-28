#!/usr/bin/env python3
"""CPU-side price of the tensor-core W4A16 decode weight kernel (8.77 / P0).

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
    print("the built kernel (ptxas, sm_120): 74 regs, 36864 B smem, 128 threads, 0 spills")
    print("  -> 2 blocks/SM by smem (8 warps/SM); one 9216 B stage issued ahead per block = 18 KB/SM")
    print("  m16n8k16 lane: 4 A f16x2, 2 B f16x2, 4 f32 accumulators; e2m1 pair -> f16x2 + scale mul")


if __name__ == "__main__":
    main()
