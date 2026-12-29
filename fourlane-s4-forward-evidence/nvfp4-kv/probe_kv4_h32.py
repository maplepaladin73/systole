#!/usr/bin/env python3
"""P2b CPU probe: price the H32 prefill attention on NVFP4 KV cells before any GPU gate.

The P2 decode gate (zz_s10_kv4.blood, nvfp4-kv/probe_nvfp4_kv.py) priced the INT8->NVFP4
cell (288 B vs 528 B a position).  This probe prices the same format on the *prefill*
attention slice, which is the other half of the P2 arc: the 32-cell H32 kernel reads the
full-span KV of 17 global layers once per chunk-64.

Measured inputs (PERFORMANCE.md 8.89 / 9.5, STATUS.md 2026-12-28):
  * H32 v5 (int8 KV) full-span prefill call at chunk-64 geometry: 1,589.7 us a call
    (32 x 170 blocks, 262,136 cells a call), 17 global layers = 27.0 ms of a ~76-83 ms
    chunk.
  * the KV4 cell is 288 B vs int8 528 B a position (0.545x); code * scale exact in f16.

The probe re-derives the floor and the projected time at the measured int8 rate (the
kernel reads the same cells with the same geometry; the only change is bytes), and the
per-call / per-chunk time.
"""
HBM_TBS = 1.790
N_GLOBAL = 17
SPAN = 262144
CHUNK = 64
INT8_B = 512 + 16
KV4_B = 288
H32_US = 1589.7           # measured int8 H32 v5 call (PERFORMANCE 8.89)
H32_CELLS = 262136        # cells a call at chunk-64 geometry (32 x 170 blocks)

def main():
    ratio = KV4_B / INT8_B
    int8_bytes_call = H32_CELLS * INT8_B
    kv4_bytes_call = H32_CELLS * KV4_B
    int8_floor_us = int8_bytes_call / (HBM_TBS * 1e6)
    kv4_floor_us = kv4_bytes_call / (HBM_TBS * 1e6)
    # projected: the same measured rate as the int8 call (bytes/time constant)
    int8_rate = int8_bytes_call / (H32_US * 1e-6) / 1e9
    kv4_proj_us = kv4_bytes_call / (int8_rate * 1e9) * 1e6
    print("P2b H32 prefill attention on NVFP4 KV (CPU probe)")
    print(f"  cell bytes: int8 {INT8_B} B, KV4 {KV4_B} B, ratio {ratio:.3f}")
    print(f"  per call  (chunk-64 full span, {H32_CELLS} cells):")
    print(f"    int8 bytes {int8_bytes_call/1e6:.1f} MB -> floor {int8_floor_us:.1f} us @ {HBM_TBS} TB/s")
    print(f"    KV4  bytes {kv4_bytes_call/1e6:.1f} MB -> floor {kv4_floor_us:.1f} us @ {HBM_TBS} TB/s")
    print(f"  measured int8 H32 v5 call: {H32_US} us ({int8_rate:.0f} GB/s)")
    print(f"  gap vs floor: {H32_US/int8_floor_us:.1f}x int8 / {kv4_proj_us/kv4_floor_us:.1f}x KV4")
    print(f"  projected KV4 call at the int8 rate: {kv4_proj_us:.1f} us (x17 = {kv4_proj_us*N_GLOBAL/1e3:.1f} ms)")
    print(f"  int8 17-call cost: {H32_US*N_GLOBAL/1e3:.1f} ms -> saving {H32_US*N_GLOBAL/1e3 - kv4_proj_us*N_GLOBAL/1e3:.1f} ms a chunk")
    print(f"  prefill chunk-64 at 766 tok/s = 83.5 ms; saving is "
          f"{(H32_US*N_GLOBAL/1e3 - kv4_proj_us*N_GLOBAL/1e3)/83.5*100:.1f} % of the chunk")
    print("  (the probe prices the read at the measured rate; the gate measures the real call)")

if __name__ == "__main__":
    main()
