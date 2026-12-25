#!/usr/bin/env python3
"""Reference reader for the `NVFP4_PLANES` tensors in a `.basalt` pack.

This exists to be an oracle, not to ship: the engine reads these bytes in Blood. It parses the
container itself rather than importing basalt's `tools/model_file.py`, so that a disagreement between
the two is a fact about the format rather than a shared bug, and so that the engine's own reader can be
checked against something independent.

Layout, from `include/basalt/core/model_format.hpp`, `tools/convert/checkpoint_museglimmer.py` and
`docs/model-file/museglimmer.md`:

* A 64 KiB header: magic `BASALTMF`, version, section count, file size, part index, extra part count,
  6 reserved bytes, and the pack id (32 bytes of SHA-256). Then one 128-byte entry per section:
  name (64 bytes, NUL padded), offset, bytes, the section's SHA-256, part, and 15 reserved bytes.
  Everything is little-endian.
* Sections are 2 MiB aligned inside the file. `meta` is JSON and carries `tensors`, where each record
  has `type`, `type_id`, `shape` as `[K, rows]`, `bytes` and `offset` inside the `gguf` section.
* An `NVFP4_PLANES` tensor is `rows * K / 2` bytes of E2M1 codes (two values per byte, low nibble
  first) followed by `rows * K / 16` bytes of UE4M3 scales, one per 16 values. The scales are stored in
  128-row x 4-group tiles laid out to suit a tensor-core TMA load: for row `r` inside its 128-row block
  and group `g`, the byte is at `(r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)` within a 512-byte tile,
  and tiles are row-block major then group-block major.
* A value is `E2M1(nibble) * UE4M3(scale) * tensor_scale`, where `tensor_scale` is the FP32
  `<name>.scale` tensor (the release's `weight_scale_2`).

Usage:
    python3 pack_ref.py PACK.basalt --list
    python3 pack_ref.py PACK.basalt --stats blk.0.ffn_down.weight
    python3 pack_ref.py PACK.basalt --dump blk.0.ffn_down.weight first 8
    python3 pack_ref.py PACK.basalt --fixture DIR

`--fixture` writes what the Blood test in `vendor/pack/nvfp4.blood` needs to be checked against: the two
code tables, a 128-row x 128-column window of a real tensor with the scales still tiled, the dequantised
values for that window, and a handful of probes spread over rows and scale tiles. The Blood side reads
those bytes through its own pack reader, so a disagreement is the engine's arithmetic and not a shared
parser bug.
"""

import argparse
import json
import struct
import sys

HEADER = struct.Struct("<8sIIQBB6s32s")   # magic, version, n_sections, file_bytes, part, extra, -, pack_id
SECTION = struct.Struct("<64sQQ32sB15s")  # name, offset, bytes, sha256, part, -- 128 bytes
MAGIC = b"BASALTMF"

# E2M1: one sign bit, two exponent bits, one mantissa bit, bias 1, no inf/nan, no negative zero.
E2M1 = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise SystemExit(f"{path}: shorter than a header")
        magic, version, n_sections, file_bytes, part, extra, _, pack_id = HEADER.unpack(raw)
        if magic != MAGIC:
            raise SystemExit(f"{path}: magic {magic!r}, not {MAGIC!r}")
        sections = {}
        for _ in range(n_sections):
            raw = f.read(SECTION.size)
            if len(raw) != SECTION.size:
                raise SystemExit(f"{path}: section table truncated")
            name, offset, size, sha, sect_part, _pad = SECTION.unpack(raw)
            sections[name.split(b"\0", 1)[0].decode()] = (sect_part, offset, size, sha)
        return {"version": version, "file_bytes": file_bytes, "part": part,
                "extra_parts": extra, "pack_id": pack_id, "sections": sections}


def read_section(path, header, name):
    sect_part, offset, size, _sha = header["sections"][name]
    if sect_part != 0:
        raise SystemExit(f"section {name} lives in part {sect_part + 1}; this pack has one part")
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(size)


def ue4m3(byte):
    """UE4M3 (E4M3 scaled by 2^-8, i.e. the FP8 variant NVFP4 uses for block scales)."""
    sign = -1.0 if byte & 0x80 else 1.0
    exp = (byte >> 3) & 0x0F
    man = byte & 0x07
    if exp == 0:
        # subnormal: mantissa * 2^-9 * 2^-6 ... the standard OCP E4M3 with bias 7 and no zero exponent
        return sign * (man / 8.0) * (2.0 ** (-6))
    return sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))


def stem(name):
    """`blk.0.ffn_down.weight` -> `blk.0.ffn_down`, so the companions are named as the pack names them."""
    return name[:-len(".weight")] if name.endswith(".weight") else name


def f32_tensor(path, header, meta, name):
    """A one-value FP32 companion: the release's `weight_scale_2` as `<stem>.scale`."""
    rec = meta["tensors"].get(name)
    if rec is None or rec["type"] != "F32" or rec["bytes"] < 4:
        return None
    blob = read_section(path, header, "gguf")[rec["offset"]:rec["offset"] + 4]
    return struct.unpack("<f", blob)[0]


def load_planes(path, header, meta, name):
    """Returns (codes, scales) as bytes, with the scales untilled back to [rows][K/16]."""
    rec = meta["tensors"][name]
    if rec["type"] != "NVFP4_PLANES":
        raise SystemExit(f"{name}: type {rec['type']}, not NVFP4_PLANES")
    K, rows = rec["shape"]
    expect = rows * K // 2 + rows * K // 16
    if rec["bytes"] != expect:
        raise SystemExit(f"{name}: {rec['bytes']} bytes, the layout says {expect}")
    if rows % 128:
        raise SystemExit(f"{name}: {rows} rows, not a multiple of 128")
    blob = read_section(path, header, "gguf")[rec["offset"]:rec["offset"] + rec["bytes"]]
    n_codes = rows * K // 2
    return blob[:n_codes], blob[n_codes:], K, rows


def untile_scales(tiled, rows, K):
    """[128-row x 4-group tiles] -> bytearray [rows][K/16], row major."""
    groups = K // 16
    if groups % 4:
        raise SystemExit(f"K {K}: {groups} scale groups, not a multiple of 4")
    out = bytearray(rows * groups)
    tile = 512
    g_blocks = groups // 4
    for rb in range(rows // 128):
        for gb in range(g_blocks):
            base = (rb * g_blocks + gb) * tile
            for r in range(128):
                row = rb * 128 + r
                for g in range(4):
                    src = base + (r % 32) * 16 + (r // 32) * 4 + g
                    out[row * groups + gb * 4 + g] = tiled[src]
    return out


def dequant(path, header, meta, name):
    codes, scales_tiled, K, rows = load_planes(path, header, meta, name)
    scales = untile_scales(scales_tiled, rows, K)
    ts = f32_tensor(path, header, meta, stem(name) + ".scale")
    out = [0.0] * (rows * K)
    groups = K // 16
    for r in range(rows):
        row_code = r * (K // 2)
        row_scale = r * groups
        for b in range(groups):
            s = ue4m3(scales[row_scale + b]) * (ts if ts else 1.0)
            for i in range(16):
                byte = codes[row_code + (b * 16 + i) // 2]
                nib = (byte >> 4) if (b * 16 + i) & 1 else (byte & 0x0F)
                out[r * K + b * 16 + i] = E2M1[nib] * s
    return out, rows, K, ts


def bits(value):
    """A float32 as the hex of its bits, so a comparison is exact and not a tolerance."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def emit_fixture(path, header, meta, out_dir, name, win_rows, win_cols):
    """Writes the oracle files the Blood test reads. See this file's docstring."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    rec = meta["tensors"][name]
    K, rows = rec["shape"]
    # Offsets are relative to the gguf section, which is where the tensors live.
    base = header["sections"]["gguf"][1] + rec["offset"]
    n_codes = rows * K // 2
    if win_rows % 128:
        raise SystemExit(f"window is {win_rows} rows, which is not a whole 128-row tile")
    if win_cols % 64:
        raise SystemExit(f"window is {win_cols} columns, which is not a whole 4 scale groups")

    groups = K // 16
    g_blocks = groups // 4
    ts = f32_tensor(path, header, meta, stem(name) + ".scale") or 1.0

    # The window's codes: the first win_cols/2 bytes of each of the first win_rows rows.
    codes = bytearray()
    with open(path, "rb") as f:
        for r in range(win_rows):
            f.seek(base + r * (K // 2))
            codes += f.read(win_cols // 2)
    # The window's scales, still tiled: the tiles for row-block 0 and the first group-blocks.
    gb_win = win_cols // 64
    scales = bytearray()
    with open(path, "rb") as f:
        f.seek(base + n_codes)
        scales += f.read(512 * gb_win)

    # The window's dequantised values, read one scale tile at a time.
    def scale_byte(row, group):
        tile = (row // 128) * g_blocks + group // 4
        return scales[tile * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + group % 4]

    expect = bytearray()
    for r in range(win_rows):
        row_codes = codes[r * (win_cols // 2):(r + 1) * (win_cols // 2)]
        row = []
        for b in range(win_cols // 16):
            s = ue4m3(scale_byte(r, b)) * ts
            for i in range(16):
                byte = row_codes[(b * 16 + i) // 2]
                nib = (byte >> 4) if (b * 16 + i) & 1 else (byte & 0x0F)
                row.append(E2M1[nib] * s)
        expect += struct.pack(f"<{win_cols}f", *row)

    with open(os.path.join(out_dir, "codes.bin"), "wb") as f:
        f.write(codes)
    with open(os.path.join(out_dir, "scales.bin"), "wb") as f:
        f.write(scales)
    with open(os.path.join(out_dir, "expect.bin"), "wb") as f:
        f.write(expect)

    # Probes: rows across 128-row blocks and columns across scale tiles, straight out of the file.
    probe_rows = [0, 1, 31, 32, 63, 127, 128, 6655, rows - 1]
    probe_cols = [0, 1, 15, 16, 63, 4096, K - 16, K - 1]
    probes = []
    with open(path, "rb") as f:
        for r in sorted(set(map(int, probe_rows))):
            for c in sorted(set(map(int, probe_cols))):
                f.seek(base + r * (K // 2) + c // 2)
                byte = f.read(1)[0]
                nib = (byte >> 4) if c & 1 else (byte & 0x0F)
                group = c // 16
                tile = (r // 128) * g_blocks + group // 4
                f.seek(base + n_codes + tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + group % 4)
                sb = f.read(1)[0]
                # Same association as `dequant`, so a bit-for-bit comparison is a fair one.
                probes.append((r, c, E2M1[nib] * (ue4m3(sb) * ts)))

    with open(os.path.join(out_dir, "nvfp4_ref.txt"), "w") as f:
        f.write(f"# generated by tools/pack_ref.py --fixture from {os.path.basename(path)}\n")
        # `base` is the tensor's absolute offset in the file, so the Blood side needs no JSON parser.
        f.write(f"tensor {name} k {K} rows {rows} base {base} codes {n_codes} "
                f"win_rows {win_rows} win_cols {win_cols} ts {bits(ts):08x}\n")
        for nib in range(16):
            f.write(f"e2m1 {nib} {bits(E2M1[nib]):08x}\n")
        for byte in range(256):
            f.write(f"ue4m3 {byte} {bits(ue4m3(byte)):08x}\n")
        for r, c, v in probes:
            f.write(f"probe {r} {c} {bits(v):08x}\n")
    print(f"wrote {out_dir}: {len(codes)} code bytes, {len(scales)} scale bytes, "
          f"{len(expect) // 4} expected values, {len(probes)} probes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stats", metavar="TENSOR")
    ap.add_argument("--dump", nargs=2, metavar=("TENSOR", "N"))
    ap.add_argument("--fixture", nargs=2, metavar=("DIR", "TENSOR"))
    args = ap.parse_args()

    header = read_header(args.pack)
    print(f"version {header['version']}, {len(header['sections'])} sections, "
          f"{header['file_bytes'] / 1e9:.2f} GB, pack id {header['pack_id'].hex()[:16]}", file=sys.stderr)
    meta = json.loads(read_section(args.pack, header, "meta"))

    if args.list:
        for name in sorted(header["sections"]):
            print(f"  {name:28s} {header['sections'][name][2] / 1e6:10.1f} MB")
        types = {}
        for rec in meta["tensors"].values():
            types[rec["type"]] = types.get(rec["type"], 0) + 1
        print(f"  tensors: {len(meta['tensors'])}, by type: {types}")
        return

    if args.fixture:
        emit_fixture(args.pack, header, meta, args.fixture[0], args.fixture[1], 128, 128)
        return

    name = args.stats or (args.dump[0] if args.dump else None)
    if not name:
        raise SystemExit("give --list, --stats TENSOR, --dump TENSOR N or --fixture DIR TENSOR")

    if args.dump:
        n = int(args.dump[1])
        codes, scales_tiled, K, rows = load_planes(args.pack, header, meta, name)
        scales = untile_scales(scales_tiled, rows, K)
        ts = f32_tensor(args.pack, header, meta, stem(name) + ".scale")
        ins = f32_tensor(args.pack, header, meta, stem(name) + ".input_scale")
        print(f"{name}: shape [K={K}, rows={rows}], tensor scale {ts}, input scale {ins}")
        print(f"  codes {len(codes)} bytes, scales {len(scales_tiled)} bytes ({len(scales_tiled)/rows/K*8:.2f} bits/weight in scales)")
        for r in range(min(rows, 1)):
            row = []
            for i in range(n):
                byte = codes[r * (K // 2) + i // 2]
                nib = (byte >> 4) if i & 1 else (byte & 0x0F)
                s = ue4m3(scales[r * (K // 16) + i // 16]) * (ts if ts else 1.0)
                row.append(E2M1[nib] * s)
            print(f"  row 0 first {n} values: {[round(v, 6) for v in row]}")
        return

    vals, rows, K, ts = dequant(args.pack, header, meta, name)
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    amax = max(abs(v) for v in vals)
    nonzero = sum(1 for v in vals if v != 0.0)
    print(f"{name}: [K={K}, rows={rows}] tensor scale {ts}")
    print(f"  {n} values: mean {mean:.6g}, std {var ** 0.5:.6g}, absmax {amax:.6g}, "
          f"nonzero {100.0 * nonzero / n:.1f}%")


if __name__ == "__main__":
    main()
