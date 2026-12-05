#!/usr/bin/env python3
"""Quantizes the bf16 lm_head of an MLX checkpoint (affine, group 128) and
writes a sibling checkpoint directory sharing every other file. The engine's
oQ resolver is data-driven: once lm_head.scales exists, the planner packs
lm_head exactly like every other quantized projection. Opt-in; the original
checkpoint is untouched."""
import argparse, json, os, shutil, struct, sys

import mlx.core as mx
import numpy as np


def read_header(path):
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return header, 8 + length


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()

    src_file = os.path.join(args.source, "model.safetensors")
    header, data_start = read_header(src_file)
    meta = header.pop("__metadata__", {})
    entries = {}
    for name, info in header.items():
        entries[name] = (info["dtype"], info["shape"], info["data_offsets"])
    if "lm_head.weight" not in entries:
        sys.exit("no lm_head.weight in source")
    dtype, shape, _ = entries["lm_head.weight"]
    if dtype != "BF16":
        sys.exit(f"lm_head.weight is {dtype}, expected BF16")
    rows, columns = shape

    print(f"loading lm_head [{rows}, {columns}] bf16", flush=True)
    tensors = mx.load(src_file)
    weight = tensors["lm_head.weight"]
    print(f"quantizing to {args.bits}-bit affine group {args.group_size}", flush=True)
    q, scales, biases = mx.quantize(weight, group_size=args.group_size, bits=args.bits)
    mx.eval(q, scales, biases)
    del weight, tensors
    q_np = np.array(q, copy=False)
    # numpy cannot buffer bf16; view the bits as uint16 (same 2-byte width).
    s_np = np.array(scales.astype(mx.bfloat16).view(mx.uint16), copy=False)
    b_np = np.array(biases.astype(mx.bfloat16).view(mx.uint16), copy=False)
    q_bytes = q_np.tobytes()
    s_bytes = s_np.tobytes()
    b_bytes = b_np.tobytes()
    del q_np, s_np, b_np, q, scales, biases

    # New tensor layout: every original tensor except lm_head.weight keeps
    # its bytes in original order; the quantized trio appends at the end.
    ordered = sorted(
        ((n, e) for n, e in entries.items() if n != "lm_head.weight"),
        key=lambda item: item[1][2][0],
    )
    out_header = {}
    cursor = 0
    copies = []
    for name, (dt, shp, (begin, end)) in ordered:
        size = end - begin
        out_header[name] = {"dtype": dt, "shape": shp, "data_offsets": [cursor, cursor + size]}
        copies.append((begin, end, cursor))
        cursor += size
    packed = columns * args.bits // 32
    groups = columns // args.group_size
    out_header["lm_head.weight"] = {"dtype": "U32", "shape": [rows, packed],
                                    "data_offsets": [cursor, cursor + len(q_bytes)]}
    cursor += len(q_bytes)
    out_header["lm_head.scales"] = {"dtype": "BF16", "shape": [rows, groups],
                                    "data_offsets": [cursor, cursor + len(s_bytes)]}
    cursor += len(s_bytes)
    out_header["lm_head.biases"] = {"dtype": "BF16", "shape": [rows, groups],
                                    "data_offsets": [cursor, cursor + len(b_bytes)]}
    cursor += len(b_bytes)
    if meta:
        out_header["__metadata__"] = meta

    os.makedirs(args.destination, exist_ok=True)
    print("writing quantized checkpoint", flush=True)
    header_json = json.dumps(out_header).encode()
    pad = (-len(header_json)) % 8
    header_json += b" " * pad
    dst_file = os.path.join(args.destination, "model.safetensors")
    with open(src_file, "rb") as src, open(dst_file, "wb") as dst:
        dst.write(struct.pack("<Q", len(header_json)))
        dst.write(header_json)
        written = 0
        for begin, end, at in copies:
            src.seek(data_start + begin)
            remaining = end - begin
            while remaining:
                chunk = src.read(min(remaining, 1 << 24))
                dst.write(chunk)
                remaining -= len(chunk)
            written += end - begin
        dst.write(q_bytes)
        dst.write(s_bytes)
        dst.write(b_bytes)
    del q_bytes, s_bytes, b_bytes

    # Everything else hard-links: tokenizer, config, template.
    for name in os.listdir(args.source):
        if name in ("model.safetensors", "model.safetensors.index.json"):
            continue
        target = os.path.join(args.destination, name)
        if os.path.exists(target):
            os.unlink(target)
        os.link(os.path.join(args.source, name), target)

    # Single-file checkpoint: rewrite the index to match.
    index_src = os.path.join(args.source, "model.safetensors.index.json")
    if os.path.exists(index_src):
        index = json.load(open(index_src))
        index["weight_map"] = {name: "model.safetensors" for name in out_header if name != "__metadata__"}
        size = os.path.getsize(dst_file)
        index.setdefault("metadata", {})["total_size"] = size - (8 + len(header_json))
        with open(os.path.join(args.destination, "model.safetensors.index.json"), "w") as f:
            json.dump(index, f, indent=2)
    print("done", flush=True)


if __name__ == "__main__":
    main()
