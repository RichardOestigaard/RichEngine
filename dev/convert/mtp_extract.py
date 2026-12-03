#!/usr/bin/env python3
"""Extract the native MTP head weights (mtp.*) from the official
Qwen3.8-Flash-Next HuggingFace checkpoint into a standalone safetensors
file, without downloading the full checkpoint.

The mtp.* tensors are scattered across 28 of the 131 BF16 shards. Rather
than pulling ~50GB, this script uses HTTP range requests: it fetches each
shard's safetensors header, computes the byte spans of the mtp tensors and
downloads only those spans (~2.6GB total).

Usage:
    mtp_extract.py OUT.safetensors [--repo Qwen/Qwen3.8-Flash-Next]

Then verify the inventory against the contract the DMTP integration
expects (prints dtype/shape/bytes per tensor).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.request

INDEX_URL = "https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json"
SHARD_URL = "https://huggingface.co/{repo}/resolve/main/{shard}"

# The DMTP MTP contract, tensor name -> expected (dtype, shape tail dims).
# Shapes verified against the HF config (hidden 2560, 512 experts, indexer).
EXPECTED = {
    "mtp.fc_embedding.weight": ("BF16", (2560, 2560)),
    "mtp.fc_hidden.weight": ("BF16", (2560, 2560)),
    "mtp.pre_fc_norm_embedding.weight": ("BF16", (2560,)),
    "mtp.pre_fc_norm_hidden.weight": ("BF16", (10240,)),
    "mtp.hyper_connection_mixer.hc_norm.weight": ("BF16", (10240,)),
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": ("BF16", (320, 10240)),
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight": ("BF16", (10240, 320)),
}

DTYPE_SIZE = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "U8": 1, "BOOL": 1}


def resolve(url):
    """Follow redirects manually so range headers reach the CDN host."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    try:
        opener.open(urllib.request.Request(url, method="HEAD"), timeout=30)
        return url
    except urllib.error.HTTPError as error:
        if error.code in (301, 302, 303, 307, 308):
            return error.headers["Location"]
        raise


def fetch(url, start=None, end=None):
    headers = {}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        return response.read()


def shard_header(cdn_url):
    prefix = fetch(cdn_url, 0, 7)
    header_len = struct.unpack("<Q", prefix)[0]
    header = json.loads(fetch(cdn_url, 8, 8 + header_len - 1))
    return header_len, header


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--repo", default="Qwen/Qwen3.8-Flash-Next")
    args = parser.parse_args()

    index = json.load(urllib.request.urlopen(INDEX_URL.format(repo=args.repo), timeout=30))
    weight_map = index["weight_map"]
    mtp = {name: shard for name, shard in weight_map.items() if name.startswith("mtp.")}
    if not mtp:
        sys.exit("no mtp.* tensors in the checkpoint index")
    shards = sorted(set(mtp.values()))
    print(f"{len(mtp)} mtp tensors across {len(shards)} shards")

    # Per shard: parse the remote header, collect the mtp tensors it holds.
    tensors = {}  # name -> (dtype, shape, bytes)
    blobs = {}    # name -> bytes
    total_bytes = 0
    for shard in shards:
        url = resolve(SHARD_URL.format(repo=args.repo, shard=shard))
        header_len, header = shard_header(url)
        data_base = 8 + header_len
        wanted = [name for name, owner in mtp.items() if owner == shard]
        for name in wanted:
            info = header.get(name)
            if info is None:
                sys.exit(f"{name} missing from {shard} header")
            dtype = info["dtype"]
            shape = info["shape"]
            begin, end = info["data_offsets"]
            size = end - begin
            expect = DTYPE_SIZE[dtype]
            for dim in shape:
                expect *= dim
            if expect != size:
                sys.exit(f"{name}: size {size} != dtype*shape {expect}")
            print(f"  fetch {name} {dtype} {shape} {size/1e6:.1f}MB")
            blobs[name] = fetch(url, data_base + begin, data_base + end - 1)
            tensors[name] = (dtype, shape, size)
            total_bytes += size
    print(f"downloaded {total_bytes/1e9:.2f}GB across {len(tensors)} tensors")

    # Assemble the output safetensors: header first, data contiguous in
    # sorted-name order.
    names = sorted(tensors)
    header = {}
    cursor = 0
    for name in names:
        dtype, shape, size = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + size],
        }
        cursor += size
    encoded = json.dumps(header).encode()
    pad = (8 - (len(encoded) % 8)) % 8
    encoded += b" " * pad
    with open(args.output, "wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for name in names:
            out.write(blobs[name])
    print(f"wrote {args.output}")

    # Contract check: the tensors DMTP cannot substitute must match.
    failures = []
    for name, (dtype, shape) in EXPECTED.items():
        got = tensors.get(name)
        if got is None:
            failures.append(f"{name}: MISSING")
        elif got[0] != dtype or tuple(got[1]) != shape:
            failures.append(f"{name}: got {got[0]}{got[1]}, want {dtype}{shape}")
    if failures:
        print("contract failures:")
        for failure in failures:
            print(" ", failure)
        sys.exit(1)
    print(f"contract ok: {len(EXPECTED)} key tensors match the DMTP inventory")


if __name__ == "__main__":
    main()
