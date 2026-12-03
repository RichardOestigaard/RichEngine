#!/usr/bin/env python3
"""Export a tiny ABI fixture with the production DSpark tensor contract.

This is not numerically or performance representative. It exists so transport
tests can validate descriptor shapes, buffer binding, event completion and
output routing without downloading a model checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifact_metadata import (
    DSparkGeometry,
    metadata_document,
    validate_metadata,
    write_sidecar,
)

INPUT_NAMES = (
    "embedded",
    "rope_cos",
    "rope_sin",
    "context_mask",
    "block_mask",
    "context_keys",
    "context_values",
)
OUTPUT_NAMES = ("final_hidden",)


def production_geometry() -> DSparkGeometry:
    return DSparkGeometry(
        lanes=1,
        query_rows=16,
        hidden_size=2048,
        layers=5,
        kv_heads=8,
        query_heads=32,
        head_dimension=64,
        sliding_window=2048,
        ring_modulus=4096,
        proposal_limit=9,
        rope_interleaved=True,
    )


def export_fixture(geometry: DSparkGeometry, output: Path) -> None:
    try:
        import torch
        import coreai_torch
    except ImportError as error:
        raise RuntimeError(
            "fixture export requires torch and coreai-torch in a temporary conversion environment"
        ) from error

    class Fixture(torch.nn.Module):
        def forward(
            self,
            embedded,
            rope_cos,
            rope_sin,
            context_mask,
            block_mask,
            context_keys,
            context_values,
        ):
            # Touch every input with a tiny slice so the exported function keeps
            # the complete ABI. The probes avoid reading the full 40 MiB rings;
            # transport cost, not transformer compute, is what this fixture tests.
            probe = (
                rope_cos.mean()
                + rope_sin.mean()
                + context_mask[:, :1].mean()
                + block_mask[:, :, :1, :1].mean()
                + context_keys[:, :, :, :1, :].mean()
                + context_values[:, :, :, :, :1].mean()
            )
            return embedded + probe.to(embedded.dtype) * 0.001

    lanes = geometry.lanes
    rows = geometry.query_rows
    half_rope = geometry.head_dimension // 2
    ring = geometry.ring_modulus
    inputs = (
        torch.zeros(lanes, rows, geometry.hidden_size, dtype=torch.float16),
        torch.zeros(lanes, rows, half_rope, dtype=torch.float16),
        torch.zeros(lanes, rows, half_rope, dtype=torch.float16),
        torch.zeros(lanes, ring, dtype=torch.float16),
        torch.zeros(lanes, 1, rows, rows, dtype=torch.float16),
        torch.zeros(
            geometry.layers,
            lanes,
            geometry.kv_heads,
            ring,
            geometry.head_dimension,
            dtype=torch.float16,
        ),
        torch.zeros(
            geometry.layers,
            lanes,
            geometry.kv_heads,
            geometry.head_dimension,
            ring,
            dtype=torch.float16,
        ),
    )
    model = Fixture().eval()
    with torch.no_grad():
        exported = torch.export.export(model, inputs)
        exported = exported.run_decompositions(coreai_torch.get_decomp_table())
    converter = coreai_torch.TorchConverter()
    converter.add_exported_program(
        exported,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        entrypoint_name=f"dspark_backbone_l{geometry.lanes}",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    converter.to_coreai().save_asset(output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    geometry = production_geometry()
    geometry.validate()
    export_fixture(geometry, args.output)
    document = metadata_document(
        geometry,
        family="transport-fixture",
        backend="coreai",
        source="dev/ane/dspark_fixture_export.py",
    )
    errors = validate_metadata(document, geometry)
    if errors:
        raise RuntimeError("internal metadata mismatch: " + "; ".join(errors))
    sidecar = write_sidecar(args.output, document)
    print(json.dumps({"artifact": str(args.output), "sidecar": str(sidecar)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
