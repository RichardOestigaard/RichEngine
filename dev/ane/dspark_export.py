#!/usr/bin/env python3
"""Export a fixed-shape DSpark transformer backbone as a CoreAI asset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifact_metadata import (
    DSparkGeometry,
    metadata_document,
    validate_metadata,
    write_sidecar,
)
from .dspark_checkpoint import inspect_checkpoint, require_valid
from .dspark_reference import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    build_backbone,
    example_inputs,
    load_torch_state,
    require_torch,
)


def default_geometry(config, args) -> DSparkGeometry:
    return DSparkGeometry(
        lanes=args.lanes,
        query_rows=args.query_rows,
        hidden_size=config.hidden_size,
        layers=config.layers,
        kv_heads=config.kv_heads,
        query_heads=config.query_heads,
        head_dimension=config.head_dimension,
        sliding_window=args.sliding_window,
        ring_modulus=args.ring_modulus,
        proposal_limit=config.block_size,
        rope_interleaved=config.rope_interleaved,
    )


def export_coreai(config, state, geometry, output: Path, args) -> None:
    torch = require_torch()
    try:
        import coreai_torch
        import coreai_torch._compression.custom_layers  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "CoreAI export requires coreai-torch in a temporary conversion environment"
        ) from error

    model = build_backbone(
        config,
        state,
        runtime_quantize=not args.full_precision,
        compressed_q4=args.compressed_q4,
        palettized_q4=args.palettized_q4,
        fp4=args.fp4,
        pretranspose=args.pretranspose,
        composite_sdpa=args.composite_sdpa,
        composite_rms=args.composite_rms,
        split_projections=args.split_projections,
    ).eval()
    inputs = example_inputs(config, geometry)
    converter = coreai_torch.TorchConverter()
    entrypoint = f"dspark_backbone_l{geometry.lanes}"
    if args.composite_rms:
        from coreai_torch.composite_ops import RMSNormImpl

        def export_fn(module):
            with torch.no_grad():
                exported = torch.export.export(module, inputs)
            return exported.run_decompositions(coreai_torch.get_decomp_table())

        converter.add_pytorch_module(
            model,
            export_fn=export_fn,
            externalize_modules=[
                coreai_torch.ExternalizeSpec(
                    RMSNormImpl,
                    composite_op_name="rms_norm",
                    composite_attrs=["eps", "axes"],
                )
            ],
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            entrypoint_name=entrypoint,
        )
    else:
        with torch.no_grad():
            exported = torch.export.export(model, inputs)
            exported = exported.run_decompositions(coreai_torch.get_decomp_table())
        converter.add_exported_program(
            exported,
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            entrypoint_name=entrypoint,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    program = converter.to_coreai()
    if args.opt_fp4 or args.opt_fp8:
        from coreai_opt.coreai_utils import (
            CompressionGranularity,
            DType,
            quantize_weights,
        )

        program = quantize_weights(
            program,
            DType.FP4_E2M1FN if args.opt_fp4 else DType.FP8_E4M3FN,
            granularity=CompressionGranularity.PER_BLOCK if args.opt_fp4 else CompressionGranularity.PER_CHANNEL,
            block_size=32,
            in_place=True,
        )
    program.save_asset(output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--query-rows", type=int, default=16)
    parser.add_argument("--sliding-window", type=int, default=2048)
    parser.add_argument("--ring-modulus", type=int, default=2048)
    parser.add_argument("--full-precision", action="store_true",
                        help="export checkpoint weights instead of runtime affine-Q4 weights")
    parser.add_argument("--compressed-q4", action="store_true",
                        help="keep runtime affine-Q4 projection weights compressed")
    parser.add_argument("--palettized-q4", action="store_true",
                        help="store exact affine-Q4 values as per-group palettes")
    parser.add_argument("--fp4", action="store_true",
                        help="store projection weights as block-scaled MXFP4")
    parser.add_argument("--pretranspose", action="store_true",
                        help="store projection weights in multiplication layout")
    parser.add_argument("--opt-fp4", action="store_true",
                        help="apply CoreAI native MXFP4 weight compression")
    parser.add_argument("--opt-fp8", action="store_true",
                        help="apply CoreAI FP8 E4M3 weight compression")
    parser.add_argument("--composite-sdpa", action="store_true",
                        help="use CoreAI composite scaled-dot-product attention")
    parser.add_argument("--composite-rms", action="store_true",
                        help="use CoreAI composite RMS normalization")
    parser.add_argument("--split-projections", action="store_true",
                        help="use separate query, key, value, gate and up projections")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--source", default="LiquidAI/LFM2.5-2.6B-DSpark")
    args = parser.parse_args(argv)

    compression_modes = int(args.compressed_q4) + int(args.palettized_q4) + int(args.fp4)
    if compression_modes > 1 or (args.full_precision and compression_modes):
        parser.error("weight precision modes are mutually exclusive")
    if args.opt_fp4 and args.opt_fp8:
        parser.error("CoreAI FP4 and FP8 compression are mutually exclusive")
    if args.opt_fp8 and args.pretranspose:
        parser.error("CoreAI FP8 compression does not support pretransposed weights")
    if args.opt_fp8 and not args.split_projections:
        parser.error("CoreAI FP8 compression requires --split-projections")

    inspection = inspect_checkpoint(args.checkpoint)
    require_valid(inspection)
    geometry = default_geometry(inspection.config, args)
    geometry.validate()
    summary = {
        "valid": True,
        "shards": [str(path) for path in inspection.shards],
        "geometry": geometry.to_dict(),
        "config": {
            "hidden_size": inspection.config.hidden_size,
            "intermediate_size": inspection.config.intermediate_size,
            "target_hidden_size": inspection.config.target_hidden_size,
            "block_size": inspection.config.block_size,
            "markov_rank": inspection.config.markov_rank,
        },
    }
    if args.inspect_only:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if not args.output:
        parser.error("--output is required unless --inspect-only is used")

    state = load_torch_state(inspection.shards)
    export_coreai(inspection.config, state, geometry, args.output, args)
    document = metadata_document(
        geometry,
        family="lfm2-dspark",
        backend="coreai",
        source=args.source,
    )
    errors = validate_metadata(document, geometry)
    if errors:
        raise RuntimeError("internal metadata mismatch: " + "; ".join(errors))
    sidecar = write_sidecar(args.output, document)
    print(json.dumps({**summary, "artifact": str(args.output), "sidecar": str(sidecar)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
