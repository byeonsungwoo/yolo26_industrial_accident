#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, List

import tensorrt as trt


def parse_shape(s: str) -> Tuple[int, ...]:
    # "1x3x640x640" -> (1,3,640,640)
    return tuple(int(x) for x in s.lower().replace(" ", "").split("x") if x)


def parse_profile(profile_str: str) -> Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]]:
    """
    --profile "images:1x3x640x640:4x3x640x640:8x3x640x640,input2:1x10:1x10:1x10"
      -> { "images": (min,opt,max), "input2": (min,opt,max) }
    """
    out: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = {}
    items = [x.strip() for x in profile_str.split(",") if x.strip()]
    for item in items:
        parts = item.split(":")
        if len(parts) != 4:
            raise ValueError(f"Invalid --profile item: {item} (expected name:min:opt:max)")
        name = parts[0].strip()
        mn = parse_shape(parts[1])
        op = parse_shape(parts[2])
        mx = parse_shape(parts[3])
        out[name] = (mn, op, mx)
    return out


def has_dynamic_dim(dims: trt.Dims) -> bool:
    return any(int(d) < 0 for d in dims)


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool,
    workspace_mib: int,
    profile: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] | None,
    verbose: bool,
) -> None:
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX not found: {onnx_path}")

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, "")

    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)

    onnx_bytes = onnx_path.read_bytes()
    if not parser.parse(onnx_bytes):
        print("\n[ERROR] Failed to parse ONNX")
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024 * 1024)

    if fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        else:
            print("[WARN] Platform has no fast FP16. Building FP32 engine instead.")

    # Dynamic shape 처리 (input에 -1 있으면 profile 필수)
    need_profile = False
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        if has_dynamic_dim(inp.shape):
            need_profile = True
            break

    if need_profile:
        if not profile:
            names = [network.get_input(i).name for i in range(network.num_inputs)]
            shapes = [(network.get_input(i).name, tuple(network.get_input(i).shape)) for i in range(network.num_inputs)]
            raise ValueError(
                "This ONNX has dynamic input dims (-1). You must provide --profile.\n"
                f"Inputs: {names}\nShapes: {shapes}\n"
                'Example: --profile "images:1x3x640x640:4x3x640x640:8x3x640x640"'
            )
        opt_profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            name = inp.name
            if name not in profile:
                raise ValueError(f"--profile missing input '{name}'. Provide profile for every input.")
            mn, op, mx = profile[name]
            opt_profile.set_shape(name, mn, op, mx)
        config.add_optimization_profile(opt_profile)

    # (선택) timing cache 사용하고 싶으면 여기에 config.set_timing_cache(...) 추가 가능

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build serialized engine (got None).")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(serialized_engine)
    print(f"[OK] Engine saved: {engine_path} ({engine_path.stat().st_size/1024/1024:.1f} MiB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default="./weights/best.onnx ", help="ONNX file path")
    ap.add_argument("--engine", type=Path, default="./weights/best_fp16.engine", help="Output .engine path")
    ap.add_argument("--fp16", default = True, help="Enable FP16")
    ap.add_argument("--workspace", type=int, default=4096, help="Workspace size (MiB)")
    ap.add_argument(
        "--profile",
        type=str,
        default=None,
        help='Dynamic shape profile: "input:min:opt:max[,input2:min:opt:max]" e.g. images:1x3x640x640:4x3x640x640:8x3x640x640',
    )
    ap.add_argument("--verbose", action="store_true", help="TensorRT verbose logs")
    args = ap.parse_args()

    profile = parse_profile(args.profile) if args.profile else None

    build_engine(
        onnx_path=args.onnx,
        engine_path=args.engine,
        fp16=args.fp16,
        workspace_mib=args.workspace,
        profile=profile,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
