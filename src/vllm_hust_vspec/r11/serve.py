"""Run the experimental Qwen3.5 TP2 configuration on the pinned r11 SDK."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .._version import __version__
from .overlay import prepare_overlay

RELEASE = "full-answer-b1-20261126-r11"

# This recipe applies only to the explicit r11 command. Ordinary vLLM
# launches keep their own configuration, including the default refill policy.
RECIPE = {
    # npugraph_ex cannot serialize standalone AOTAutograd binaries. Keep
    # vLLM's FX AOT cache and let Ascend compile/load the device graphs.
    "VLLM_USE_MEGA_AOT_ARTIFACT": "0",
    "HUST_VSPEC_R11_FX_CACHE": "1",
    "HUST_VSPEC_ENABLED": "1",
    "HUST_VSPEC_METHOD": "mtp",
    "HUST_VSPEC_ADAPTIVE_SPECULATION": "1",
    "HUST_VSPEC_ADAPTIVE_POLICY": "online",
    "HUST_VSPEC_ADAPTIVE_MIN_GAMMA": "2",
    "HUST_VSPEC_ADAPTIVE_MAX_GAMMA": "8",
    "HUST_VSPEC_ADAPTIVE_MAX_GAMMA_STEP": "2",
    "HUST_VSPEC_MTP_CANDIDATE_STRIDE": "2",
    "HUST_VSPEC_ADAPTIVE_ASYNC": "1",
    "HUST_VSPEC_ADAPTIVE_FULL_GRAPH": "1",
    "HUST_VSPEC_ADAPTIVE_TRACE": "0",
    "HUST_VSPEC_MAX_NUM_SEQS": "36",
    "HUST_VSPEC_ADAPTIVE_ARRIVAL_QUIET_MS": "7",
    "HUST_VSPEC_ADAPTIVE_ARRIVAL_MAX_WAIT_MS": "30",
    "HUST_VSPEC_ADAPTIVE_REFILL_BATCH": "2",
    "HUST_VSPEC_MTP_ASYNC_RUNTIME_SWITCH": "1",
    "HUST_VSPEC_R11_INITIAL_GAMMA": "6",
    "HUST_VSPEC_R11_MAX_GAMMA": "8",
    "HUST_VSPEC_R11_ADJACENT_WINDOW": "16",
    "HUST_VSPEC_R11_ROW_CAP": "1",
    "HUST_VSPEC_R11_EXPERT_NZ": "1",
    "HUST_VSPEC_R11_COMPACT_DRAFT": "1",
    "HUST_ISSUE18_Q35_COMPACT_BODY": "1",
    "HUST_ISSUE18_TARGET_GREEDY_LOCALREDUCE": "1",
    "HUST_ISSUE18_TARGET_GREEDY_FUSED_VOTE": "1",
    "HUST_ISSUE18_TARGET_GREEDY_LOCALREDUCE_VALIDATE": "0",
}


def _check_profile(sdk: Path, profile: dict) -> None:
    if profile["release"] != RELEASE or Path(profile["root"]).resolve() != sdk:
        raise ValueError("Expected the installed r11 deployment at --deployment")
    # Compare venv paths before resolving interpreter symlinks. The SDK would
    # otherwise re-exec its original launcher and silently lose the adapters.
    if Path(profile["python"]).absolute() != Path(sys.executable).absolute():
        raise ValueError(f"Run with the SDK interpreter {profile['python']}")
    if os.environ.get("VLLMHUST_ENGINE_BOOTSTRAPPED"):
        raise ValueError("Launch from a fresh shell outside the engine process")


def _adapt_graph(command: list[str], env: dict, sizes, bridges) -> None:
    def field(flag):
        if command.count(flag) != 1:
            raise ValueError(f"Invalid r11 launch option {flag}")
        return command.index(flag) + 1

    spec = field("--speculative-config")
    graph = field("--compilation-config")
    extra = field("--additional-config")
    options = json.loads(command[extra])
    config = json.loads(command[graph])
    if (
        command[field("--max-num-seqs")] != "36"
        or config.get("cudagraph_mode") != "FULL"
        or json.loads(command[spec]) != {"method": "mtp", "num_speculative_tokens": 2}
        or options.get("enable_shared_expert_dp")
        or options.get("betterscale_shared_expert_overlap")
    ):
        raise ValueError("Expected r11 FULL graphs, 36 execution seats and native MTP2")
    options["multistream_overlap_shared_expert"] = True
    config["cudagraph_capture_sizes"] = sorted(set(sizes) | set(bridges) | {3072})
    command[spec] = json.dumps({"method": "mtp", "num_speculative_tokens": 8})
    command[extra] = json.dumps(options)
    command[graph] = json.dumps(config)
    env.update(MTP_TOKENS="8", BETTERSCALE_CONTEXT_PARALLEL="0")


def _serve(sdk: Path, mods: Path, argv: list[str]) -> int:
    # Let the original r11 launcher verify the unmodified deployment, acquire
    # device leases and perform all admission checks. The overlay is private
    # to this invocation and precedes the SDK modules in the worker processes.
    sys.path[:0] = [str(sdk / "mods/correction"), str(sdk.parent / "tools/scripts")]
    import engine_entry
    import launch_corrected_timing
    import runtime_geometry
    import serve_frozen

    make_env = engine_entry.environment
    prepare = launch_corrected_timing.prepare
    apply = runtime_geometry.apply
    correction = mods / "correction"

    def environment(*args, **kwargs):
        env = make_env(*args, **kwargs)
        env.update(RECIPE)
        # Allow TP ranks to release Ascend resources inside r11's 60s drain
        # budget. The executor still escalates if a worker actually hangs.
        env.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "40")
        env["PYTHONPATH"] = str(mods) + os.pathsep + env["PYTHONPATH"]
        env["VLLM_PLUGINS"] += ",vspec"
        env["HUST_VSPEC_CAUSAL_CONV_SOURCE"] = str(
            mods / "hust_prefill_microflow/runtime/graphsafe_causal_conv1d.py"
        )
        return env

    def prepare_child(*args, **kwargs):
        command, env, original = prepare(*args, **kwargs)
        entry = "corrected_service_entry.py"
        if Path(command[1]).resolve() != sdk / "mods/correction" / entry:
            raise ValueError("Unexpected r11 service entry point")
        command[1] = str(correction / entry)
        env["PYTHONPATH"] = str(correction) + os.pathsep + env["PYTHONPATH"]
        return command, env, original

    def geometry(profile, command, env):
        result = apply(profile, command, env)
        if result is None:
            raise ValueError("Missing r11 runtime geometry")
        from betterscale.models import qwen35
        from betterscale.models.qwen35.count_policy import VERIFY_BRIDGES

        if not Path(qwen35.__file__).resolve().is_relative_to(mods):
            raise RuntimeError("Expected the private vSpec r11 adapter")
        _adapt_graph(command, env, qwen35.capture_sizes(36, 8), VERIFY_BRIDGES)
        result["experimental_vspec_override"] = {
            "plugin_version": __version__,
            "mtp_capacity": 8,
            "additional_decode_bins": sorted(VERIFY_BRIDGES),
            "experimental_native_shared_expert_overlap": True,
            "adaptive_candidates": [2, 4, 6, 8],
            "frozen_r11_geometry_preserved": False,
        }
        result["effective_command"] = list(command)
        return result

    engine_entry.environment = environment
    launch_corrected_timing.prepare = prepare_child
    runtime_geometry.apply = geometry
    try:
        return serve_frozen.main(argv)
    finally:
        engine_entry.environment = make_env
        launch_corrected_timing.prepare = prepare
        runtime_geometry.apply = apply


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use a fresh output directory. Extra service options are forwarded to r11.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--deployment", required=True, type=Path, help="Installed r11 sdk directory"
    )
    parser.add_argument("--out", required=True, type=Path, help="Run logs and private adapters")
    parser.add_argument("--cache", required=True, type=Path, help="Separate compiler cache")
    parser.add_argument("--model", required=True, type=Path, help="Local Qwen3.5-35B-A3B model")
    parser.add_argument("--physical-devices", required=True, help="Two physical NPU IDs")
    parser.add_argument("--dry-run", action="store_true", help="Verify and export a launch plan")
    args, extra = parser.parse_known_args(argv)
    sdk = args.deployment.resolve(strict=True)
    out = args.out.resolve()
    _check_profile(sdk, json.loads((sdk / "deployment.json").read_bytes()))
    if (out / "launch-command.json").exists():
        raise FileExistsError("Use a fresh --out directory")
    mods = prepare_overlay(sdk, out / "vspec-r11")
    service_args = [
        "--deployment",
        str(sdk),
        "--out",
        str(out),
        "--cache",
        str(args.cache),
        "--model",
        str(args.model),
        "--physical-devices",
        args.physical_devices,
    ]
    if args.dry_run:
        service_args.append("--dry-run")
    return _serve(sdk, mods, [*service_args, *extra])


if __name__ == "__main__":
    raise SystemExit(main())
