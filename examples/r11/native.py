"""Build one fixed-depth r11 comparison in a private directory."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from vllm_hust_vspec.r11.overlay import prepare_overlay
from vllm_hust_vspec.r11.serve import _check_profile


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--depth", choices=(4, 6, 8), required=True, type=int)
    p.add_argument("--deployment", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args, forwarded = p.parse_known_args()
    sdk, out, depth = args.deployment.resolve(), args.out.resolve(), args.depth
    _check_profile(sdk, json.loads((sdk / "deployment.json").read_bytes()))
    if out.exists():
        raise FileExistsError(out)
    if any(k.startswith(("HUST_VSPEC_", "HUST_ISSUE18_")) for k in os.environ):
        raise ValueError("Use a clean shell for the native comparison")
    mods = prepare_overlay(sdk, out / "fixed-depth")
    patch = Path(__file__).with_name("native-depth.patch").read_bytes()
    if (
        hashlib.sha256(patch).hexdigest()
        != "e49be5231ec86e7f5309f392de2fa05a4562c4d34f8a2d932eb05140679f90c5"
    ):
        raise ValueError("Unexpected native adapter patch")
    subprocess.run(
        ["patch", "-p1", "--batch", "--forward", "--fuzz=0", "--silent"],
        input=patch,
        cwd=mods,
        check=True,
    )

    sys.path[:0] = [str(sdk / "mods/correction"), str(sdk.parent / "tools/scripts")]
    import engine_entry
    import launch_corrected_timing
    import runtime_geometry
    import serve_frozen

    make_env = engine_entry.environment
    prepare = launch_corrected_timing.prepare
    apply = runtime_geometry.apply
    if depth in (6, 8):
        sys.path.insert(0, str(mods))
    if depth == 8:
        os.environ["HUST_VSPEC_CAUSAL_CONV_SOURCE"] = str(
            mods / "hust_prefill_microflow/runtime/graphsafe_causal_conv1d.py"
        )

    def environment(*a, **kw):
        env = make_env(*a, **kw)
        if depth in (6, 8):
            env["PYTHONPATH"] = str(mods) + os.pathsep + env["PYTHONPATH"]
        return env

    def child(*a, **kw):
        command, env, original = prepare(*a, **kw)
        entry = "corrected_service_entry.py"
        if Path(command[1]).resolve() != sdk / "mods/correction" / entry:
            raise ValueError("Unexpected r11 launcher")
        command[1] = str(mods / "correction" / entry)
        env["PYTHONPATH"] = str(mods / "correction") + os.pathsep + env["PYTHONPATH"]
        return command, env, original

    def geometry(profile, command, env):
        result = apply(profile, command, env)
        from betterscale.models.qwen35 import capture_sizes

        i = command.index("--speculative-config") + 1
        j = command.index("--compilation-config") + 1
        graph = json.loads(command[j])
        if (
            not result
            or command[command.index("--max-num-seqs") + 1] != "36"
            or graph["cudagraph_mode"] != "FULL"
            or json.loads(command[i]) != {"method": "mtp", "num_speculative_tokens": 2}
            or "vspec" in env["VLLM_PLUGINS"].split(",")
            or env.get("HUST_VSPEC_ENABLED") == "1"
        ):
            raise ValueError("Expected native r11 MTP2 profile and 36 execution seats")
        sizes = set(capture_sizes(36, depth))
        if depth == 8:
            if not env.get("HUST_VSPEC_CAUSAL_CONV_SOURCE"):
                raise ValueError("Missing graph-safe convolution")
            sizes.add(3072)
        else:
            env.pop("HUST_R10_MIXED_CAPTURE", None)
        graph["cudagraph_capture_sizes"] = sorted(sizes)
        command[i] = json.dumps({"method": "mtp", "num_speculative_tokens": depth})
        command[j] = json.dumps(graph)
        env.update(MTP_TOKENS=str(depth), BETTERSCALE_CONTEXT_PARALLEL="0")
        result["experimental_native_depth_override"] = {
            "mtp_tokens": depth,
            "max_num_seqs": 36,
            "frozen_r11_geometry_preserved": False,
        }
        result["effective_command"] = list(command)
        return result

    engine_entry.environment = environment
    launch_corrected_timing.prepare = child
    runtime_geometry.apply = geometry
    return serve_frozen.main(["--deployment", str(sdk), "--out", str(out), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
