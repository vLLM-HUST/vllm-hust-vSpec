import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_hust_vspec.r11 import overlay, serve


@pytest.mark.parametrize(("provided", "expected"), [(None, "40"), ("17", "17")])
def test_r11_worker_shutdown_grace(monkeypatch, tmp_path, provided, expected):
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"

    def make_env():
        env = {"PYTHONPATH": "", "VLLM_PLUGINS": "ascend"}
        if provided is not None:
            env[key] = provided
        return env

    engine = SimpleNamespace(environment=make_env)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name, module in {
        "engine_entry": engine,
        "launch_corrected_timing": SimpleNamespace(prepare=None),
        "runtime_geometry": SimpleNamespace(apply=None),
        "serve_frozen": SimpleNamespace(main=lambda argv: engine.environment()[key]),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    assert serve._serve(tmp_path, tmp_path / "mods", []) == expected
    assert engine.environment is make_env


def test_wheel_supplies_exact_adapter_patches():
    patches = overlay._snapshot(Path(overlay.__file__).with_name("patches"))
    assert set(patches) == {"betterscale.patch", "correction.patch", "microflow.patch"}
    overlay._verify(patches, overlay._PATCH_SHA256, "patches")
    patches["correction.patch"] += b"extra"
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        overlay._verify(patches, overlay._PATCH_SHA256, "patches")


def test_overlay_keeps_existing_and_sdk_files_untouched(tmp_path):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    occupied = tmp_path / "run"
    occupied.mkdir()
    with pytest.raises(FileExistsError):
        overlay.prepare_overlay(sdk, occupied)
    with pytest.raises(ValueError, match="outside"):
        overlay.prepare_overlay(sdk, sdk / "output")
    assert occupied.is_dir()
    assert not list(sdk.iterdir())


def test_wrong_sdk_inputs_fail_before_writing(tmp_path):
    sdk = tmp_path / "sdk"
    abi = sdk / overlay._ABI
    abi.parent.mkdir(parents=True)
    abi.write_bytes(b"not the pinned ABI")
    for path in overlay._TREES:
        (sdk / path).mkdir(parents=True)
    with pytest.raises(ValueError, match="SDK inputs"):
        overlay.prepare_overlay(sdk, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_r11_rejects_other_interpreters_and_releases(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLMHUST_ENGINE_BOOTSTRAPPED", raising=False)
    profile = dict(root=str(tmp_path), python=sys.executable, release=serve.RELEASE)
    serve._check_profile(tmp_path, profile)
    with pytest.raises(ValueError, match="interpreter"):
        serve._check_profile(tmp_path, dict(profile, python=str(tmp_path / "python")))
    with pytest.raises(ValueError, match="r11 deployment"):
        serve._check_profile(tmp_path, dict(profile, release="r8"))


def test_native_plan_extended_only_for_the_r11_command():
    cmd = [
        "--max-num-seqs",
        "36",
        "--speculative-config",
        json.dumps(dict(method="mtp", num_speculative_tokens=2)),
        "--compilation-config",
        json.dumps(dict(cudagraph_mode="FULL")),
        "--additional-config",
        json.dumps(dict(state_resident_seats=54)),
    ]
    env = {}
    serve._adapt_graph(cmd, env, [9, 36, 324, 4096], [20, 36])
    assert json.loads(cmd[3]) == {"method": "mtp", "num_speculative_tokens": 8}
    assert json.loads(cmd[5])["cudagraph_capture_sizes"] == [9, 20, 36, 324, 3072, 4096]
    assert json.loads(cmd[7]) == {
        "multistream_overlap_shared_expert": True,
        "state_resident_seats": 54,
    }
    assert env == {"MTP_TOKENS": "8", "BETTERSCALE_CONTEXT_PARALLEL": "0"}
    assert serve.RECIPE["HUST_VSPEC_R11_INITIAL_GAMMA"] == "6"
    assert serve.RECIPE["HUST_VSPEC_ADAPTIVE_REFILL_BATCH"] == "2"
    with pytest.raises(ValueError, match="native MTP2"):
        serve._adapt_graph(cmd, env, [], [])
