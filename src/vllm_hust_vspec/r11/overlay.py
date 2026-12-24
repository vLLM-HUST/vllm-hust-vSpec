"""Prepare the pinned Qwen3.5 r11 adapters without changing the installed SDK."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

# Paths are relative to the SDK. Keep the same ABI source location relative to
# mods/correction/pinned_metadata_signature.py so its native check remains intact.
_ABI = "abi-sources/vllm_ascend/worker/model_runner_v1.py.source"
_TREES = (
    "mods/betterscale/betterscale",
    "mods/microflow/hust_prefill_microflow",
    "mods/correction",
)
_SOURCE_SHA256 = "098bf94bea80d79de143b0beb2cd27e98e45880ddede82a58ead0bfe6ef7f9e8"
_PATCH_SHA256 = "0fe7fe1a578d9f68777ef202a8c37f9573f6dbb3a25c81709b9864dcc0073d8d"
_OVERLAY_SHA256 = "c4add714a93ecddd2eeaed8ad165935da5cedbcc9b4b5f97446f66d6d3beea05"


def _snapshot(root: Path) -> dict[str, bytes]:
    files = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected link in r11 sources: {rel}")
        if path.is_file():
            files[rel.as_posix()] = path.read_bytes()
    return files


def _verify(files: dict[str, bytes], expected: str, label: str) -> None:
    """Bind each POSIX path to its exact contents, independent of SDK location."""
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    if digest.hexdigest() != expected:
        raise ValueError(f"r11 {label} SHA256 mismatch: {digest.hexdigest()}")


def prepare_overlay(sdk: Path, dest: Path) -> Path:
    """Return the import root for a fresh, private copy of the adapted modules.

    The caller owns dest and must retain it for the lifetime of the service.
    Only the three adapter trees and the pinned runner ABI are needed here.
    """
    sdk = sdk.resolve(strict=True)
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    dest = dest.resolve()
    if dest.is_relative_to(sdk):
        raise ValueError("r11 overlay must be outside the installed SDK")

    sources = {_ABI: (sdk / _ABI).read_bytes()}
    for tree in _TREES:
        root = sdk / tree
        if root.resolve(strict=True) != root:
            raise ValueError(f"Unexpected r11 source directory: {tree}")
        for relative, data in _snapshot(root).items():
            sources[f"mods/{root.name}/{relative}"] = data
    _verify(sources, _SOURCE_SHA256, "SDK inputs")
    patches = _snapshot(Path(__file__).with_name("patches"))
    _verify(patches, _PATCH_SHA256, "patches")

    dest.mkdir(mode=0o700, parents=True)
    try:
        for relative, data in sources.items():
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "--fuzz=0", "--silent"],
            cwd=dest / "mods",
            input=b"".join(patches[name] for name in sorted(patches)),
            check=True,
        )
        _verify(_snapshot(dest), _OVERLAY_SHA256, "adapted sources")
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest / "mods"
