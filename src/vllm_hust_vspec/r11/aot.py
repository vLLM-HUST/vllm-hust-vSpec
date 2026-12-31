"""Keep r11's FX AOT cache portable between vSpec worker processes."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .._version import __version__
from .overlay import _OVERLAY_SHA256

_KEY = "vspec_r11_gated_norm_v1"


def _calls(module, wrappers):
    for child in module.modules():
        if hasattr(child, "graph"):
            for node in child.graph.nodes:
                if node.op == "call_function" and node.target in wrappers:
                    yield child, node


def _bind_codec(codec, table, wrappers, kernels):
    # GraphPickler retains node metadata but the two integer indices in
    # Triton wrapper calls are meaningful only inside the tracing process.
    encode = codec.serialize_graph_module
    decode = codec.deserialize_graph_module

    @classmethod
    def serialize(cls, graph_module):
        tagged = []
        try:
            for _, node in _calls(graph_module, wrappers):
                kernel = table.get_kernel(node.kwargs["kernel_idx"])
                index = next((i for i, fn in enumerate(kernels) if kernel is fn), None)
                if index is None or _KEY in node.meta:
                    raise ValueError("Unexpected Triton kernel or metadata in r11 AOT graph")
                args = table.get_constant_args(node.kwargs["constant_args_idx"])
                node.meta[_KEY] = (index, args)
                tagged.append(node)
            return encode(graph_module)
        finally:
            for node in tagged:
                del node.meta[_KEY]

    @classmethod
    def deserialize(cls, data, fake_mode):
        graph_module = decode(data, fake_mode)
        changed = set()
        for child, node in _calls(graph_module, wrappers):
            # Reject old entries rather than using an unrelated process-local
            # kernel. vLLM treats a failed load as a cache miss and retraces.
            if _KEY not in node.meta:
                raise ValueError("Missing r11 Triton binding in cached AOT graph")
            index, args = node.meta.pop(_KEY)
            if (
                type(index) is not int
                or not 0 <= index < len(kernels)
                or not isinstance(args, dict)
            ):
                raise ValueError("Invalid r11 Triton binding in cached AOT graph")
            node.kwargs = dict(
                node.kwargs,
                kernel_idx=table.add_kernel(kernels[index]),
                constant_args_idx=table.add_constant_args(args),
            )
            changed.add(child)
        for child in changed:
            child.recompile()
        return graph_module

    codec.serialize_graph_module = serialize
    codec.deserialize_graph_module = deserialize


def install() -> None:
    """Install once in each explicitly opted-in r11 process before tracing."""
    from vllm import envs

    if not envs.VLLM_USE_AOT_COMPILE or envs.VLLM_DISABLE_COMPILE_CACHE:
        return
    from torch._higher_order_ops import triton_kernel_wrap as triton
    from vllm.compilation import caching
    from vllm_ascend.ops.triton import layernorm_gated

    from .serve import RECIPE

    codec = caching.VllmSerializableFunction
    if getattr(codec, "_vspec_r11_fx_cache", False):
        return
    # The pinned r11 backbone traces the gated RMSNorm JIT function beneath
    # two heuristics wrappers. Never import a kernel by name from cache data.
    norm = layernorm_gated._layer_norm_fwd_1pass_kernel_npu
    kernels = (norm, norm.fn, norm.fn.fn)
    wrappers = (triton.triton_kernel_wrapper_mutation, triton.triton_kernel_wrapper_functional)
    factors = caching.aot_compile_hash_factors
    norm_hash = hashlib.sha256(Path(layernorm_gated.__file__).read_bytes()).hexdigest()

    def r11_factors(vllm_config):
        # vLLM's key does not cover the vSpec recipe or the Triton kernel.
        return [
            *factors(vllm_config),
            _KEY,
            __version__,
            _OVERLAY_SHA256,
            norm_hash,
            repr(sorted(RECIPE.items())),
        ]

    _bind_codec(codec, triton.kernel_side_table, wrappers, kernels)
    caching.aot_compile_hash_factors = r11_factors
    codec._vspec_r11_fx_cache = True
