"""Exercise r11 cache binding without importing the hardware stack in CI."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from vllm_hust_vspec.r11 import aot, serve


class Graph:
    def __init__(self, *nodes):
        self.graph = SimpleNamespace(nodes=nodes)
        self.compiles = 0

    def modules(self):
        return [self]

    def recompile(self):
        self.compiles += 1


class Table:
    def __init__(self, kernel, args):
        self.kernels = [kernel]
        self.args = [args]

    def get_kernel(self, i):
        return self.kernels[i]

    def get_constant_args(self, i):
        return self.args[i]

    def add_kernel(self, kernel):
        if kernel not in self.kernels:
            self.kernels.append(kernel)
        return self.kernels.index(kernel)

    def add_constant_args(self, args):
        self.args.append(args)
        return len(self.args) - 1


def node(index=0):
    return SimpleNamespace(
        op="call_function",
        target="triton",
        meta={"unrelated": True},
        kwargs=dict(kernel_idx=0, constant_args_idx=index, grid=[(1, 1, 1)]),
    )


def codec(table, *, encode=deepcopy):
    class Codec:
        serialize_graph_module = staticmethod(encode)

        @staticmethod
        def deserialize_graph_module(data, fake_mode):
            return deepcopy(data)

    aot._bind_codec(Codec, table, ("triton",), ("jit",))
    return Codec


def test_r11_selects_fx_aot_without_turning_off_compilation_or_caches():
    assert serve.RECIPE["VLLM_USE_MEGA_AOT_ARTIFACT"] == "0"
    assert serve.RECIPE["HUST_VSPEC_R11_FX_CACHE"] == "1"
    assert "VLLM_DISABLE_COMPILE_CACHE" not in serve.RECIPE
    assert "VLLM_USE_AOT_COMPILE" not in serve.RECIPE


def test_fresh_worker_rebinds_each_call_and_preserves_existing_entries():
    source = Table("jit", {"N": 128})
    source.add_constant_args({"N": 256})
    graph = Graph(node(), node(1))
    saved = codec(source).serialize_graph_module(graph)
    assert all(n.meta == {"unrelated": True} for n in graph.graph.nodes)
    assert graph.compiles == 0

    worker = Table("other", {"unrelated": True})
    loaded = codec(worker).deserialize_graph_module(saved, None)
    assert worker.kernels == ["other", "jit"]
    assert worker.args == [{"unrelated": True}, {"N": 128}, {"N": 256}]
    assert loaded.compiles == 1
    for i, call in enumerate(loaded.graph.nodes, 1):
        assert call.kwargs == dict(kernel_idx=1, constant_args_idx=i, grid=[(1, 1, 1)])
        assert call.meta == {"unrelated": True}


def test_graph_without_triton_passes_through():
    worker = Table("other", {})
    adapter = codec(worker)
    saved = adapter.serialize_graph_module(Graph())
    assert adapter.deserialize_graph_module(saved, None).compiles == 0
    assert len(worker.args) == 1


def test_unknown_kernel_and_unbound_cache_fail_closed():
    adapter = codec(Table("other", {}))
    with pytest.raises(ValueError, match="Unexpected Triton"):
        adapter.serialize_graph_module(Graph(node()))
    with pytest.raises(ValueError, match="Missing r11"):
        adapter.deserialize_graph_module(Graph(node()), None)


def test_serialization_failure_leaves_live_graph_unmodified():
    def fail(graph):
        raise RuntimeError("save failed")

    graph = Graph(node())
    with pytest.raises(RuntimeError, match="save failed"):
        codec(Table("jit", {}), encode=fail).serialize_graph_module(graph)
    assert graph.graph.nodes[0].meta == {"unrelated": True}


def test_fx_pickler_preserves_binding_and_refreshes_executable_code():
    torch = pytest.importorskip("torch")
    from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_mutation
    from torch._subclasses import FakeTensorMode
    from torch.fx._graph_pickler import GraphPickler, Options

    def fx_codec(table):
        class Codec:
            @staticmethod
            def serialize_graph_module(module):
                return GraphPickler.dumps(module, Options(ops_filter=None))

            deserialize_graph_module = staticmethod(GraphPickler.loads)

        aot._bind_codec(Codec, table, (triton_kernel_wrapper_mutation,), ("jit",))
        return Codec

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.call_function(
        triton_kernel_wrapper_mutation,
        kwargs=dict(node().kwargs, kwargs={"X": x}, tma_descriptor_metadata={}),
    )
    graph.output(x)
    module = torch.fx.GraphModule({}, graph)
    data = fx_codec(Table("jit", {"N": 128})).serialize_graph_module(module)
    worker = Table("other", {})
    restored = fx_codec(worker).deserialize_graph_module(data, FakeTensorMode())
    restored.graph.lint()
    assert "kernel_idx = 1" in restored.code
    assert "constant_args_idx = 1" in restored.code
    assert worker.args == [{}, {"N": 128}]
