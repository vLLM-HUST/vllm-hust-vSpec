"""One-time, inference-only expert layout conversion on the r11 TP2 worker."""

import torch


def _check_gmm(nd, nz):
    import torch_npu

    # Verify both evenly and sparsely routed inputs. No global RNG use.
    experts, width, _ = nd.shape
    for sparse in (False, True):
        rows = 288 if sparse else 1296
        ids = torch.arange(rows, dtype=torch.int64)
        if sparse:
            ids = (ids % 19) * 5
        counts = torch.bincount(ids % experts, minlength=experts).to(nd.device)
        x = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)
        x = ((x % 251 - 125).float() / 128).to(device=nd.device, dtype=nd.dtype)

        def mul(w, x=x, counts=counts):
            return torch_npu.npu_grouped_matmul(
                x=[x],
                weight=[w],
                bias=None,
                split_item=2,
                group_type=0,
                group_list_type=1,
                group_list=counts,
            )[0]

        a, b = mul(nd), mul(nz)
        if not torch.equal(a.view(torch.int16), b.view(torch.int16)) or not torch.isfinite(b).all():
            raise RuntimeError(f"Expert GMM changed BF16 outputs at {nd.shape}, sparse={sparse}")


def _convert(param, check_outputs):
    import torch_npu

    source = param.data
    if (
        source.dtype != torch.bfloat16
        or not source.is_contiguous()
        or torch_npu.get_npu_format(source) not in (0, 2)
    ):
        raise RuntimeError(
            f"Expected dense BF16 experts, got {source.dtype}, {torch_npu.get_npu_format(source)}"
        )
    nz = torch_npu.npu_format_cast(source, 29)
    restored = torch_npu.npu_format_cast(nz, 2)
    if torch_npu.get_npu_format(nz) != 29 or not torch.equal(
        source.view(torch.int16), restored.view(torch.int16)
    ):
        raise RuntimeError("Expert weight BF16 roundtrip check failed")
    if check_outputs:
        _check_gmm(source, nz)
    param.data = nz


@torch.no_grad()
def install_expert_layout(runner):
    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    if group.world_size != 2:
        raise RuntimeError("Expected tensor parallelism 2")
    seen = set()
    for role, model, expected in (("target", runner.model, 40), ("draft", runner.drafter.model, 1)):
        owners = [
            m for m in model.modules() if getattr(m, "ascend_shared_experts", None) is not None
        ]
        if len(owners) != expected or not all(
            m.ascend_shared_experts.multistream_overlap for m in owners
        ):
            raise RuntimeError(
                f"Native overlap inactive for {role}: found {len(owners)} shared expert owners"
            )
        print(
            f"[r11-overlap] rank={group.rank_in_group} role={role} "
            f"owners={len(owners)} active=True",
            flush=True,
        )
        banks = [
            m
            for m in model.modules()
            if "w13_weight" in m._parameters and "w2_weight" in m._parameters
        ]
        if len(banks) != expected:
            raise RuntimeError(f"Unexpected {role} expert bank count: {len(banks)}")
        for i, bank in enumerate(banks):
            up, down = bank.w13_weight, bank.w2_weight
            shape = (tuple(up.shape), tuple(down.shape))
            if shape not in (
                ((256, 2048, 512), (256, 256, 2048)),
                ((128, 2048, 1024), (128, 512, 2048)),
            ):
                raise RuntimeError(f"Unknown {role} expert dimensions: {shape}")
            for param in (up, down):
                if id(param) in seen:
                    raise RuntimeError("Shared expert weights are not supported")
                seen.add(id(param))
                _convert(param, i in (0, len(banks) - 1))
        print(
            f"[r11-expert-layout] rank={group.rank_in_group} role={role} banks={len(banks)} "
            f"shape={shape} format=29 weight_bits_exact=True edge_gmm_exact=True",
            flush=True,
        )
