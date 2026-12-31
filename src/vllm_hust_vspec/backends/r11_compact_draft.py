"""Use a balanced 96K draft head on the admitted r11 greedy MTP path."""

import torch

from .mtp_active_head import BalancedCompactProposalHead, active_ids_for_shard


def install_compact_draft(runner):
    import torch_npu
    from vllm.distributed.parallel_state import get_tp_group

    proposer = runner.drafter
    draft = proposer.model
    head = draft.lm_head
    weight = head.weight
    group = get_tp_group()
    processor = draft.logits_processor
    vocab_size, active_size = 248320, 98304
    if (
        proposer.method != "mtp"
        or not getattr(proposer, "_betterscale_draft_greedy", False)
        or group.world_size != 2
        or head.num_org_embeddings_per_partition != vocab_size // 2
        or weight.shape[0] != vocab_size // 2
        or weight.dtype != torch.bfloat16
        or processor.org_vocab_size != vocab_size
        or draft is runner.model
    ):
        raise RuntimeError("Unexpected r11 MTP draft, weight, or vocabulary layout")

    rank = group.rank_in_group
    bias = getattr(head, "bias", None)
    compact = BalancedCompactProposalHead(
        weight,
        bias,
        vocab_size,
        active_size,
        rank,
        group,
        scale=processor.scale,
        soft_cap=processor.soft_cap,
    )
    compact.validate_against_full_target_rows(weight, bias, rank)
    weight_format = torch_npu.get_npu_format(weight)
    if torch_npu.get_npu_format(compact.weight) != weight_format:
        compact.weight = torch_npu.npu_format_cast(compact.weight, weight_format)

    from vllm_hust_vspec._vendor.operators.proposal_vote import kernel

    if compact.soft_cap is not None or compact.scale != 1:
        raise RuntimeError("Fused draft voting requires the unscaled Qwen3.5 draft head")
    with torch.inference_mode(False):
        counter = torch.zeros(8193, dtype=torch.int32, device=weight.device)

    def fuse_vote(values, indices):
        packed = kernel.pack(values, indices, compact.ids)
        return kernel.unpack(group.all_gather(packed, dim=0), counter)

    def propose(hidden, sampling_metadata=None):
        logits = torch.nn.functional.linear(hidden, compact.weight, compact.bias)
        values, indices = logits.max(dim=-1)
        return fuse_vote(values, indices), None

    # Check the actual projection, collectives, and ID remapping on both devices.
    hidden = torch.zeros((3, weight.shape[1]), device=weight.device, dtype=weight.dtype)
    hidden[1, 0] = 1
    hidden[2, 1] = -1
    reference = group.all_gather(draft.compute_logits(hidden), dim=-1)
    ids = torch.tensor(
        active_ids_for_shard(vocab_size, active_size, 0, vocab_size),
        device=weight.device,
        dtype=torch.int64,
    )
    expected = ids[reference.index_select(-1, ids).argmax(-1)]
    actual, _ = propose(hidden)
    if not torch.equal(actual, expected):
        raise RuntimeError("Compact draft differs from original logits over the same 96K IDs")

    # Check the same 49 ordered special-score pairs against the original device vote.
    edges = [float("-inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")]
    pairs = [(a, b) for a in edges for b in edges]
    scores = torch.tensor([pair[rank] for pair in pairs], device=weight.device, dtype=weight.dtype)
    local_rows = torch.arange(scores.numel(), device=weight.device)
    tokens = compact.ids[local_rows]
    packed = torch.stack((scores.float(), tokens.float()), dim=-1)
    original = group.all_gather(packed, dim=-1).reshape(-1, 2, 2)
    winner = original[:, :, 0].argmax(-1, keepdim=True)
    expected_ids = original[:, :, 1].gather(1, winner).squeeze(1).to(torch.int64)
    observed_ids = fuse_vote(scores, local_rows)
    mismatches = (observed_ids != expected_ids).nonzero().flatten().tolist()
    if mismatches:
        raise RuntimeError(
            f"Draft vote parity failed at score pairs {[pairs[i] for i in mismatches]}"
        )
    print(f"[r11-rank-major] rank={rank} score_pairs={len(pairs)} parity=True", flush=True)

    proposer.compute_draft_token_ids = propose
    print(
        f"[r11-compact-draft] rank={rank} size={active_size} full_target={vocab_size} "
        "parity=True vote=single_collective",
        flush=True,
    )
