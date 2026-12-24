"""CPU-only checks for the r11 adaptive scheduler and its opt-in boundaries."""

from types import SimpleNamespace

import pytest

from vllm_hust_vspec.adaptive.adjacent_trial import AdjacentTrial
from vllm_hust_vspec.adaptive.runtime import (
    _online_initial_gamma,
    _scheduler_frame_has_prefill,
    _update_async_next_frame_gamma,
)

DEPTHS = (2, 4, 6, 8)


def _feedback(trial, rows, depth, tokens, count):
    for _ in range(count):
        trial.observe(rows, depth, tokens, latency_ms=10)
    return trial.choose(rows, depth, DEPTHS)


def _start_probe(rows=36, depth=6):
    trial = AdjacentTrial(window=8, margin=0.05, stride=2)
    assert trial.choose(rows, depth, DEPTHS) == (depth, "batch_reset")
    # Two in-flight completions precede four stable windows.
    challenger = {6: 4, 4: 6}[depth]
    assert _feedback(trial, rows, depth, 100, 34) == (challenger, "probe_start")
    return trial


def test_load_change_aborts_trial_and_discards_stale_feedback():
    trial = _start_probe()
    assert trial.choose(35, 4, DEPTHS) == (6, "batch_reset")
    assert trial.aborts == 1
    trial.observe(36, 6, 999, 1)
    trial.observe(35, 4, 999, 1)
    assert _feedback(trial, 35, 6, 100, 2) == (6, "baseline")
    assert not trial.samples
    assert trial.choose(24, 6, DEPTHS) == (4, "batch_reset")
    assert trial.drains == 1


def test_early_return_needs_half_a_window_and_cannot_promote():
    trial = _start_probe()
    assert _feedback(trial, 36, 4, 60, 5) == (4, "probe")
    assert _feedback(trial, 36, 4, 60, 1) == (6, "early_return")
    assert trial.early_returns == 1 and trial.promotions == 0


@pytest.mark.parametrize("after, expected", [(100, (4, "promote")), (118, (6, "retain"))])
def test_challenger_must_beat_both_baselines(after, expected):
    trial = _start_probe()
    assert _feedback(trial, 36, 4, 120, 10) == (6, "probe_return")
    assert _feedback(trial, 36, 6, after, 10) == expected


def test_small_batch_requires_two_wins_before_raising_depth():
    trial = _start_probe(rows=8, depth=4)
    assert _feedback(trial, 8, 6, 120, 10) == (4, "probe_return")
    assert _feedback(trial, 8, 4, 100, 10) == (4, "repeat_small_win")
    assert _feedback(trial, 8, 4, 100, 18) == (6, "probe_start")
    assert _feedback(trial, 8, 6, 120, 10) == (4, "probe_return")
    assert _feedback(trial, 8, 4, 100, 10) == (6, "promote")


def test_r11_starting_depth_is_opt_in_and_mtp_only(monkeypatch):
    monkeypatch.delenv("HUST_VSPEC_EVEN_ROUND_ENABLE", raising=False)
    monkeypatch.delenv("HUST_VSPEC_R11_INITIAL_GAMMA", raising=False)
    assert _online_initial_gamma("mtp", 2, 8) == 4
    monkeypatch.setenv("HUST_VSPEC_R11_INITIAL_GAMMA", "6")
    assert _online_initial_gamma("mtp", 2, 8) == 6
    assert _online_initial_gamma("eagle3", 2, 8) == 5
    with pytest.raises(ValueError):
        _online_initial_gamma("mtp", 2, 4)


def test_async_anchor_update_preserves_legacy_frames_and_prefill():
    decode = SimpleNamespace(spec_token_ids=[-1] * 4)
    prompt = SimpleNamespace(spec_token_ids=[], is_prefill_chunk=True)
    scheduler = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        num_spec_tokens=6,
        requests={"a": decode, "b": prompt},
        _spec_token_placeholders=decode.spec_token_ids,
    )
    frame = SimpleNamespace(
        num_scheduled_tokens={"a": 5, "b": 8},
        scheduled_new_reqs=[],
        scheduled_spec_decode_tokens={"a": [1, 2, 3, 4]},
    )
    assert _scheduler_frame_has_prefill(frame)
    _update_async_next_frame_gamma(scheduler, frame, 6)
    assert len(decode.spec_token_ids) == 4
    _update_async_next_frame_gamma(scheduler, frame, 6, scheduled_gamma=4)
    assert decode.spec_token_ids == [-1] * 6
    assert prompt.spec_token_ids == []
    assert frame.scheduled_spec_decode_tokens == {"a": [1, 2, 3, 4]}
    frame.num_scheduled_tokens = {"a": 1}
    frame.scheduled_spec_decode_tokens = {}
    assert not _scheduler_frame_has_prefill(frame)
