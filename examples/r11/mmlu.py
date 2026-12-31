"""One no-retry burst against a local r11 endpoint, with frozen SDK inputs."""

import argparse
import gzip
import json
import os
import runpy
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from urllib import request


def run(output, limit, check):
    root = Path(os.environ["R11_HOME"]).resolve()
    sys.path.insert(0, str(root / "tools/scripts"))
    import mmlu_scope

    sdk = root / "sdk"
    standard = mmlu_scope.verify(sdk)
    selected = standard["cases"][:limit]
    frozen = json.loads((sdk / "inputs/mmlu-quality018-r2/quality-request-plan.json").read_bytes())
    labels = json.loads((sdk / "inputs/verified-mmlu-quality-inputs.json").read_bytes())
    if len(frozen["requests"]) != 200 or len(labels["cases"]) != 200 or len(selected) != limit:
        raise ValueError("Unexpected MMLU-Pro size")
    scorer = runpy.run_path(str(sdk / "scorers/mmlu_pro_pyramidkv.py"))["extract_answer"]
    if check:
        print("Verified inputs and scorer", len(selected))
        return
    served_model = "hust-35b"
    base_url = "http://127.0.0.1:18313"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, mode=0o700)
    (output / "requests").mkdir(mode=0o700)
    (output / "sse").mkdir(mode=0o700)
    opener = request.build_opener(request.ProxyHandler({}))
    barrier = threading.Barrier(limit + 1, timeout=180)
    url = base_url.rstrip("/") + "/v1/chat/completions"
    results: list[dict | None] = [None] * limit

    def one(i: int) -> dict:
        label = labels["cases"][i]
        case_id = label["case_id"]
        body = dict(frozen["requests"][i])
        body["model"] = served_model
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        submit_ns = first_ns = end_ns = None
        contents: list[str] = []
        reasoning: list[str] = []
        usage = None
        finish = None
        done = False
        error = None
        http_status = None
        try:
            barrier.wait()
            submit_ns = time.monotonic_ns()
            req = request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=3600) as response:
                http_status = response.status
                with gzip.open(output / "sse" / f"{case_id}.gz", "xb") as raw:
                    for line in response:
                        raw.write(line)
                        if not line.startswith(b"data:"):
                            continue
                        datum = line[5:].strip()
                        if datum == b"[DONE]":
                            done = True
                            continue
                        event = json.loads(datum)
                        if event.get("error"):
                            raise RuntimeError("SSE error event")
                        if event.get("usage"):
                            usage = event["usage"]
                        for choice in event.get("choices", []):
                            delta = choice.get("delta") or {}
                            content = delta.get("content") or ""
                            if content:
                                if first_ns is None:
                                    first_ns = time.monotonic_ns()
                                contents.append(content)
                            reasoning.append(delta.get("reasoning_content") or "")
                            finish = choice.get("finish_reason") or finish
        except (
            OSError,
            HTTPException,
            RuntimeError,
            ValueError,
        ) as exc:  # Preserve every planned failure; never retry.
            error = type(exc).__name__ + ": " + str(exc)[:200]
        finally:
            end_ns = time.monotonic_ns()
        text = "".join(contents)
        extracted = scorer(text) if text else None
        valid_usage = isinstance(usage, dict) and type(usage.get("completion_tokens")) is int
        success = (
            error is None and http_status == 200 and done and finish is not None and valid_usage
        )
        row = {
            "case_id": case_id,
            "category": label["category"],
            "success": success,
            "http_status": http_status,
            "error": error,
            "finish_reason": finish,
            "usage": usage,
            "output": text,
            "reasoning": "".join(reasoning),
            "answer": extracted,
            "gold": label["answer"],
            "correct": bool(success and extracted == label["answer"]),
            "submitted_monotonic_ns": submit_ns,
            "first_content_monotonic_ns": first_ns,
            "completed_monotonic_ns": end_ns,
            "ttft_seconds": ((first_ns - submit_ns) / 1e9 if first_ns and submit_ns else None),
            "tpot_seconds": (
                (end_ns - first_ns) / 1e9 / (usage["completion_tokens"] - 1)
                if first_ns and valid_usage and usage["completion_tokens"] > 1
                else None
            ),
            "sse_file": f"sse/{case_id}.gz",
        }
        path = output / "requests" / f"{case_id}.json"
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        path.chmod(0o600)
        return row

    started_utc = datetime.now(UTC).isoformat()
    with ThreadPoolExecutor(max_workers=limit) as pool:
        futures = [pool.submit(one, i) for i in range(limit)]
        barrier.wait()
        for future in as_completed(futures):
            row = future.result()
            results[[case["case_id"] for case in selected].index(row["case_id"])] = row
    rows = [row for row in results if row is not None]
    starts = [row["submitted_monotonic_ns"] for row in rows if row["submitted_monotonic_ns"]]
    ends = [row["completed_monotonic_ns"] for row in rows if row["completed_monotonic_ns"]]
    total_tokens = sum(
        (row["usage"] or {}).get("completion_tokens", 0) for row in rows if row["success"]
    )
    wall = (max(ends) - min(starts)) / 1e9 if starts and ends else None
    summary = {
        "standard_id": "five-datasets-20261113-v1",
        "standard_sha256": mmlu_scope.PROTOCOL_SHA256,
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "planned": limit,
        "selection": "first frozen cases in standard order",
        "recorded": len(rows),
        "successful": sum(row["success"] for row in rows),
        "failed": sum(not row["success"] for row in rows),
        "length_stop": sum(row["finish_reason"] == "length" for row in rows),
        "correct": sum(row["correct"] for row in rows),
        "completion_tokens": total_tokens,
        "request_window_seconds": wall,
        "output_tokens_per_second": total_tokens / wall if wall else None,
        "ttft_count": sum(row["ttft_seconds"] is not None for row in rows),
        "ttft_mean_seconds": statistics.mean(
            row["ttft_seconds"] for row in rows if row["ttft_seconds"] is not None
        )
        if any(row["ttft_seconds"] is not None for row in rows)
        else None,
        "tpot_count": sum(row["tpot_seconds"] is not None for row in rows),
        "tpot_mean_seconds": statistics.mean(
            row["tpot_seconds"] for row in rows if row["tpot_seconds"] is not None
        )
        if any(row["tpot_seconds"] is not None for row in rows)
        else None,
    }
    for key in ("ttft", "tpot"):
        values = [row[key + "_seconds"] for row in rows if row[key + "_seconds"] is not None]
        if len(values) > 1:
            summary[key + "_p95_ms"] = (
                statistics.quantiles(values, n=100, method="inclusive")[94] * 1000
            )
    target = output / "run.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    target.chmod(0o600)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--short", action="store_true")
    p.add_argument("--check", action="store_true", help="Verify inputs without sending requests")
    args = p.parse_args()
    run(args.out, 36 if args.short else 200, args.check)
