"""Recompute throughput and two-round mean TTFT and TPOT from the redacted summaries."""

import hashlib
import json
import math
from pathlib import Path

DATA_SHA256 = "c455073447130395fdc037899518e091f23d3d7b1a1422734811a4fd49784575"
METHODS = ("vSpec", "MTP4", "MTP6", "MTP8")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def recompute(data):
    rows = data["rounds"]
    require(len(rows) == 33, "Unexpected number of rounds")
    require(len({row["receipt_sha256"] for row in rows}) == 33, "Repeated receipts")
    for dataset, plan in data["datasets"].items():
        rates = {}
        latency = {"ttft": {}, "tpot": {}}
        summary = data["full_summary"][dataset]
        for stage in ("short", "full"):
            n = plan[stage + "_cases"]
            cohort = [r for r in rows if (r["dataset"], r["stage"]) == (dataset, stage)]
            require(
                len({r.get("case_order_sha256") for r in cohort}) == 1,
                "Case order differs",
            )
            for method in METHODS:
                group = [r for r in cohort if r["method"] == method]
                if stage == "short":
                    repeated = dataset == "FrontierScience" and method == "vSpec"
                else:
                    repeated = dataset == "MMLU-Pro" or method in ("vSpec", "MTP4")
                require(
                    sorted(r["round"] for r in group) == ([1, 2] if repeated else [1]),
                    "Missing or duplicate round",
                )
                for r in group:
                    require(
                        r["successful"] == r["n"] == n
                        and r["tokens"] > 0
                        and r["wall_s"] > 0,
                        "Incomplete run",
                    )
                    require(
                        math.isclose(r["tokens"] / r["wall_s"], r["tps"]),
                        "Round rate mismatch",
                    )
                    if stage == "short" and dataset != "MMLU-Pro":
                        require(r["score"] is None, "Unexpected short-run score")
                        continue
                    tracks = list(r["score"].values())
                    require(
                        sum(t["total"] for t in tracks) == n,
                        "Score denominator differs",
                    )
                    for t in tracks:
                        require(
                            0
                            <= t["correct"]
                            <= t["total"] - t["unresolved"]
                            <= t["total"],
                            "Score out of range",
                        )
                if stage == "full":
                    if method in ("MTP4", "vSpec"):
                        for metric, means in latency.items():
                            values = [r[f"{metric}_mean_ms"] for r in group]
                            require(
                                all(math.isfinite(t) and t > 0 for t in values),
                                f"Invalid mean {metric.upper()}",
                            )
                            means[method] = sum(values) / len(values)
                    rates[method] = sum(r["tokens"] for r in group) / sum(
                        r["wall_s"] for r in group
                    )
                    require(
                        summary[method]["rounds"] == len(group), "Round count differs"
                    )
                    require(
                        math.isclose(rates[method], summary[method]["tps"]),
                        "Pooled rate mismatch",
                    )
        print(dataset, f"vSpec {rates['vSpec']:.2f} token/s")
        for metric, means in latency.items():
            unit = "ms" if metric == "ttft" else "ms/token"
            baseline = means["MTP4"]
            delta = means["vSpec"] - baseline
            print(
                f"  Mean {metric.upper()} ({unit}): MTP4 {baseline:.2f}, "
                f"vSpec {means['vSpec']:.2f}, change {delta:+.2f} ({delta / baseline:+.2%})"
            )
        for method in METHODS[1:]:
            ratio = rates["vSpec"] / rates[method]
            require(
                math.isclose(ratio, summary[method]["vspec_over_native"]),
                "Speed ratio differs",
            )
            print(
                f"  {method} {rates[method]:.2f} token/s, vSpec / {method} = {ratio:.3f}x"
            )


if __name__ == "__main__":
    raw = Path(__file__).with_name("results.json").read_bytes().replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(raw).hexdigest() == DATA_SHA256, "Unexpected results.json digest"
    )
    recompute(json.loads(raw))
