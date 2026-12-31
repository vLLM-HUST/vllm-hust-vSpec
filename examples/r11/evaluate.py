"""One local FrontierScience or HLE run, backed by the pinned r11 clients."""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from statistics import quantiles

JUDGE_JSON_SUFFIX = """

Return exactly one JSON object with exactly these fields: extracted_final_answer
(string), reasoning (string, at most 512 characters), correct ("yes" or "no"),
confidence (integer 0 through 100), strict (the JSON boolean true). Do not output
Markdown or any text outside the JSON object.
""".strip()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def prepare(args, client):
    from dataset_contract import DATASETS, sha

    for track, (_, expected) in DATASETS[args.dataset]["parts"].items():
        if sha(args.assets / track / "test.jsonl") != expected:
            raise ValueError(f"Unexpected source for {track}")
    config = args.plan.with_name(args.plan.name + "-configs")
    config.mkdir(parents=True, exist_ok=False)
    for stage in ("solver", "judge"):
        fs_judge = stage == "judge" and args.dataset == "frontier"
        settings = {
            "base_url": "http://127.0.0.1:18196" if fs_judge else "http://127.0.0.1:18313",
            "model": "vspec-eval-judge" if fs_judge else "hust-35b",
            "model_artifact": str(args.model.resolve(strict=True)),
            "api_key_env": None,
            "concurrency": 16,
            "timeout": 1800,
            "request": {
                "temperature": 0,
                "seed": 17,
                "max_tokens": 16384 if stage == "solver" else 8192,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        }
        if stage == "judge":
            settings["scoring_policy"] = "mmlu_extract_first" if fs_judge else "strict_json"
        write(config / f"{stage}.json", settings)
    client.prepare(
        argparse.Namespace(
            assets=str(args.assets),
            output=str(args.plan),
            subset=["gold", "revision"],
            modality="all",
            solver_config=str(config / "solver.json"),
            judge_config=str(config / "judge.json"),
            solver_runtime_contract=None,
            judge_runtime_contract=None,
        )
    )


def select(dataset, tasks, short):
    if dataset == "frontier":
        if len(tasks) != 160:
            raise ValueError("Expected the full 160-task source")
        return tasks[:17] if short else tasks
    from hle_scope import protocol, verify_entries
    from hle_scope import select as fixed200

    official = fixed200(tasks)
    verify_entries(official, protocol()["cases"])
    text = [t for t in official if not t["image"]]
    if len(text) != 177:
        raise ValueError("Unexpected text subset")
    if not short:
        return text
    chosen = set()
    for track, quota in (("gold", 6), ("revision", 10)):
        group = [t for t in text if t["track"] == track]
        chosen.update(group[i * len(group) // quota]["case_id"] for i in range(quota))
    return [t for t in text if t["case_id"] in chosen]


def run(args, client, selected):
    from streaming_transport import call, streamed_body

    judging = args.action == "judge"
    hle = args.dataset == "hle"
    ids = [t["case_id"] for t in selected]
    responses = None
    if judging:
        responses = args.responses / "evaluation"
        if read(responses / "run.json")["case_ids"] != ids:
            raise ValueError("Use the original solver plan and selection")
        if args.previous:
            if not hle:
                raise ValueError("FrontierScience uses the first judge pass")
            _, pending = checked_grades(client, args.plan, responses, ids, args.previous)
            ids = [i for i in ids if i in pending]
            if not ids:
                raise ValueError("All cases already graded")
    args.out.mkdir(parents=True, exist_ok=False)
    if not judging or hle:
        builder = client.request_body

        def body(config, messages):
            if judging:
                messages = copy.deepcopy(messages)
                messages[-1]["content"] += "\n\n" + JUDGE_JSON_SUFFIX
            return streamed_body(builder, config, messages)

        client.request_body = body
        client.call = lambda config, body: call(config, body, args.out / "transport")
    if judging and hle:
        loader = client.load_plan

        def bounded(p):
            config, tasks = loader(p)
            config["judge"]["request"]["max_tokens"] = 1024
            if not args.schema:
                config["judge_response_format"] = {"type": "json_object"}
            return config, tasks

        client.load_plan = bounded
    out = args.out / "evaluation"
    stage = args.action
    job = argparse.Namespace(
        plan=str(args.plan),
        output=str(out),
        responses=str(responses) if judging else None,
        resume=False,
        limit=None,
        track=None,
        case_ids=ids,
    )
    start = time.monotonic()
    client.execute(job, stage)
    wall = time.monotonic() - start
    pin = client.sha256_file(args.plan / "contract.json")
    meta, rows = client.verify_run(out, pin, stage)
    if meta["case_ids"] != ids or set(rows) != set(ids):
        raise ValueError("Case identity mismatch")
    ok = [v for v in rows.values() if v["status"] == "ok"]
    data = {
        "n": len(ids),
        "successful": len(ok),
        "failed": len(ids) - len(ok),
        "wall_s": wall,
        "run_sha256": client.sha256_file(out / "run.json"),
        "index_sha256": client.sha256_file(out / "index.json"),
    }
    if not judging:
        tokens = sum(row["usage"]["completion_tokens"] for row in ok)
        first = [1000 * (r["first_token"]["monotonic"] - r["start"]["monotonic"]) for r in ok]
        step = [
            1000
            * (r["end"]["monotonic"] - r["first_token"]["monotonic"])
            / (r["usage"]["completion_tokens"] - 1)
            for r in ok
            if r["usage"]["completion_tokens"] > 1
        ]

        def p95(values):
            return quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else None

        data.update(
            tokens=tokens,
            tps=tokens / wall,
            ttft_p95_ms=p95(first),
            tpot_p95_ms=p95(step),
            length_stops=sum(r.get("finish_reason") == "length" for r in ok),
        )
    write(args.out / "receipt.json", data)
    print(json.dumps(data))
    if data["failed"] and not judging:
        raise SystemExit(2)


def checked_grades(client, plan, responses, ids, paths):
    pin = client.sha256_file(plan / "contract.json")
    _, solver = client.verify_run(responses, pin, "solver")
    binding = {
        n + "_sha256": client.sha256_file(responses / (n + ".json")) for n in ("index", "run")
    }
    if set(solver) != set(ids) or any(x["status"] != "ok" for x in solver.values()):
        raise ValueError("Incomplete solver")
    pending = set(ids)
    valid = {}
    for path in paths:
        meta, rows = client.verify_run(path / "evaluation", pin, "judge")
        if meta["upstream"] != binding or set(rows) != pending:
            raise ValueError("Expected exactly the ungraded cases of this solver")
        for i, row in rows.items():
            if row["solver_record_sha256"] != client.digest(solver[i]):
                raise ValueError("Mismatched solver record")
            if row["status"] == "ok":
                valid[i] = row["grade"]["correct"]
                pending.remove(i)
    return valid, pending


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["frontier", "hle"])
    p.add_argument("action", choices=["prepare", "solver", "judge", "summary"])
    p.add_argument("--plan", required=True, type=Path)
    for opt in ("out", "assets", "model", "responses"):
        p.add_argument("--" + opt, type=Path)
    p.add_argument("--short", action="store_true")
    p.add_argument("--schema", action="store_true", help="HLE retry with original schema")
    p.add_argument(
        "--previous",
        nargs="+",
        type=Path,
        help="Judge directories in chronological order",
    )
    args = p.parse_args()
    if args.action == "prepare" and not (args.assets and args.model):
        p.error("prepare needs --assets and --model")
    if args.action != "prepare" and args.out is None:
        p.error("--out is required")
    if args.action in ("judge", "summary") and not args.responses:
        p.error("Use --responses SOLVER_DIRECTORY")
    if args.action == "summary" and not args.previous:
        p.error("Use --previous JUDGE_DIRECTORY ...")
    sys.path.insert(0, str(Path(os.environ["R11_HOME"]).resolve() / "tools/scripts"))
    from dataset_contract import client as sdk_client

    client = sdk_client(args.dataset)
    if args.action == "prepare":
        prepare(args, client)
    _, tasks = client.load_plan(args.plan)
    selected = select(args.dataset, tasks, args.short)
    if args.action == "prepare":
        print("Selected", len(selected))
    elif args.action == "summary":
        if args.dataset == "frontier":
            if len(args.previous) != 1:
                p.error("Expected a single FrontierScience judge run")
            summary = client.summary(
                argparse.Namespace(
                    plan=str(args.plan),
                    output=str(args.out),
                    responses=str(args.responses / "evaluation"),
                    grades=str(args.previous[0] / "evaluation"),
                )
            )
            print(json.dumps(summary["tracks"]))
        else:
            valid, pending = checked_grades(
                client,
                args.plan,
                args.responses / "evaluation",
                [t["case_id"] for t in selected],
                args.previous,
            )
            summary = {}
            for track in ("gold", "revision", "all"):
                ids = {t["case_id"] for t in selected if t["track"] == track or track == "all"}
                summary[track] = {
                    "total": len(ids),
                    "correct": sum(valid.get(i, False) for i in ids),
                    "unresolved": len(ids & pending),
                }
            args.out.mkdir(parents=True, exist_ok=False)
            write(args.out / "summary.json", summary)
            print(json.dumps(summary))
    else:
        run(args, client, selected)


if __name__ == "__main__":
    main()
