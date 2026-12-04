"""Package private Kaggle Benchmarks inputs, and import its per-request outputs."""
import argparse
import hashlib
import json
from pathlib import Path

from llm_eval import DIRECT, panel_from_history, from_holdout, process
from llm_lattice import REVIEW, edit_request, make_spans

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-5.4-mini-2026-03-17"
TAG = "ASR_PAIR:"
RUNTIME = '''
import json
import time
from pathlib import Path

import kaggle_benchmarks as kbench
from kaggle_benchmarks import chats


@kbench.task(name=TASK)
def run_panel(llm):
    if not llm.name.endswith("gpt-5.4-mini-2026-03-17"):
        kbench.assertions.assert_true(bool(REQUESTS), expectation="Validation only; no model calls made")
        return
    output = Path("/kaggle/working") / "asr_llm_requests.jsonl"
    with output.open("w") as handle:
        for row in REQUESTS:
            started = time.perf_counter()
            message = row["tag"] + "\\n" + json.dumps(row["payload"], ensure_ascii=False)
            with chats.new(name=row["tag"], system_instructions=row["system"]):
                reply = llm.prompt(message, reasoning="none",
                                   extra_api_params={"max_completion_tokens": row["cap"]})
            handle.write(json.dumps({"tag": row["tag"], "response": reply,
                                     "elapsed_s": time.perf_counter() - started},
                                    ensure_ascii=False) + "\\n")
            handle.flush()
    kbench.assertions.assert_true(output.is_file(), expectation="All fixed inference requests returned")


run_panel.run(kbench.llm)
'''


def ordering(sample_id, spans):
    # Same deterministic seed and policy as the direct Model Proxy adapter.
    return {s.index: bool(int(hashlib.sha256(f"{sample_id}:{s.index}".encode()).hexdigest()[:2], 16) % 2)
            for s in spans}


def prepare(rows):
    requests = []
    for row in rows:
        sid, base, alt = (row[k] for k in ("sample_id", "base", "challenger"))
        plans = [("direct", DIRECT, {"转录": base}, min(1000, 2 * len(base) + 120))]
        spans = make_spans(base, alt)
        if spans:
            order = ordering(sid, spans)
            reverse = {i: not value for i, value in order.items()}
            cap = 50 + 14 * len(spans)
            plans.extend([("first_view", REVIEW, edit_request(spans, order), cap),
                          ("second_view", REVIEW, edit_request(spans, reverse), cap)])
        for variant, system, payload, cap in plans:
            tag = TAG + hashlib.sha256(f"{sid}:{variant}".encode()).hexdigest()[:20]
            requests.append({"tag": tag, "variant": variant, "sample_id": sid, "system": system,
                             "payload": payload, "cap": cap})
    assert len({r["tag"] for r in requests}) == len(requests)
    return requests


def build(rows, slug, out):
    requests = prepare(rows)
    assert slug.startswith("asr-research-v3-codex-")
    payload = [{k: row[k] for k in ("tag", "system", "payload", "cap")} for row in requests]
    # Literal task name is required by the Kaggle CLI source validator.
    code = RUNTIME.replace("name=TASK", "name=" + repr(slug))
    src = "# %%\nREQUESTS = " + repr(payload) + "\n\n# %%\n" + code
    compile(src, str(out), "exec")
    out.write_text(src, encoding="utf-8")
    print(f"Wrote {len(requests)} requests for {len(rows)} clips to {out}")


def join(rows, run_path, output_path, times_path):
    run = json.loads(run_path.read_text())
    assert run["state"] == "BENCHMARK_TASK_RUN_STATE_COMPLETED"
    model = run["modelVersion"]["slug"]
    assert model.endswith("/" + MODEL), model
    times = {}
    if times_path is not None:
        for line in times_path.read_text().splitlines():
            item = json.loads(line)
            times[item["tag"]] = item["elapsed_s"]
    expected = prepare(rows)
    by_tag = {}
    for thread in run["conversations"]:
        for request in thread.get("requests", []):
            user = "".join(part.get("text", "") for c in request["contents"]
                           if c["role"] == "CONTENT_ROLE_USER" for part in c["parts"])
            tag = user.partition("\n")[0]
            if not tag.startswith(TAG):
                continue
            response = "".join(part.get("text", "") for c in request["contents"]
                               if c["role"] == "CONTENT_ROLE_ASSISTANT" for part in c["parts"])
            metrics = request["metrics"]
            cost = {k: int(metrics.get(k, 0)) for k in ("inputTokensCostNanodollars", "outputTokensCostNanodollars")}
            usage = {"prompt_tokens": metrics.get("inputTokens", 0), "completion_tokens": metrics.get("outputTokens", 0),
                     "cost": cost, "backend_latency_ms": int(metrics.get("totalBackendLatencyMs", 0))}
            assert tag not in by_tag
            by_tag[tag] = {"response": response, "stop": "stop" if response else "empty", "usage": usage,
                           "cost_nanodollars": sum(cost.values()), "network_attempts": 1, "model": model,
                           "elapsed_s": times.get(tag, usage["backend_latency_ms"] / 1000),
                           "latency_source": "benchmark_sdk_wall" if tag in times else "benchmark_backend"}
    assert set(by_tag) == {r["tag"] for r in expected}, f"{len(by_tag)} of {len(expected)} archived requests"

    class Recorded:
        def __init__(self, requests):
            self.requests = iter(requests)

        def complete(self, system, payload, cap):
            r = next(self.requests)
            assert (system, payload, cap) == (r["system"], r["payload"], r["cap"])
            return by_tag[r["tag"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as out:
        for row in rows:
            matched = [r for r in expected if r["sample_id"] == row["sample_id"]]
            result = process(row, Recorded(matched))
            result.update(sample_id=row["sample_id"], model_requested=model, reasoning_effort="none")
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Verified {len(expected)} private requests across {len(rows)} clips.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", default="asr-research-v3-codex-gptmini-lattice-1204")
    parser.add_argument("--build", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--times", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--long-only", action="store_true")
    args = parser.parse_args()
    if args.holdout:
        rows = from_holdout(args.holdout)
    else:
        ids = json.loads((ROOT / "jobs/screen_ids.json").read_text())
        rows = panel_from_history(ids)
    if args.long_only:
        if args.holdout:
            long_ids = {p["sample"]["sample_id"] for p in map(json.loads, args.holdout.read_text().splitlines())
                        if p["sample"]["duration_s"] > 35}
        else:
            long_ids = {p["sample_id"] for p in map(json.loads, (ROOT.parent
                        / "asr-benchmark-v2-kaggle/data/manifest.jsonl").read_text().splitlines())
                        if p["duration_s"] > 35}
        rows = [r for r in rows if r["sample_id"] in long_ids]
    if args.build:
        build(rows, args.slug, args.build)
    elif args.run and args.out:
        join(rows, args.run, args.out, args.times)
    else:
        parser.error("provide --build or --run with --out")
