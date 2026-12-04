"""Join LLM inference records with references after requests finish."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from compare import edits_with_semantic_risk, bootstrap
from llm_lattice import make_spans, apply
from src.metrics import eval_sample_metrics, normalize_strict

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "asr-benchmark-v2-kaggle"

METHODS = {"g1": (), "raw_alt": (), "no_llm_guard": (), "direct": ("direct",), "single": ("first_view",),
           "consensus": ("first_view", "second_view"), "guarded": ("first_view", "second_view")}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def base_data(holdout=None):
    result = defaultdict(dict)
    if holdout:
        for packet in read(holdout):
            row = packet["sample"]
            result[row["sample_id"]] = {"row": row, "g1": packet["choices"]["g1"],
                                        "native": packet["choices"]["native"]}
    else:
        for row in read(V2 / "results/per_sample.jsonl"):
            record = result[row["sample_id"]]
            record["row"] = row
            record[{"qwen_g1": "g1", "qwen_native": "native", "firered_aed": "firered"}[row["scheme"]]] = row
    return result


def build_packet(c, inputs):
    row, g1 = inputs["row"], inputs["g1"]
    base = g1["prediction"]
    ref, dur = row["reference"], row["duration_s"]
    alt = inputs["native"] if dur > 35 or "firered" not in inputs else inputs["firered"]
    uses_alternate = not c.get("reuse_g1") and (dur > 35 or "firered" in inputs)
    alt_text = alt["prediction"] if uses_alternate else base
    spans = make_spans(base, alt_text)
    guarded_unselected = apply(base, spans, {s.index for s in spans if not s.sensitive})
    choices = {}
    for name, names in METHODS.items():
        calls = [c["calls"][k] for k in names if k in c["calls"]]
        additional_baselines = {"g1": base, "raw_alt": alt_text, "no_llm_guard": guarded_unselected}
        output = additional_baselines[name] if name in additional_baselines else c[name]
        other_decode = name in ("single", "consensus", "guarded", "no_llm_guard") and uses_alternate
        extra_asr = alt["latency_seconds"] if other_decode else 0
        asr_seconds = alt["latency_seconds"] if name == "raw_alt" and uses_alternate else g1["latency_seconds"] + extra_asr
        llm_parallel = max((x["elapsed_s"] for x in calls), default=0)
        llm_serial = sum(x["elapsed_s"] for x in calls)
        choices[name] = {"prediction": output, **eval_sample_metrics(ref, output),
                         "asr_seconds": asr_seconds, "asr_extra_pass": other_decode,
                         "llm_parallel_seconds": llm_parallel, "llm_serial_seconds": llm_serial,
                         "llm_calls": len(calls), "network_attempts": sum(x["network_attempts"] for x in calls),
                         "input_tokens": sum(x["usage"].get("prompt_tokens", 0) for x in calls),
                         "output_tokens": sum(x["usage"].get("completion_tokens", 0) for x in calls),
                         "cost_nanodollars": sum(x["cost_nanodollars"] for x in calls)}
    sample_keys = ("sample_id", "dataset", "recording_id", "speaker_id", "parent_sample_id",
                   "duration_s", "reference", "condition", "dbfs", "snr_db")
    return {"sample": {k: row[k] for k in sample_keys if k in row}, "choices": choices,
            "spans": c["spans"], "direct_valid": c["direct_valid"], "proxy_model": c["model_requested"],
            "reasoning_effort": c["reasoning_effort"]}


def summary(packets, method):
    items = [p["choices"][method] for p in packets]
    base = [p["choices"]["g1"] for p in packets]
    delta = [x["edits_strict"] - g["edits_strict"] for x, g in zip(items, base)]
    def add(key):
        return sum(x[key] for x in items)
    risks = Counter()
    for item in items:
        events = edits_with_semantic_risk(item["ref_strict"], item["hyp_strict"])
        for flag in ("negation_edit", "omission_run_ge5", "insertion_run_ge5"):
            if any(e[flag] for e in events):
                risks[flag] += 1
    summed_time = sorted(i["asr_seconds"] + i["llm_parallel_seconds"] for i in items)
    llm_times = sorted(i["llm_parallel_seconds"] for i in items if i["llm_calls"] > 0)
    return {"n": len(items), "strict_cer_pct": 100 * add("edits_strict") / add("ref_len_strict"),
            "normnum_cer_pct": 100 * add("edits_normnum_v2") / add("ref_len_normnum_v2"),
            "strict_edits": add("edits_strict"), "s_d_i": [add(k + "_strict") for k in ("sub", "del", "ins")],
            "strict_delta_vs_g1": sum(delta), "win_tie_loss_vs_g1": [sum(d < 0 for d in delta),
                                                                  sum(d == 0 for d in delta), sum(d > 0 for d in delta)],
            "bootstrap": bootstrap(packets, method) if method != "g1" else {},
            "llm_calls": add("llm_calls"), "llm_network_attempts": add("network_attempts"),
            "input_tokens": add("input_tokens"), "output_tokens": add("output_tokens"),
            "actual_proxy_cost_usd": add("cost_nanodollars") / 1e9,
            "llm_mean_fired_parallel_s": mean(llm_times) if llm_times else None,
            "llm_p95_fired_parallel_s": llm_times[math.ceil(0.95 * len(llm_times))-1] if llm_times else None,
            "sum_llm_serial_s": add("llm_serial_seconds"),
            "calls_assumed_asr_alt": add("asr_extra_pass"),
            "modeled_pipeline_mean_s": mean(summed_time),
            "modeled_pipeline_p95_s": summed_time[math.ceil(0.95 * len(summed_time))-1],
            "modeled_pipeline_rtf": sum(summed_time) / sum(p["sample"]["duration_s"] for p in packets),
            "semantic_risks_sample_counts": dict(risks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inference", type=Path)
    ap.add_argument("--holdout", type=Path)
    ap.add_argument("--extend-v2-long-only", action="store_true")
    args = ap.parse_args()
    inputs = base_data(args.holdout)
    records = read(args.inference)
    assert len({c["sample_id"] for c in records}) == len(records)
    if args.extend_v2_long_only:
        if args.holdout:
            ap.error("full v2 reconstruction is unavailable for external holdout data")
        records = [r for r in records if inputs[r["sample_id"]]["row"]["duration_s"] > 35]
        assert len(records) == 56
        for sid, p in inputs.items():
            if p["row"]["duration_s"] > 35:
                continue
            text = p["g1"]["prediction"]
            records.append({"sample_id": sid, "direct": text, "single": text, "consensus": text,
                            "guarded": text, "calls": {}, "spans": [], "reuse_g1": True,
                            "direct_valid": True, "model_requested": "none", "reasoning_effort": "none"})
        assert len(records) == 996
    packets = [build_packet(c, inputs[c["sample_id"]]) for c in records]
    evaluate = defaultdict(list)
    for p in packets:
        row = p["sample"]
        dataset = row["dataset"]
        duration = row["duration_s"]
        is_long = duration > 35
        duration_bucket = "le15" if duration <= 15 else "15_35" if duration <= 35 else "35_45" if duration <= 45 else "45_60"
        keys = {"all", "gt35" if is_long else "le35", duration_bucket, dataset, f'{dataset}:{row["condition"]}'}
        if row.get("dbfs") is not None:
            keys.add("dbfs_below_minus25" if row["dbfs"] < -25 else "dbfs_at_least_minus25")
        if p["spans"]:
            keys.add("lattice_triggered")
        for key in keys:
            evaluate[key].append(p)
    by_group = {key: {m: summary(rows, m) for m in METHODS} for key, rows in sorted(evaluate.items())}
    all_patches = [s for p in packets for s in p["spans"]]
    by_group["decision_counts"] = {"spans": len(all_patches), "accepted_first": sum(s["first"] for s in all_patches),
                                   "accepted_second": sum(s["second"] for s in all_patches),
                                   "accepted_both": sum(s["first"] and s["second"] for s in all_patches),
                                   "accepted_guarded": sum(s["guarded"] for s in all_patches),
                                   "direct_parse_failed": sum(not p["direct_valid"] for p in packets)}
    folder = args.inference.parent / "full_v2_long_only" if args.extend_v2_long_only else args.inference.parent
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison.json").write_text(json.dumps(by_group, ensure_ascii=False, indent=2) + "\n")
    (folder / "evaluated.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packets))
    examples = []
    for p in packets:
        r = p["sample"]
        b = p["choices"]["g1"]
        for m in ("direct", "single", "consensus", "guarded"):
            v = p["choices"][m]
            if v["hyp_strict"] == b["hyp_strict"]:
                continue
            old = edits_with_semantic_risk(b["ref_strict"], b["hyp_strict"])
            new = edits_with_semantic_risk(v["ref_strict"], v["hyp_strict"])
            examples.append({"id": r["sample_id"], "method": m, "reference": r["reference"],
                             "base": b["prediction"], "output": v["prediction"], "risk_before": old,
                             "risk_after": new, "strict_delta": v["edits_strict"] - b["edits_strict"]})
    (folder / "changed_cases.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples))
    for key in ("all", "gt35", "le35", "lattice_triggered"):
        if key not in by_group:
            continue
        print(key)
        for m, v in by_group[key].items():
            print(m, v["n"], v["strict_edits"], round(v["strict_cer_pct"], 4), v["win_tie_loss_vs_g1"],
                  v["llm_calls"], v["actual_proxy_cost_usd"], v["semantic_risks_sample_counts"])
    print(by_group["decision_counts"])


if __name__ == "__main__":
    main()
