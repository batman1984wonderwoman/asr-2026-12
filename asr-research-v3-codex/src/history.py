"""Paired analysis of frozen v2 outputs. References are used only here for evaluation."""
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "asr-benchmark-v2-kaggle"
A, B, C = "qwen_native", "qwen_g1", "firered_aed"
MODELS = A, B, C


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def group_id(row):
    if row["dataset"] == "speechio_musan":
        return row["parent_sample_id"]
    return row["recording_id"]


def sample_panel(manifest):
    """All activated long samples plus a reference-blind, condition-stratified panel."""
    def ranked(records):
        return sorted(records, key=lambda row: hashlib.sha256(
            ("asr-v3-panel-1:" + row["sample_id"]).encode()).hexdigest())

    chosen = {row["sample_id"] for row in manifest if row["duration_s"] > 35}
    for ds, limit in (("finch_short", 24), ("finch_long", 10), ("aishell4_test36", 10)):
        chosen.update(row["sample_id"] for row in ranked(
            row for row in manifest if row["dataset"] == ds and row["duration_s"] <= 35)[:limit])
    originals = [row for row in manifest if row["dataset"] == "speechio_musan" and row["condition"] == "original"]
    parent_sizes = Counter(row["parent_sample_id"] for row in manifest if row["dataset"] == "speechio_musan")
    parents = set()
    for subset in sorted({row["sub_dataset"] for row in originals}):
        pool = ranked(row for row in originals if row["sub_dataset"] == subset)
        paired = [row for row in pool if parent_sizes[row["parent_sample_id"]] == 3]
        unpaired = [row for row in pool if parent_sizes[row["parent_sample_id"]] == 1]
        parents.update(row["parent_sample_id"] for row in paired[:3] + unpaired[:3])
    chosen.update(row["sample_id"] for row in manifest
                  if row["dataset"] == "speechio_musan" and row["parent_sample_id"] in parents)
    return sorted(chosen)


def paired_bootstrap(packets, first, second, trials=4000):
    clusters = defaultdict(lambda: [0, 0])
    for p in packets:
        row = p[first]
        entry = clusters[group_id(row)]
        entry[0] += p[second]["edits_strict"] - row["edits_strict"]
        entry[1] += row["ref_len_strict"]
    rng = random.Random(39011)
    values = list(clusters.values())
    draws = []
    for _ in range(trials):
        sample = rng.choices(values, k=len(values))
        draws.append(100 * sum(x for x, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return {"groups": len(values), "delta_95ci_pp": [draws[100], draws[3899]]}


def summarize(packets):
    result = {"n": len(packets)}
    result["strict_chars"] = chars = sum(p[A]["ref_len_strict"] for p in packets)
    for mode in MODELS:
        rows = [p[mode] for p in packets]
        changes = Counter((p[B]["edits_strict"] > p[mode]["edits_strict"])
                          - (p[B]["edits_strict"] < p[mode]["edits_strict"]) for p in packets)
        timings = [r["latency_seconds"] for r in rows]
        result[mode] = {
            "strict": {k: sum(r[k + "_strict"] for r in rows) for k in ("edits", "sub", "del", "ins")},
            "strict_cer_pct": 100 * sum(r["edits_strict"] for r in rows) / chars,
            "normnum_cer_pct": 100 * sum(r["edits_normnum_v2"] for r in rows) / sum(r["ref_len_normnum_v2"] for r in rows),
            "win_tie_loss_vs_g1": [changes[1], changes[0], changes[-1]],
            "mean_latency_s": statistics.mean(timings),
            "p95_latency_s": sorted(timings)[(95 * len(timings) + 99) // 100 - 1],
            "rtf": sum(timings) / sum(r["duration_s"] for r in rows),
            "calls": sum(r.get("model_calls", 1) for r in rows),
        }
    for names in ((A, B), (B, C), MODELS):
        key = "+".join(names)
        for metric in ("strict", "normnum_v2"):
            edit_min = sum(min(p[m]["edits_" + metric] for m in names) for p in packets)
            result[f"oracle_{key}_{metric}"] = {
                "errors": edit_min, "cer_pct": 100 * edit_min / sum(p[A]["ref_len_" + metric] for p in packets),
            }
    result["strict_A_to_B_bootstrap"] = paired_bootstrap(packets, A, B)
    disagreement = [p for p in packets if p[B]["hyp_strict"] != p[C]["hyp_strict"]]
    result["g1_firered_disagree"] = len(disagreement)
    result["g1_firered_same_wrong"] = sum(p[B]["hyp_strict"] == p[C]["hyp_strict"] and p[B]["edits_strict"] > 0 for p in packets)
    result["jointly_nonzero"] = sum(all(p[m]["edits_strict"] > 0 for m in MODELS) for p in packets)
    return result


def main():
    manifest = read_jsonl(V2 / "data/manifest.jsonl")
    predictions = read_jsonl(V2 / "results/per_sample.jsonl")
    packets = defaultdict(dict)
    for row in predictions:
        packet = packets[row["sample_id"]]
        assert row["scheme"] not in packet
        packet[row["scheme"]] = row
    assert set(packets) == {row["sample_id"] for row in manifest}
    groups = defaultdict(list)
    deletions = []
    segment_errors = []
    for row in manifest:
        sample_id = row["sample_id"]
        p = packets[sample_id]
        assert set(p) == set(MODELS)
        assert all(r["reference"] == row["reference"] for r in p.values())
        long = row["duration_s"] > 35
        labels = ("all", row["dataset"], "gt35" if long else "le35",
                  f'{row["dataset"]}:{row["condition"]}', p[A]["dur_bucket"])
        for label in dict.fromkeys(labels):
            groups[label].append(p)
        for mode in MODELS:
            pred = p[mode]
            ref, hyp = pred["ref_strict"], pred["hyp_strict"]
            for op in Levenshtein.opcodes(ref, hyp):
                if op.tag == "delete" and op.src_end - op.src_start >= 5:
                    deletions.append({"sample_id": sample_id, "model": mode,
                                      "missing": ref[op.src_start:op.src_end],
                                      "ref_context": ref[max(0, op.src_start - 10):op.src_end + 10],
                                      "at_end": op.src_end == len(ref)})
        if long:
            # Attribute each native/G1 difference to its source position in G1.
            from src.metrics import normalize_strict

            g1 = p[B]
            lens = [len(normalize_strict(s["text"])) for s in g1["segments"]]
            import itertools
            bounds = list(itertools.accumulate([0] + lens))
            for op in Levenshtein.opcodes(g1["hyp_strict"], p[A]["hyp_strict"]):
                if op.tag == "equal":
                    continue
                index = next((i for i in range(len(lens)) if op.src_start < bounds[i + 1]), len(lens) - 1)
                end_index = next((i for i in range(len(lens)) if max(op.src_end - 1, op.src_start) < bounds[i + 1]), len(lens) - 1)
                seg = g1["segments"][index]
                nearest = min((abs(op.src_start - k) for k in bounds[1:-1]), default=None)
                segment_errors.append({
                    "sample_id": sample_id, "segment": index, "spans_boundary": index != end_index,
                    "chars_from_split": nearest, "split_after": seg["split_reason"],
                    "g1": g1["hyp_strict"][op.src_start:op.src_end],
                    "native": p[A]["hyp_strict"][op.dest_start:op.dest_end],
                    "g1_context_contains_span": bool(op.src_end > op.src_start
                                                    and g1["hyp_strict"][op.src_start:op.src_end] in normalize_strict(seg["context"])),
                    "strict_delta_g1_vs_native": g1["edits_strict"] - p[A]["edits_strict"],
                })

    result_dir = ROOT / "results"
    (result_dir / "history.json").write_text(json.dumps({name: summarize(rows) for name, rows in groups.items()},
                                                        ensure_ascii=False, indent=2) + "\n")
    for filename, rows in (("history_deletion_runs.jsonl", deletions), ("history_segment_diffs.jsonl", segment_errors)):
        (result_dir / filename).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (ROOT / "jobs" / "screen_ids.json").write_text(json.dumps(sample_panel(manifest), indent=2) + "\n")


if __name__ == "__main__":
    main()
