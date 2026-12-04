"""Evaluate saved GPU runs, keeping Oracle and cached FireRed diagnostics explicit."""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from fusion import corroborate
from src.metrics import eval_sample_metrics, normalize_strict
from src.semantic_audit import audit_sample_semantics

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "asr-benchmark-v2-kaggle"
NEGATIONS = frozenset("不没未勿别无")


def read_rows(path):
    with path.open(encoding="utf-8") as data:
        return [json.loads(line) for line in data]


def num_group(row):
    if row["dataset"] == "speechio_musan":
        return row["parent_sample_id"]
    if row["dataset"] == "magicdata_duplex":
        # Different conversations in this release reuse speakers.
        return row["speaker_id"]
    return row["recording_id"]


def edits_with_semantic_risk(ref, hyp):
    events = []
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag == "equal":
            continue
        old = ref[op.src_start:op.src_end]
        new = hyp[op.dest_start:op.dest_end]
        neg_diff = Counter(c for c in old if c in NEGATIONS) != Counter(c for c in new if c in NEGATIONS)
        deletion_run = op.tag == "delete" and len(old) >= 5
        insertion_run = op.tag == "insert" and len(new) >= 5
        if neg_diff or deletion_run or insertion_run:
            events.append({"ref_span": old, "pred_span": new, "ref_char": op.src_start,
                           "negation_edit": neg_diff, "omission_run_ge5": deletion_run,
                           "insertion_run_ge5": insertion_run, "tail": op.src_end == len(ref)})
    return events


def enrich(packets):
    id_set = {p["sample"]["sample_id"] for p in packets}
    assert len(id_set) == len(packets)
    frozen = defaultdict(dict)
    for row in read_rows(V2 / "results/per_sample.jsonl"):
        if row["sample_id"] in id_set:
            frozen[row["sample_id"]][row["scheme"]] = row
    for p in packets:
        row, choices = p["sample"], p["choices"]
        ref, duration = row["reference"], row["duration_s"]
        if "beam" in choices:
            beam = choices["beam"]
            choices["beam_mbr"] = {**beam, "prediction": beam["mbr"], **eval_sample_metrics(ref, beam["mbr"])}
        elif duration > 35 and any("beam" in q["choices"] for q in packets):
            choices["beam"] = choices["beam_mbr"] = {**choices["g1"], "reused": "g1"}
        if "speed" in choices and row["sample_id"] in frozen:
            fr = frozen[row["sample_id"]]["firered_aed"]
            g1, speed = choices["g1"], choices["speed"]
            text, patches = corroborate(g1["prediction"], fr["prediction"], speed["prediction"])
            latency = g1["latency_seconds"] + speed["latency_seconds"] + fr["latency_seconds"]
            choices["short_vote_cached_fr"] = {
                "prediction": text, **eval_sample_metrics(ref, text), "patches": patches,
                "latency_seconds": latency, "audio_processed_s": g1["audio_processed_s"] + speed["audio_processed_s"] + duration,
                "model_calls": g1["model_calls"] + speed["model_calls"] + fr.get("model_calls", 1),
                "timing_mode": "sum_of_screen_qwen_and_historical_firered",
                "events": g1["events"] + speed["events"] + fr["events"],
            }
        for scheme, key in (("native", "qwen_native"), ("g1", "qwen_g1")):
            if row["sample_id"] in frozen:
                choices[scheme]["matches_v2_strict"] = choices[scheme]["hyp_strict"] == frozen[row["sample_id"]][key]["hyp_strict"]


def bootstrap(rows, method):
    clusters = defaultdict(lambda: [0, 0])
    for p in rows:
        base, new = (p["choices"][key] for key in ("g1", method))
        cluster = clusters[num_group(p["sample"])]
        cluster[0] += new["edits_strict"] - base["edits_strict"]
        cluster[1] += base["ref_len_strict"]
    groups = list(clusters.values())
    rng = random.Random(39011)
    trials = []
    if len(groups) < 2:
        return {"clusters": len(groups), "delta_pp_95ci": None}
    for _ in range(3000):
        draw = rng.choices(groups, k=len(groups))
        trials.append(100 * sum(x for x, _ in draw) / sum(n for _, n in draw))
    trials.sort()
    return {"clusters": len(groups), "delta_pp_95ci": [trials[75], trials[2924]]}


def summarize(rows, method):
    selected = [p for p in rows if method in p["choices"]]
    if not selected:
        return None
    choices = [p["choices"][method] for p in selected]
    base = [p["choices"]["g1"] for p in selected]
    total_dur = sum(p["sample"]["duration_s"] for p in selected)
    effective_audio = sum(c["audio_processed_s"] for c in choices)
    timing = sorted(c["latency_seconds"] for c in choices)
    delta = [c["edits_strict"] - b["edits_strict"] for c, b in zip(choices, base)]
    base_cer = 100 * sum(c["edits_strict"] for c in base) / sum(c["ref_len_strict"] for c in base)
    audit = Counter()
    for p, c in zip(selected, choices):
        sample = p["sample"]
        flags = audit_sample_semantics(sample["reference"], c["prediction"], sample.get("entities"))["flags"]
        audit.update(flags)
        for kind in ("negation_edit", "omission_run_ge5", "insertion_run_ge5"):
            events = edits_with_semantic_risk(c["ref_strict"], c["hyp_strict"])
            if any(e[kind] for e in events):
                audit.update([f"alignment_{kind}_samples"])
    result = {
        "n": len(selected), "stratum_size": len(rows), "audio_s": total_dur,
        "strict": {name: sum(c[f"{name}_strict"] for c in choices)
                   for name in ("ref_len", "edits", "sub", "del", "ins")},
        "strict_cer_pct": 100 * sum(c["edits_strict"] for c in choices) / sum(c["ref_len_strict"] for c in choices),
        "normnum_cer_pct": 100 * sum(c["edits_normnum_v2"] for c in choices) / sum(c["ref_len_normnum_v2"] for c in choices),
        "g1_matched_strict_cer_pct": base_cer,
        "strict_edit_delta_vs_g1": sum(delta),
        "win_tie_loss_vs_g1": [sum(x < 0 for x in delta), sum(x == 0 for x in delta), sum(x > 0 for x in delta)],
        "bootstrap": bootstrap(selected, method) if method != "g1" else {},
        "mean_latency_s": sum(timing) / len(timing),
        "p95_latency_s": timing[math.ceil(0.95 * len(timing)) - 1],
        "rtf": sum(timing) / total_dur,
        "calls": sum(c["model_calls"] for c in choices),
        "extra_asr_audio_pct": 100 * (effective_audio / total_dur - 1),
        "peak_alloc_gib": max((c["gpu_peak_gib"] for c in choices if "gpu_peak_gib" in c), default=None),
        "peak_reserved_gib_process": max((c["gpu_reserved_gib"] for c in choices if "gpu_reserved_gib" in c), default=None),
        "fallbacks": sum(bool(c.get("fallback")) for c in choices),
        "patches": sum(len(c.get("patches", [])) for c in choices),
        "patch_samples": sum(bool(c.get("patches")) for c in choices),
        "v2_strict_discrepancies": sum(c.get("matches_v2_strict") is False for c in choices),
        "semantic_screen": dict(audit),
        "prediction_events": dict(Counter(event["type"] for c in choices for event in c["events"])),
    }
    return result


def run(packets, out):
    enrich(packets)
    methods = sorted({k for p in packets for k in p["choices"]})
    strata = defaultdict(list)
    for p in packets:
        row = p["sample"]
        duration = row["duration_s"]
        bucket = "le15" if duration <= 15 else "15_35" if duration <= 35 else "35_45" if duration <= 45 else "45_60"
        condition = row["condition"]
        dataset = row["dataset"]
        labels = {"all", "gt35" if duration > 35 else "le35", bucket, dataset,
                  f"{dataset}:{condition}", f"{dataset}:{'gt35' if duration > 35 else 'le35'}"}
        for label in labels:
            strata[label].append(p)
    result = {label: {method: s for method in methods if (s := summarize(rows, method)) is not None}
              for label, rows in sorted(strata.items())}

    beam_rows = [p for p in packets if "candidates" in p["choices"].get("beam", {})]
    beam_oracle = []
    beam_scores = []
    for p in beam_rows:
        beam = p["choices"]["beam"]
        ref = beam["ref_strict"]
        candidates = [(normalize_strict(c), score) for c, score, eos in
                      zip(beam["candidates"], beam["scores"], beam["eos"]) if c and eos]
        if candidates:
            comparisons = [(Levenshtein.distance(ref, c), score) for c, score in candidates]
            beam_oracle.append((min(e for e, _ in comparisons), len(ref),
                                p["choices"]["native"]["edits_strict"], beam["edits_strict"],
                                len(set(c for c, _ in candidates))))
            for i, (error, score) in enumerate(comparisons):
                for other_error, other_score in comparisons[i + 1:]:
                    if error != other_error:
                        beam_scores.append((error - other_error) * (score - other_score))
    if beam_oracle:
        result["beam_diagnostic"] = {
            "n": len(beam_oracle), "strict_oracle_edits": sum(x[0] for x in beam_oracle),
            "strict_chars": sum(x[1] for x in beam_oracle),
            "greedy_edits": sum(x[2] for x in beam_oracle), "beam_top_edits": sum(x[3] for x in beam_oracle),
            "unique_normalized_beams": dict(Counter(x[4] for x in beam_oracle)),
            "higher_score_fewer_same_audio_errors": sum(x < 0 for x in beam_scores),
            "higher_score_more_same_audio_errors": sum(x > 0 for x in beam_scores),
            "different_error_tied_scores": sum(x == 0 for x in beam_scores),
        }

    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    with (out / "changed_semantics.jsonl").open("w") as f:
        for p in packets:
            row, choices = p["sample"], p["choices"]
            base = choices["g1"]
            for method, c in choices.items():
                if c["hyp_strict"] == base["hyp_strict"]:
                    continue
                risk_base = edits_with_semantic_risk(base["ref_strict"], base["hyp_strict"])
                risk_new = edits_with_semantic_risk(c["ref_strict"], c["hyp_strict"])
                if risk_base == risk_new:
                    continue
                case = {"sample_id": row["sample_id"], "method": method, "reference": row["reference"],
                        "g1": base["prediction"], "candidate": c["prediction"],
                        "g1_edits": base["edits_strict"], "candidate_edits": c["edits_strict"],
                        "g1_alignment_flags": risk_base, "candidate_alignment_flags": risk_new}
                f.write(json.dumps(case, ensure_ascii=False) + "\n")
    with (out / "evaluated.jsonl").open("w") as f:
        for p in packets:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    for group in ("all", "gt35", "le35", "beam_diagnostic"):
        if group not in result:
            continue
        if group == "beam_diagnostic":
            print(group, result[group])
            continue
        print(group)
        for method, s in result[group].items():
            print(method, s["n"], round(s["strict_cer_pct"], 3), s["strict_edit_delta_vs_g1"],
                  s["win_tie_loss_vs_g1"], round(s["rtf"], 4), s["fallbacks"], s["patches"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(read_rows(args.predictions), args.out)
