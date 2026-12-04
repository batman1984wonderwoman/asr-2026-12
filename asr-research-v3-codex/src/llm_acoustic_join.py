"""Check whether an independent acoustic score supports LLM-selected edits."""
import argparse
import json
from pathlib import Path

from llm_report import base_data
from src.metrics import eval_sample_metrics, normalize_strict


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def merge(base, picked, evidence, hard_gate):
    applied = []
    for row in picked:
        key = (row["lo"], row["hi"], normalize_strict(row["alt"]))
        scores = evidence.get(key)
        if not scores:
            continue
        if hard_gate:
            allowed = scores["real"] >= -0.05 and scores["contrast"] > 0.10
        else:
            allowed = scores["real"] >= -0.15 and scores["contrast"] > -0.20
        if allowed:
            applied.append(row)
    for row in sorted(applied, key=lambda p: p["lo"], reverse=True):
        base = base[:row["lo"]] + row["alt"] + base[row["hi"]:]
    return base, len(applied)


def run(language, acoustic, out):
    records = {r["sample"]["sample_id"]: r for r in read(acoustic)}
    archive = base_data()
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for row in read(language):
        sid = row["sample_id"]
        if sid not in records:
            continue
        audio_outputs = records[sid]["choices"]
        anchor = archive[sid]["g1"]
        base = anchor["prediction"]
        if base != audio_outputs["g1"]["prediction"]:
            raise ValueError(f"{sid}: focus offsets need exactly the same anchor text")
        scorer = audio_outputs.get("cav", audio_outputs.get("cav_cross_cached"))
        if scorer is None:
            continue
        evidence = {(s["start"], s["end"], normalize_strict(s["after"])): s for s in scorer["evidence"]
                    if s["origin"] != "polarity_probe"}
        selected = [s for s in row["spans"] if s["guarded"]]
        conservative, c_len = merge(base, selected, evidence, True)
        veto, v_len = merge(base, selected, evidence, False)
        methods = {"g1": base, "direct_llm": row["direct"], "llm_only_guarded": row["guarded"],
                   "cav_without_llm": scorer["prediction"], "require_acoustic_support": conservative,
                   "acoustic_veto": veto}
        cases.append({"sample_id": sid, "duration_s": anchor["duration_s"], "reference": anchor["reference"],
                      "selected_by_llm": len(selected), "joined_scores": sum(
                          (s["lo"], s["hi"], normalize_strict(s["alt"])) in evidence for s in selected),
                      "require_acoustic_support_accepted": c_len, "acoustic_veto_accepted": v_len,
                      "methods": {m: {"prediction": pred, **eval_sample_metrics(anchor["reference"], pred)}
                                  for m, pred in methods.items()}})
    summary = {}
    if cases:
        for label, subset in (("all", cases), ("long", [c for c in cases if c["duration_s"] > 35]),
                              ("short", [c for c in cases if c["duration_s"] <= 35])):
            if not subset:
                continue
            summary[label] = {}
            for method in subset[0]["methods"]:
                diffs = [p["methods"][method]["edits_strict"] - p["methods"]["g1"]["edits_strict"] for p in subset]
                metrics = [p["methods"][method] for p in subset]
                summary[label][method] = {
                    "n": len(metrics),
                    "strict_cer_pct": 100 * sum(m["edits_strict"] for m in metrics) / sum(m["ref_len_strict"] for m in metrics),
                    "strict_errors": sum(m["edits_strict"] for m in metrics),
                    "delta": sum(diffs),
                    "win_tie_loss": [sum(d < 0 for d in diffs), sum(d == 0 for d in diffs), sum(d > 0 for d in diffs)],
                }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "cases.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("language", type=Path)
    ap.add_argument("acoustic", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.language, args.acoustic, args.out)
