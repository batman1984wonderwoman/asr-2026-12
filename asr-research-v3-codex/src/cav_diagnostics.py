"""Evaluate the direction and selectivity of acoustic edit evidence after inference."""
import argparse
import json
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from src.metrics import normalize_strict


VIEWS = ("real", "reversed_blocks", "silence", "contrast", "contrast_silence")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def extract(packets):
    cases = []
    for packet in packets:
        row = packet["sample"]
        out = packet["choices"]
        g1 = out["g1"]["prediction"]
        ref = normalize_strict(row["reference"])
        d0 = Levenshtein.distance(ref, normalize_strict(g1))
        source = out.get("cav") or out.get("cav_cross_cached")
        if source is None:
            continue
        for evidence in source.get("evidence", []):
            lo, hi = evidence["start"], evidence["end"]
            patch = g1[:lo] + evidence["after"] + g1[hi:]
            d1 = Levenshtein.distance(ref, normalize_strict(patch))
            cases.append({"sample_id": row["sample_id"], "dataset": row["dataset"], "g1_edits": d0,
                          "individual_patch_edits": d1, "edit_delta": d1 - d0, **evidence})
    return cases


def summarize(cases):
    active = [c for c in cases if c["edit_delta"]]
    result = {"total": len(cases), "informative": len(active),
              "improving": sum(c["edit_delta"] < 0 for c in active),
              "harmful": sum(c["edit_delta"] > 0 for c in active)}
    for key in VIEWS:
        graded = [c for c in active if key in c]
        correct = sum(c[key] * c["edit_delta"] < 0 for c in graded)
        result[key] = {"n": len(graded), "correct": correct,
                       "ties": sum(c[key] == 0 for c in graded),
                       "direction_accuracy": correct / len(graded) if graded else None}
    for key in ("real", "contrast", "contrast_silence"):
        result[key]["threshold_sweep_exploratory"] = []
        for threshold in (0.0, 0.10, 0.25, 0.50, 1.0):
            selected = [c for c in cases if key in c and c["after"] and c[key] > threshold
                        and (key == "real" or c["real"] >= -0.05)]
            counts = Counter((c["edit_delta"] > 0) - (c["edit_delta"] < 0) for c in selected)
            result[key]["threshold_sweep_exploratory"].append({
                "threshold": threshold, "selected": len(selected),
                "better_equal_worse": [counts[-1], counts[0], counts[1]],
                "sum_individual_delta": sum(c["edit_delta"] for c in selected),
            })
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    evidence = extract(read(args.predictions))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "edit_evidence.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in evidence))
    metrics = {name: summarize([c for c in evidence if c["origin"] == name])
               for name in sorted({c["origin"] for c in evidence})}
    (args.out / "evidence_summary.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
