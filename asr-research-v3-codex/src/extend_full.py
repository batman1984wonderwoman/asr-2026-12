"""Assemble the 996-item benchmark for a duration-routed policy."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "asr-benchmark-v2-kaggle"
LONG_ONLY = {"g1", "native", "no_context", "overlap", "long_vote", "cav", "teacher_real", "cav_silence"}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def extend(path, out, methods, policy):
    current = {p["sample"]["sample_id"]: p for p in read(path)}
    manifest = read(V2 / "data/manifest.jsonl")
    archived = defaultdict(dict)
    for row in read(V2 / "results/per_sample.jsonl"):
        if row["scheme"] in ("qwen_native", "qwen_g1"):
            archived[row["sample_id"]][row["scheme"]] = row
    total = 0
    if policy == "medium_speed":
        activated = lambda duration: 15 < duration <= 35
        expected = 43
    else:
        activated = lambda duration: duration > 35
        expected = 56
    with out.open("w") as f:
        for row in manifest:
            sid, duration = row["sample_id"], row["duration_s"]
            if activated(duration):
                if sid not in current:
                    raise ValueError(f"GPU output lacks activated sample {sid}")
                packet = current[sid]
                assert packet["sample"]["reference"] == row["reference"]
                missing = set(methods) - packet["choices"].keys()
                if missing:
                    raise ValueError(f"missing evaluated methods for {sid}: {missing}")
                choices = {m: packet["choices"][m] for m in methods}
                total += 1
            else:
                native, g1 = (archived[sid][m] for m in ("qwen_native", "qwen_g1"))
                if duration <= 35 and native["prediction"] != g1["prediction"]:
                    raise ValueError(f"historical short branches disagree for {sid}")
                choices = {
                    m: {**(native if m == "native" else g1), "reused": "g1",
                        "audio_processed_s": duration, "timing_mode": "frozen_v2_reused"}
                    for m in methods
                }
            f.write(json.dumps({"sample": row, "choices": choices}, ensure_ascii=False) + "\n")
    if len(manifest) != 996 or total != expected:
        raise ValueError(f"unexpected frozen coverage {len(manifest)} total, {total} activated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", required=True, nargs="+", choices=sorted(LONG_ONLY | {"speed"}))
    parser.add_argument("--policy", choices=("long_only", "medium_speed"), default="long_only")
    args = parser.parse_args()
    if ("speed" in args.methods) != (args.policy == "medium_speed"):
        parser.error("the speed method is used only with the medium_speed policy")
    extend(args.results, args.out, list(dict.fromkeys(["native", "g1", *args.methods])), args.policy)
