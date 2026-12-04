"""Exact reference-aided edit-lattice bound. Never used in inference."""
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]


def extend(vector, ref, patch):
    for char in patch:
        new = [vector[0] + 1]
        for i, target in enumerate(ref, 1):
            new.append(min(vector[i] + 1, new[-1] + 1, vector[i - 1] + (char != target)))
        vector = new
    return vector


def oracle(ref, base, challenger, allow_delete):
    # DP state j is the least cost over all prior lattice paths aligned to ref[:j].
    state = list(range(len(ref) + 1))
    for op in Levenshtein.opcodes(base, challenger):
        first = base[op.src_start:op.src_end]
        second = challenger[op.dest_start:op.dest_end]
        if first == second or (not allow_delete and not second):
            state = extend(state, ref, first)
        else:
            state = list(map(min, extend(state, ref, first), extend(state, ref, second)))
    return state[-1]


def results(rows, baseline, other):
    assert baseline == "qwen_g1"
    counts = {"n": len(rows), "ref_chars": 0, "g1_errors": 0, "other_errors": 0,
              "sentence_oracle_errors": 0, "splice_oracle_errors": 0,
              "splice_oracle_no_pure_delete_errors": 0,
              "splice_beats_best_full_text_samples": 0}
    for packet in rows:
        a, b = packet[baseline], packet[other]
        ref, h1, h2 = a["ref_strict"], a["hyp_strict"], b["hyp_strict"]
        full = min(a["edits_strict"], b["edits_strict"])
        bound = oracle(ref, h1, h2, True)
        guarded = oracle(ref, h1, h2, False)
        assert bound <= full <= a["edits_strict"] and bound <= guarded <= a["edits_strict"]
        counts["ref_chars"] += len(ref)
        counts["g1_errors"] += a["edits_strict"]
        counts["other_errors"] += b["edits_strict"]
        counts["sentence_oracle_errors"] += full
        counts["splice_oracle_errors"] += bound
        counts["splice_oracle_no_pure_delete_errors"] += guarded
        counts["splice_beats_best_full_text_samples"] += bound < full
    return counts


def main():
    packets = {}
    path = ROOT.parent / "asr-benchmark-v2-kaggle/results/per_sample.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        packets.setdefault(row["sample_id"], {})[row["scheme"]] = row
    long = [p for p in packets.values() if p["qwen_g1"]["duration_s"] > 35]
    short = [p for p in packets.values() if p["qwen_g1"]["duration_s"] <= 35]
    stats = {"long_native": results(long, "qwen_g1", "qwen_native"),
             "short_firered": results(short, "qwen_g1", "firered_aed")}
    (ROOT / "results/lattice_oracle.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
