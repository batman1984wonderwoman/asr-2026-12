"""Compare which identical edits two text proxies actually endorsed."""
import argparse
import json
from collections import Counter
from pathlib import Path

from llm_lattice import apply, make_spans
from llm_report import base_data
from src.metrics import eval_sample_metrics


def index(path):
    return {row["sample_id"]: row for row in map(json.loads, path.read_text().splitlines())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("primary", type=Path)
    parser.add_argument("secondary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    primary, secondary = index(args.primary), index(args.secondary)
    v2 = base_data()
    counts = Counter()
    for sid in sorted(primary.keys() & secondary.keys()):
        g, m = primary[sid], secondary[sid]
        geometry = lambda r: [(s["lo"], s["hi"], s["alt"]) for s in r["spans"]]
        if geometry(g) != geometry(m):
            raise ValueError(f"Different edit lattices for {sid}")
        x = {s["index"] for s in g["spans"] if s["guarded"]}
        y = {s["index"] for s in m["spans"] if s["guarded"]}
        a, b = v2[sid]["g1"], v2[sid]["native"]
        spans = make_spans(a["prediction"], b["prediction"])
        counts.update(gpt_adopted=len(x), gemini_adopted=len(y), both=len(x & y), union=len(x | y),
                      clips=1, edits_screened=len(spans), g1_errors=a["edits_strict"])
        for mode, selected in (("intersection", x & y), ("union", x | y)):
            hyp = apply(a["prediction"], spans, selected)
            counts[mode + "_errors"] += eval_sample_metrics(a["reference"], hyp)["edits_strict"]
    args.out.write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
