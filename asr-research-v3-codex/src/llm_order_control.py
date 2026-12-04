"""Measure repeated same-order votes separately from the counterbalanced policy."""
import argparse
import concurrent.futures
import json
from pathlib import Path

from llm_eval import MODEL, ModelProxy, V2, panel_from_history
from llm_lattice import REVIEW, apply, chosen_indices, edit_request, make_spans
from llm_remote import ordering


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = [json.loads(line) for line in args.archive.read_text().splitlines()]
    manifest = V2 / "data/manifest.jsonl"
    long_ids = {r["sample_id"] for r in map(json.loads, manifest.read_text().splitlines()) if r["duration_s"] > 35}
    data = [r for r in data if r["spans"] and r["sample_id"] in long_ids]
    by_id = {r["sample_id"]: r for r in panel_from_history(r["sample_id"] for r in data)}
    service = ModelProxy(MODEL, "minimal", cap_dollars=0.30)

    def run(old):
        sid = old["sample_id"]
        item = by_id[sid]
        base, alt = item["base"], item["challenger"]
        spans = make_spans(base, alt)
        order = ordering(sid, spans)
        new = service.complete(REVIEW, edit_request(spans, order), 50 + 14 * len(spans))
        fresh = chosen_indices(new["response"], order) if new["stop"] == "stop" else set()
        first = {s["index"] for s in old["spans"] if s["first"]}
        swapped = {s["index"] for s in old["spans"] if s["second"]}
        guard = {s.index for s in spans if not s.sensitive}
        return {"sample_id": sid, "spans": len(spans), "repeated": new,
                "first": sorted(first), "same_order_second": sorted(fresh), "swapped_second": sorted(swapped),
                "same_order_consensus": apply(base, spans, first & fresh & guard),
                "swapped_consensus": old["guarded"]}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out, concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for row in pool.map(run, data):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
    print(f"Completed {len(data)} same-order control calls.")


if __name__ == "__main__":
    main()
