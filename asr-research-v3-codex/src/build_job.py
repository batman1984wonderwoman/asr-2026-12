"""Stage verbatim frozen v2 modules and invoke the original notebook bundler."""
import argparse
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "asr-benchmark-v2-kaggle"


def cache_challengers(path):
    ids = set(json.loads((ROOT / "jobs/screen_ids.json").read_text()))
    keys = ("prediction", "model_calls", "latency_seconds", "segments", "events")
    cache = {}
    for line in (V2 / "results/per_sample.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["sample_id"] in ids:
            cache.setdefault(row["sample_id"], {})[row["scheme"]] = {k: row[k] for k in keys if k in row}
    path.write_text(json.dumps(cache, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("screen", "full", "independent", "speed_confirm"))
    ap.add_argument("--slug", required=True)
    ap.add_argument("--methods", nargs="+", default=["no_context", "overlap", "long_vote", "beam", "speed"])
    ap.add_argument("--pad-s", type=float, default=2.4)
    ap.add_argument("--dataset")
    ap.add_argument("--manifest-sha256")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--cpu-validation-ids", type=Path)
    args = ap.parse_args()
    if not args.slug.startswith("asr-research-v3-codex-"):
        ap.error("new private v3 slug required")
    if args.stage in ("independent", "speed_confirm") and not (args.dataset and args.manifest_sha256):
        ap.error("independent audio needs a frozen dataset and manifest hash")
    if args.stage == "speed_confirm" and args.methods != ["speed"]:
        ap.error("speed confirmation needs the fixed-rate speed method")
    if args.cpu_smoke and (args.stage != "screen" or args.methods != ["cav_cached"]):
        ap.error("CPU smoke supports only archived CAV screening")
    if args.cpu_validation_ids and (args.stage != "independent" or args.methods != ["baseline"]):
        ap.error("CPU validation is for independent baseline candidate generation only")
    cpu = bool(args.cpu_smoke or args.cpu_validation_ids)
    spec = importlib.util.spec_from_file_location("frozen_bundler", V2 / "src/bundle_job.py")
    bundler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bundler)
    resources = json.loads((V2 / "kaggle_resources.json").read_text())
    frozen = resources["frozen_resources"]
    metadata = {
        "id": f'{resources["account"]}/{args.slug}',
        "title": args.slug, "enable_gpu": not cpu, "enable_tpu": False,
        "enable_internet": False, "machine_shape": "Cpu" if cpu else "NvidiaTeslaT4",
        "dataset_sources": [args.dataset] if args.dataset else [],
        "kernel_sources": [frozen[k]["kernel_id"] for k in ("benchmark_v2", "models_and_wheels")],
        "model_sources": [frozen["qwen3_asr_1_7b"]["model_source"]],
        "competition_sources": [],
    }
    with tempfile.TemporaryDirectory(dir=ROOT / "jobs") as temp:
        tree = Path(temp)
        (tree / "src").mkdir()
        for name in ("__init__.py", "g1_adaptive.py", "metrics.py", "kaggle_paths.py"):
            shutil.copyfile(V2 / "src" / name, tree / "src" / name)
        shutil.copyfile(V2 / "config.json", tree / "config.json")
        shutil.copyfile(V2 / "kaggle_resources.json", tree / "v2_resources.json")
        modules = ["run_eval.py", "inference.py", "fusion.py"]
        if {"cav", "cav_cached"} & set(args.methods):
            modules.append("cav.py")
        for name in modules:
            shutil.copyfile(ROOT / "src" / name, tree / "src" / name)
        if args.stage == "screen":
            shutil.copyfile(ROOT / "jobs/screen_ids.json", tree / "screen_ids.json")
        if "cav_cached" in args.methods:
            if args.stage != "screen":
                ap.error("archived challenger mode is available on the screen panel only")
            cache_challengers(tree / "cached_challengers.json")
        if args.cpu_validation_ids:
            shutil.copyfile(args.cpu_validation_ids, tree / "independent_ids.json")
        run = {"stage": args.stage, "methods": args.methods, "pad_s": args.pad_s,
               "manifest_sha256": args.manifest_sha256, "cpu_smoke": args.cpu_smoke,
               "cpu_validation": bool(args.cpu_validation_ids)}
        (tree / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        for path in tree.rglob("*.py"):
            compile(path.read_bytes(), str(path.relative_to(tree)), "exec")
        bundle = bundler.build_bundled_job(tree, tree / "src/run_eval.py", ROOT / "jobs" / args.slug,
                                          metadata, [str(p.relative_to(tree)) for p in tree.rglob("*") if p.is_file()])
        print(json.dumps(bundle, indent=2))


if __name__ == "__main__":
    main()
