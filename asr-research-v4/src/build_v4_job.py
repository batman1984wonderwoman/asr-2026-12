"""Bundle and prepare private Kaggle GPU jobs for ASR Research v4."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT.parent
V2 = DAILY / "asr-benchmark-v2-kaggle"
V3 = DAILY / "asr-research-v3-codex"

IND_MANIFESTS = {
    "independent_60": {
        "dataset": "hitwanghaofan/asr-research-v3-codex-independent-1204",
        "sha256": "fc328eb0936f518a36a1ba5754c81ba8852b72722f38ac1547f79c38b34a3e70",
    },
    "independent_medium_24": {
        "dataset": "hitwanghaofan/asr-research-v3-codex-medium-1204",
        "sha256": "88f63cb812d13ae9b1da52642b4a89ef9a26b85f9754f340bfc6a4f5668ad8bf",
    },
}


def build_speed_deep_ids() -> list[str]:
    screen_ids = set(json.loads((V3 / "jobs/screen_ids.json").read_text(encoding="utf-8")))
    v2_manifest = [json.loads(l) for l in (V2 / "data/manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    med_ids = {r["sample_id"] for r in v2_manifest if 15.0 < r["duration_s"] <= 35.0}
    return sorted(screen_ids | med_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("speed_deep", "holdout_all", "llm_context", "wave2_v2", "wave2_holdout"))
    ap.add_argument("--slug", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--hints-file", type=Path)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("frozen_bundler", V2 / "src/bundle_job.py")
    bundler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bundler)

    resources = json.loads((V2 / "kaggle_resources.json").read_text(encoding="utf-8"))
    frozen = resources["frozen_resources"]

    dataset_sources = []
    run_cfg = {"stage": args.stage, "methods": args.methods}
    if args.stage in ("holdout_all", "wave2_holdout"):
        dataset_sources = [v["dataset"] for v in IND_MANIFESTS.values()]
        run_cfg["independent_manifests"] = {k: v["sha256"] for k, v in IND_MANIFESTS.items()}

    metadata = {
        "id": f'{resources["account"]}/{args.slug}',
        "title": args.slug,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": dataset_sources,
        "kernel_sources": [frozen[k]["kernel_id"] for k in ("benchmark_v2", "models_and_wheels")],
        "model_sources": [frozen["qwen3_asr_1_7b"]["model_source"]],
        "competition_sources": [],
    }

    is_wave2 = args.stage.startswith("wave2_")
    entry_script = "src/run_v4_wave2.py" if is_wave2 else "src/run_v4.py"

    jobs_dir = ROOT / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=jobs_dir) as tmp:
        tree = Path(tmp)
        (tree / "src").mkdir()
        for name in ("__init__.py", "g1_adaptive.py", "metrics.py", "kaggle_paths.py"):
            shutil.copyfile(V2 / "src" / name, tree / "src" / name)
        shutil.copyfile(V2 / "config.json", tree / "config.json")
        shutil.copyfile(V2 / "kaggle_resources.json", tree / "v2_resources.json")
        v4_mods = ["audio_ops.py", "run_v4_wave2.py", "logit_algorithms.py"] if is_wave2 else ["audio_ops.py", "run_v4.py"]
        for name in v4_mods:
            shutil.copyfile(ROOT / "src" / name, tree / "src" / name)

        if args.stage in ("speed_deep", "wave2_v2"):
            ids = build_speed_deep_ids()
            (tree / "sample_ids.json").write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
            print(f"{args.stage} sample_ids: {len(ids)}")
        elif args.stage == "llm_context":
            assert args.ids_file and args.hints_file, "llm_context requires --ids-file and --hints-file"
            shutil.copyfile(args.ids_file, tree / "sample_ids.json")
            shutil.copyfile(args.hints_file, tree / "llm_hints.json")

        (tree / "run.json").write_text(json.dumps(run_cfg, indent=2) + "\n", encoding="utf-8")

        for py in tree.rglob("*.py"):
            compile(py.read_bytes(), str(py.relative_to(tree)), "exec")

        out_dir = jobs_dir / args.slug
        files = [str(p.relative_to(tree)) for p in tree.rglob("*") if p.is_file()]
        info = bundler.build_bundled_job(tree, tree / entry_script, out_dir, metadata, files)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
