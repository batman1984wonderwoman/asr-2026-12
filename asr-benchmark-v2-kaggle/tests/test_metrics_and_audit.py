"""Unit tests for Strict CER, NormNum CER v2, B-CER, semantic audit, and job bundler."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bundle_job import build_bundled_job, parse_kernel_status
from src.metrics import eval_sample_metrics, normalize_num_v2, normalize_strict
from src.metrics_bcer import compute_bcer_records
from src.semantic_audit import audit_sample_semantics


def test_parse_kernel_status_terminal_and_active():
    assert parse_kernel_status('hitwanghaofan/asr-build-benchmark-v2 has status "KernelWorkerStatus.COMPLETE"') == "COMPLETE"
    assert parse_kernel_status('hitwanghaofan/asr-prepare-models has status "KernelWorkerStatus.ERROR"') == "ERROR"
    assert parse_kernel_status('hitwanghaofan/x has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"') == "CANCEL_ACKNOWLEDGED"
    assert parse_kernel_status('hitwanghaofan/x has status "KernelWorkerStatus.RUNNING"') == "RUNNING"
    assert parse_kernel_status('hitwanghaofan/x has status "KernelWorkerStatus.QUEUED"') == "QUEUED"
    assert parse_kernel_status('hitwanghaofan/x has status "COMPLETE"') == "COMPLETE"
    assert parse_kernel_status('hitwanghaofan/x has status "ERROR"') == "ERROR"


def test_normnum_v2_equivalences():
    pairs = [
        ("三百六十五元", "365元"),
        ("二零二四年", "2024年"),
        ("百分之八十", "80%"),
        ("百分之二十二点儿三", "22.3%"),
        ("百分之十", "10%"),
        ("十块钱", "10块钱"),
        ("十元", "10元"),
        ("百分之十七点儿五，很稳定。", "17.5%！很稳定"),
        ("十分钟后开始", "10分钟后开始"),
    ]
    for ref, hyp in pairs:
        m = eval_sample_metrics(ref, hyp)
        assert m["edits_normnum_v2"] == 0, f"Expected 0 edits for {ref!r} vs {hyp!r}, got {m}"


def test_normnum_v2_preserves_compliance_redlines_with_punct():
    redline_pairs = [
        ("3.5%", "35%"),
        ("3.5元", "35元"),
        ("3.5%，年化收益。", "35%！年化收益"),
        ("80%", "80"),
        ("80%。", "80，"),
        ("-5%", "5%"),
        ("+3.2%", "-3.2%"),
        ("负百分之五", "百分之五"),
        ("200万元", "200元"),
        ("200元", "200"),
        ("200万元", "200"),
        ("不保本", "保本"),
        ("没有风险", "有风险"),
        ("产品不保本，请注意。", "产品保本！请注意"),
        ("十分满意", "10分满意"),
        ("十字路口", "10字路口"),
    ]
    for ref, hyp in redline_pairs:
        m = eval_sample_metrics(ref, hyp)
        assert m["edits_normnum_v2"] > 0, (
            f"Compliance redline masked! {ref!r} vs {hyp!r} -> "
            f"{m['ref_normnum_v2']!r} vs {m['hyp_normnum_v2']!r}"
        )


def test_strict_cer_unchanged():
    m = eval_sample_metrics("三百六十五元。", "365元！")
    assert m["edits_strict"] > 0
    assert m["edits_normnum_v2"] == 0
    assert normalize_strict("80%") == "80"  # % is stripped in strict P* category


def test_bcer_official_wrapper():
    records = [
        {
            "sample_id": "s1",
            "reference": "建议配置沪深三百指数基金",
            "prediction": "建议配置沪深300指数基金",
            "entities": ["指数基金"],
        },
        {
            "sample_id": "s2",
            "reference": "这款私募产品不承诺保本",
            "prediction": "这款丝幕产品不承诺保本",
            "entities": ["私募"],
        },
    ]
    res = compute_bcer_records(records)
    assert res["entity_sample_count"] == 2
    assert res["total_entity_mentions"] == 2
    assert res["b_ref_chars"] == 6  # 指 数 基 金 (4) + 私 募 (2)
    assert res["b_edits"] == 2  # 私->丝, 募->幕
    assert abs(res["b_cer_pct"] - (2 / 6 * 100.0)) < 1e-3
    assert res["hotword"]["tp"] == 4
    assert res["hotword"]["fn"] == 2


def test_semantic_audit_flags():
    a = audit_sample_semantics(
        "本产品预期收益率3.5%，不保本，存在私募基金风险",
        "本产品预期收益率35%，保本，存在丝幕基金风险",
        entities=["私募基金"],
    )
    assert a["has_semantic_risk"] is True
    assert "numeric_or_rate_diff" in a["flags"]
    assert "negation_diff" in a["flags"]
    assert "entity_error" in a["flags"]

    b = audit_sample_semantics("这是一段很长的风险提示说明", "")
    assert "empty_output" in b["flags"]


def test_bundle_job_single_file_execution(tmp_path: Path):
    entry = tmp_path / "entry_check.py"
    # Place temporary entry inside project_root/jobs/_test_entry.py then clean up
    test_entry = PROJECT_ROOT / "jobs" / "_tmp_test_entry.py"
    try:
        test_entry.write_text(
            "import json\n"
            "from pathlib import Path\n"
            "from src.metrics import eval_sample_metrics\n"
            "cfg = json.loads(Path('config.json').read_text(encoding='utf-8'))\n"
            "m = eval_sample_metrics('百分之十', '10%')\n"
            "assert cfg['algorithm'] == 'G1_adaptive35_rolling'\n"
            "assert m['edits_normnum_v2'] == 0\n"
            "print('BUNDLE_OK')\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "job_out"
        info = build_bundled_job(
            project_root=PROJECT_ROOT,
            entry_script=test_entry,
            out_job_dir=out_dir,
            kernel_metadata={"id": "hitwanghaofan/test-bundle", "title": "test-bundle", "enable_gpu": True},
            include_rel_paths=["src/__init__.py", "src/metrics.py", "config.json"],
        )
        meta = json.loads((out_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["is_private"] is True
        assert meta["code_file"] == "run_job.py"
        assert info["bundle_sha256"] in (out_dir / "run_job.py").read_text(encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, str(out_dir / "run_job.py")],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "BUNDLE_OK" in proc.stdout
    finally:
        if test_entry.exists():
            test_entry.unlink()
