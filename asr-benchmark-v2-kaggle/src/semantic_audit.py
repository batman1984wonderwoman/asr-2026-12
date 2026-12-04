"""Compliance-sensitive semantic discrepancy locator for ASR evaluation."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.metrics import normalize_num_v2, normalize_strict

_NUM_EXPR_RE = re.compile(
    r"[+-]?\d+(?:\.\d+)?%?(?:[万亿千百十]*[元块折倍年天月个]?)?"
)
_NEG_TOKENS = (
    "不保本",
    "没有风险",
    "无风险",
    "不会",
    "不能",
    "不可",
    "不得",
    "不是",
    "不再",
    "没有",
    "没",
    "不",
    "未",
    "非",
    "无",
    "勿",
    "别",
)
_COMPLIANCE_KEYWORDS = (
    "保本",
    "刚兑",
    "承诺",
    "担保",
    "稳赚",
    "年化",
    "收益率",
    "预期收益",
    "风险",
    "亏损",
    "本金",
    "手续费",
    "赎回",
    "净值",
    "回撤",
    "基金",
    "股票",
    "信托",
    "理财",
)


def _extract_num_tokens(norm_num_text: str) -> List[str]:
    return [m.group(0) for m in _NUM_EXPR_RE.finditer(norm_num_text) if m.group(0)]


def _count_negations(text_strict: str) -> Dict[str, int]:
    # Count coarse negation occurrences on strict normalized text
    # Prioritize multi-char markers first, then single-char 不/没/无/非/未
    counts: Dict[str, int] = {}
    for tok in ("没有", "不会", "不能", "不是", "不可", "不得", "不再", "无风险", "不保本"):
        c = text_strict.count(tok)
        if c:
            counts[tok] = c
    for ch in ("不", "没", "无", "非", "未"):
        c = text_strict.count(ch)
        if c:
            counts[ch] = c
    return counts


def audit_sample_semantics(
    reference: str,
    prediction: str,
    entities: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Identify compliance-critical differences between reference and prediction.
    Returns flags and matched details for human review and semantic_cases.jsonl.
    """
    ref_s = normalize_strict(reference)
    hyp_s = normalize_strict(prediction)
    ref_n = normalize_num_v2(reference)
    hyp_n = normalize_num_v2(prediction)

    flags: List[str] = []
    details: Dict[str, Any] = {}

    # 1. Numeric / amount / percentage / decimal mismatch
    ref_nums = _extract_num_tokens(ref_n)
    hyp_nums = _extract_num_tokens(hyp_n)
    if ref_nums != hyp_nums:
        flags.append("numeric_or_rate_diff")
        details["ref_nums"] = ref_nums
        details["hyp_nums"] = hyp_nums

    # 2. Negation reversal / mismatch
    ref_neg = _count_negations(ref_s)
    hyp_neg = _count_negations(hyp_s)
    if ref_neg != hyp_neg:
        flags.append("negation_diff")
        details["ref_neg"] = ref_neg
        details["hyp_neg"] = hyp_neg

    # 3. Annotated entity or compliance keyword miss
    missed_entities: List[str] = []
    for ent in entities or []:
        ent_s = normalize_strict(ent)
        if ent_s and ent_s in ref_s and ent_s not in hyp_s:
            missed_entities.append(ent)
    if missed_entities:
        flags.append("entity_error")
        details["missed_entities"] = missed_entities

    missed_compliance = [
        kw for kw in _COMPLIANCE_KEYWORDS if kw in ref_s and kw not in hyp_s
    ]
    inserted_compliance = [
        kw for kw in _COMPLIANCE_KEYWORDS if kw not in ref_s and kw in hyp_s
    ]
    if missed_compliance or inserted_compliance:
        flags.append("compliance_keyword_diff")
        details["missed_compliance"] = missed_compliance
        details["inserted_compliance"] = inserted_compliance

    # 4. Empty output / severe omission / tail drop
    if not hyp_s:
        flags.append("empty_output")
    elif len(ref_s) >= 15 and len(hyp_s) / len(ref_s) < 0.65:
        flags.append("severe_omission")
        details["length_ratio"] = round(len(hyp_s) / len(ref_s), 3)
    elif len(ref_s) >= 20:
        tail = ref_s[-10:]
        if tail not in hyp_s and tail[:5] not in hyp_s[-20:] and tail[5:] not in hyp_s[-20:]:
            flags.append("tail_omission_candidate")

    return {
        "has_semantic_risk": len(flags) > 0,
        "flags": flags,
        "details": details,
    }


def detect_g1_context_effect(
    row_a: Dict[str, Any],
    row_b: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Compare A (qwen_native) vs B (qwen_g1) on >35s segmented samples."""
    if row_b.get("reused_from_a"):
        return None
    ed_a = int(row_a.get("edits_normnum_v2", 0))
    ed_b = int(row_b.get("edits_normnum_v2", 0))
    delta = ed_b - ed_a
    if delta == 0 and normalize_strict(row_a.get("prediction", "")) == normalize_strict(row_b.get("prediction", "")):
        return None
    effect = "improved" if delta < 0 else ("degraded" if delta > 0 else "neutral_diff")
    return {
        "sample_id": row_a.get("sample_id"),
        "effect": effect,
        "delta_edits_normnum_v2": delta,
        "edits_a": ed_a,
        "edits_b": ed_b,
        "segments": row_b.get("segments", []),
    }
