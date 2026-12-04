"""Official GigaSpeechBench B-CER / U-WER / Hotword Recall wrapper (CHN.py + hotword_wer.py)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import kaldialign

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "gigaspeechbench"
if str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

import CHN as giga_chn  # noqa: E402
import hotword_wer as giga_hw  # noqa: E402


def _extract_entity_strings(entities: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for e in entities or []:
        if isinstance(e, str):
            if e.strip():
                out.append(e.strip())
        elif isinstance(e, dict):
            txt = str(e.get("text") or e.get("entity") or "").strip()
            if txt:
                out.append(txt)
    return out


def compute_bcer_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute official GigaSpeechBench B-CER, U-WER, overall normalized CER (WER in script),
    and hotword recall over a list of {sample_id, reference, prediction, entities}.

    Follows GigaSpeechBench@5f59505d:
      1. CHN.normalize() on both reference and prediction
      2. hotword_wer.tokenize(..., tochar=True) and hotword_wer.entity_tokens(..., tochar=True)
      3. kaldialign.align(..., "*") character alignment
    """
    wer_acc = giga_hw.WordError()
    u_wer_acc = giga_hw.WordError()
    b_wer_acc = giga_hw.WordError()
    hotword = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}

    entity_sample_count = 0
    total_entity_mentions = 0
    per_sample: List[Dict[str, Any]] = []

    for rec in records:
        raw_ref = str(rec.get("reference", ""))
        raw_hyp = str(rec.get("prediction", ""))
        ent_list = _extract_entity_strings(rec.get("entities", []))
        if ent_list:
            entity_sample_count += 1
            total_entity_mentions += len(ent_list)

        ref_norm = giga_chn.normalize(raw_ref)
        hyp_norm = giga_chn.normalize(raw_hyp)

        lab = giga_hw.tokenize(ref_norm, tochar=True)
        rec_toks = giga_hw.tokenize(hyp_norm, tochar=True)

        hot_set = giga_hw.entity_tokens(ent_list, tochar=True)
        hot_true_list = {t for t in hot_set if t in set(lab)}
        hot_bad_list = hot_set - hot_true_list

        ali = kaldialign.align(lab, rec_toks, giga_hw.ERR)

        s_b_ref = s_b_sub = s_b_del = s_b_ins = 0
        s_u_ref = s_u_sub = s_u_del = s_u_ins = 0

        for ref_tok, hyp_tok in ali:
            if ref_tok == giga_hw.ERR:
                wer_acc.ins += 1
                if hyp_tok in hot_true_list:
                    b_wer_acc.ins += 1
                    s_b_ins += 1
                else:
                    u_wer_acc.ins += 1
                    s_u_ins += 1
            elif hyp_tok == giga_hw.ERR:
                wer_acc.ref_words += 1
                wer_acc.dele += 1
                if ref_tok in hot_true_list:
                    b_wer_acc.ref_words += 1
                    b_wer_acc.dele += 1
                    s_b_ref += 1
                    s_b_del += 1
                else:
                    u_wer_acc.ref_words += 1
                    u_wer_acc.dele += 1
                    s_u_ref += 1
                    s_u_del += 1
            elif ref_tok != hyp_tok:
                wer_acc.ref_words += 1
                wer_acc.sub += 1
                if ref_tok in hot_true_list:
                    b_wer_acc.ref_words += 1
                    b_wer_acc.sub += 1
                    s_b_ref += 1
                    s_b_sub += 1
                else:
                    u_wer_acc.ref_words += 1
                    u_wer_acc.sub += 1
                    s_u_ref += 1
                    s_u_sub += 1
            else:
                wer_acc.ref_words += 1
                if ref_tok in hot_true_list:
                    b_wer_acc.ref_words += 1
                    s_b_ref += 1
                else:
                    u_wer_acc.ref_words += 1
                    s_u_ref += 1

        s_tp = s_fp = s_fn = s_tn = 0
        for bad_hw in hot_bad_list:
            cnt = rec_toks.count(bad_hw)
            if cnt == 0:
                hotword["tn"] += 1
                s_tn += 1
            else:
                hotword["fp"] += cnt
                s_fp += cnt

        for hw in hot_true_list:
            true_cnt = lab.count(hw)
            rec_cnt = rec_toks.count(hw)
            if rec_cnt >= true_cnt:
                hotword["tp"] += true_cnt
                hotword["fp"] += rec_cnt - true_cnt
                s_tp += true_cnt
                s_fp += rec_cnt - true_cnt
            else:
                hotword["tp"] += rec_cnt
                hotword["fn"] += true_cnt - rec_cnt
                s_tp += rec_cnt
                s_fn += true_cnt - rec_cnt

        per_sample.append(
            {
                "sample_id": rec.get("sample_id"),
                "entity_count": len(ent_list),
                "b_ref_chars": s_b_ref,
                "b_edits": s_b_sub + s_b_del + s_b_ins,
                "u_ref_chars": s_u_ref,
                "u_edits": s_u_sub + s_u_del + s_u_ins,
                "hw_tp": s_tp,
                "hw_fn": s_fn,
                "hw_fp": s_fp,
                "hw_tn": s_tn,
            }
        )

    recall = (
        hotword["tp"] / (hotword["tp"] + hotword["fn"]) * 100.0
        if (hotword["tp"] + hotword["fn"]) > 0
        else 0.0
    )

    return {
        "n_samples": len(records),
        "entity_sample_count": entity_sample_count,
        "total_entity_mentions": total_entity_mentions,
        "giga_cer_pct": round(wer_acc.get_wer(), 4),
        "u_cer_pct": round(u_wer_acc.get_wer(), 4),
        "b_cer_pct": round(b_wer_acc.get_wer(), 4),
        "hotword_recall_pct": round(recall, 4),
        "b_ref_chars": int(b_wer_acc.ref_words),
        "b_edits": int(b_wer_acc.sub + b_wer_acc.dele + b_wer_acc.ins),
        "b_sub": int(b_wer_acc.sub),
        "b_del": int(b_wer_acc.dele),
        "b_ins": int(b_wer_acc.ins),
        "u_ref_chars": int(u_wer_acc.ref_words),
        "u_edits": int(u_wer_acc.sub + u_wer_acc.dele + u_wer_acc.ins),
        "hotword": hotword,
        "per_sample": per_sample,
    }
