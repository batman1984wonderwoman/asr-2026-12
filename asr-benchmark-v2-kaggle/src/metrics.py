"""Text normalization and CER evaluation metrics (Strict CER + NormNum CER v2)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict

from jiwer import process_characters

_CN_DIG: Dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNIT: Dict[str, int] = {"十": 10, "百": 100, "千": 1000}
_NON_NUM_IDIOMS = {
    "一下",
    "一起",
    "一直",
    "一样",
    "一定",
    "一般",
    "一些",
    "一点",
    "一切",
    "十分",
    "一边",
    "一面",
    "一会",
    "一会儿",
    "一时",
    "一贯",
    "一向",
    "一再",
    "一致",
    "一旦",
    "不一",
    "一一",
    "万一",
}
_KEEP_NUM_SYMBOLS = {"%", ".", "+", "-"}


def normalize_strict(text: str) -> str:
    """Strict CER normalization: NFKC, lowercase, strip whitespace and all P* punctuation."""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(
        c for c in s if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def _cn_int_to_str(s: str, allow_single_digit: bool = False) -> str:
    """Convert unambiguous Chinese integer (<10000) or digit-by-digit year/code to Arabic digits."""
    if not s or s in _NON_NUM_IDIOMS:
        return s
    if s.isdigit():
        return s
    if len(s) == 1:
        if s == "十":
            return "10"
        if allow_single_digit and s in _CN_DIG:
            return str(_CN_DIG[s])
        return s

    # Digit-by-digit reading without units, e.g. 二零二四 -> 2024
    if all(c in _CN_DIG for c in s) and len(s) >= 2:
        return "".join(str(_CN_DIG[c]) for c in s)

    # Standard Chinese integer with 十/百/千 (< 10000); keep 万/亿 boundaries outside
    if any(c in _CN_UNIT for c in s) and all(c in _CN_DIG or c in _CN_UNIT for c in s):
        total = 0
        cur = 0
        seen_units = []
        for ch in s:
            if ch in _CN_DIG:
                cur = _CN_DIG[ch]
            else:
                unit = _CN_UNIT[ch]
                # Guard against malformed repeated/ascending units like 二百三百
                if seen_units and unit >= seen_units[-1]:
                    return s
                seen_units.append(unit)
                if cur == 0 and ch == "十":
                    cur = 1
                total += cur * unit
                cur = 0
        total += cur
        return str(total)
    return s


def _replace_decimal(m: re.Match[str]) -> str:
    int_raw, frac_raw = m.group(1), m.group(2)
    int_str = _cn_int_to_str(int_raw, allow_single_digit=True)
    # Only convert if int_raw resolved to digits, otherwise leave untouched
    if not int_str.isdigit():
        return m.group(0)
    frac_str = "".join(str(_CN_DIG[c]) if c in _CN_DIG else c for c in frac_raw)
    return f"{int_str}.{frac_str}"


def _replace_percent(m: re.Match[str]) -> str:
    inner = m.group(1)
    if "." in inner:
        int_part, frac_part = inner.split(".", 1)
        conv_int = _cn_int_to_str(int_part, allow_single_digit=True)
        if conv_int.isdigit():
            return f"{conv_int}.{frac_part}%"
        return m.group(0)
    conv = _cn_int_to_str(inner, allow_single_digit=True)
    if conv.isdigit():
        return f"{conv}%"
    return m.group(0)


def normalize_num_v2(text: str) -> str:
    """
    NormNum CER v2 normalization:
    - NFKC + lowercase
    - Remove erhua in decimals (二十二点儿三 -> 二十二点三)
    - Convert Chinese decimals (X点Y -> X.Y)
    - Convert Chinese percentages (百分之X -> X%, including 百分之十 -> 10%)
    - Convert multi-char Chinese integers and standalone 十 (e.g. 十元 -> 10元),
      preserving 万/亿 magnitude words and non-numeric idioms (十分/一下/万一...)
    - Strip whitespace and P* punctuation EXCEPT whitelist {'%', '.', '+', '-'}
    """
    s = unicodedata.normalize("NFKC", str(text)).lower()

    # 1. Clean erhua inside decimal expressions: 二十二点儿三 -> 二十二点三
    s = re.sub(
        r"(?<=[零〇一二两三四五六七八九十百千0-9])点儿(?=[零〇一二三四五六七八九0-9])",
        "点",
        s,
    )

    # 2. Chinese decimal X点Y -> X.Y
    s = re.sub(
        r"([零〇一二两三四五六七八九十百千0-9]+)点([零〇一二三四五六七八九0-9]+)",
        _replace_decimal,
        s,
    )

    # 3. Percentage 百分之X -> X%
    s = re.sub(
        r"百分之([零〇一二两三四五六七八九十百千0-9]+(?:\.[0-9]+)?)",
        _replace_percent,
        s,
    )

    # 4. Multi-character Chinese integers (excluding idioms)
    s = re.sub(
        r"[零〇一二两三四五六七八九十百千]{2,}",
        lambda m: _cn_int_to_str(m.group(0), allow_single_digit=False),
        s,
    )

    # 5. Standalone 十 in unambiguous numeric contexts (e.g. 十元, 十块钱, 十分钟, 十万)
    # Exclude non-numeric idioms: 十分(?!钟), 十足, 十字, 十全, 十美, 十拿, 十万火急
    s = re.sub(
        r"(?<![零〇一二两三四五六七八九十百千0-9])十(?![零〇一二两三四五六七八九十百千0-9]|分(?!钟)|足|字|全|美|拿|万火急)",
        "10",
        s,
    )

    # 6. Strip whitespace and P* punctuation except numeric whitelist {'%', '.', '+', '-'}
    out = []
    for c in s:
        if c.isspace():
            continue
        if c in _KEEP_NUM_SYMBOLS:
            out.append(c)
        elif not unicodedata.category(c).startswith("P"):
            out.append(c)
    return "".join(out)


def _char_edits(ref_n: str, hyp_n: str) -> Dict[str, int]:
    if not ref_n:
        return {"ref_len": 0, "sub": 0, "del": 0, "ins": len(hyp_n), "edits": len(hyp_n)}
    res = process_characters(ref_n, hyp_n)
    edits = int(res.substitutions + res.deletions + res.insertions)
    return {
        "ref_len": len(ref_n),
        "sub": int(res.substitutions),
        "del": int(res.deletions),
        "ins": int(res.insertions),
        "edits": edits,
    }


def eval_sample_metrics(ref: str, hyp: str) -> Dict[str, Any]:
    """End-to-end sample evaluation returning both Strict CER and NormNum CER v2 fields."""
    r1, h1 = normalize_strict(ref), normalize_strict(hyp)
    d1 = _char_edits(r1, h1)

    r2, h2 = normalize_num_v2(ref), normalize_num_v2(hyp)
    d2 = _char_edits(r2, h2)

    return {
        "ref_strict": r1,
        "hyp_strict": h1,
        "ref_len_strict": d1["ref_len"],
        "edits_strict": d1["edits"],
        "sub_strict": d1["sub"],
        "del_strict": d1["del"],
        "ins_strict": d1["ins"],
        "cer_strict": round(d1["edits"] / d1["ref_len"], 6) if d1["ref_len"] else (0.0 if d1["edits"] == 0 else 1.0),
        "ref_normnum_v2": r2,
        "hyp_normnum_v2": h2,
        "ref_len_normnum_v2": d2["ref_len"],
        "edits_normnum_v2": d2["edits"],
        "sub_normnum_v2": d2["sub"],
        "del_normnum_v2": d2["del"],
        "ins_normnum_v2": d2["ins"],
        "cer_normnum_v2": round(d2["edits"] / d2["ref_len"], 6) if d2["ref_len"] else (0.0 if d2["edits"] == 0 else 1.0),
    }
