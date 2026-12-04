"""Reference-free text alignment and conservative audio-window stitching."""
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from src.metrics import normalize_strict


@dataclass(frozen=True)
class Text:
    raw: str
    chars: str
    positions: tuple[int, ...]

    @classmethod
    def parse(cls, raw):
        chunks = [normalize_strict(c) for c in raw]
        chars = "".join(chunks)
        if chars != normalize_strict(raw):
            # Cross-codepoint Unicode normalization can make raw offsets ambiguous.
            raise ValueError("normalization crosses raw code point boundaries")
        offsets = tuple(i for i, chunk in enumerate(chunks) for _ in chunk)
        return cls(raw, chars, offsets)

    def at(self, index):
        if index == len(self.positions):
            return len(self.raw)
        return self.positions[index]

    def span(self, start, end):
        if start == end:
            return ""
        return self.raw[self.at(start):self.positions[end - 1] + 1]


def stitch(windows, overlap_s):
    """Only splice across a unique exact overlap. Return None when a seam is ambiguous."""
    try:
        texts = [Text.parse(w["text"]) for w in windows]
    except ValueError:
        return None, []
    if any(not t.chars for t in texts):
        return None, []
    starts = [0]
    ends = []
    seams = []
    for i, (left, right) in enumerate(zip(texts, texts[1:])):
        # A broad, bounded search around the physical overlap. Require every
        # plausible >=5-character match to imply the same relative alignment.
        lp = min(len(left.chars), max(10, round(len(left.chars) * overlap_s / windows[i]["seconds"] * 1.6) + 4))
        rp = min(len(right.chars), max(10, round(len(right.chars) * overlap_s / windows[i + 1]["seconds"] * 1.6) + 4))
        left_search = left.chars[-lp:]
        right_search = right.chars[:rp]
        offsets = {}
        for a in range(max(0, lp - 4)):
            anchor = left_search[a:a + 5]
            if left_search.count(anchor) != 1 or right_search.count(anchor) != 1:
                continue
            b = right_search.index(anchor)
            a_full = len(left.chars) - lp + a
            cut_left, cut_right = a_full + 3, b + 3
            if cut_left <= starts[-1] or cut_right >= len(right.chars):
                continue
            # Favor the middle of the shared audio under both local speech rates.
            l_expect = len(left.chars) * overlap_s / (2 * windows[i]["seconds"])
            r_expect = len(right.chars) * overlap_s / (2 * windows[i + 1]["seconds"])
            loss = abs((len(left.chars) - cut_left) - l_expect) + abs(cut_right - r_expect)
            shift = a_full - b
            candidate = (loss, cut_left, cut_right)
            offsets[shift] = min(candidate, offsets.get(shift, candidate))
        if len(offsets) != 1:
            return None, seams
        _, cut_left, cut_right = next(iter(offsets.values()))
        ends.append(cut_left)
        starts.append(cut_right)
        seams.append({"left_window": i, "left_char": cut_left, "right_char": cut_right})
    ends.append(len(texts[-1].chars))
    return "".join(t.raw[t.at(start):t.at(end)] for t, start, end in zip(texts, starts, ends)), seams


def corroborate(base, alternative, verifier, anchor=4, max_change=12):
    """Apply a local alternative only when a third view agrees between unique anchors."""
    try:
        b, a, v = (Text.parse(t) for t in (base, alternative, verifier))
    except ValueError:
        return base, []
    chunks = list(Levenshtein.opcodes(b.chars, a.chars))
    changes = []
    for left, diff, right in zip(chunks, chunks[1:], chunks[2:]):
        if left.tag != "equal" or diff.tag == "equal" or right.tag != "equal":
            continue
        i, j = diff.src_start, diff.src_end
        k, m = diff.dest_start, diff.dest_end
        if max(j - i, m - k) > max_change or m == k:
            # Deletion-only amendments would suppress content on agreement alone.
            continue
        if left.src_end - left.src_start < anchor or right.src_end - right.src_start < anchor:
            continue
        lkey = b.chars[i - anchor:i]
        rkey = b.chars[j:j + anchor]
        replacement = a.chars[k:m]
        if not all(t.chars.count(lkey) == t.chars.count(rkey) == 1 for t in (b, a, v)):
            continue
        if lkey + replacement + rkey not in v.chars:
            continue
        raw_l = b.at(i)
        raw_r = b.positions[j - 1] + 1 if j > i else raw_l
        if (0 < i < len(b.positions) and b.positions[i] == b.positions[i - 1]
                or 0 < j < len(b.positions) and b.positions[j] == b.positions[j - 1]):
            continue
        changes.append({"start": raw_l, "end": raw_r, "before": b.raw[raw_l:raw_r],
                        "after": a.span(k, m), "left_anchor": lkey, "right_anchor": rkey})
    for c in reversed(changes):
        base = base[:c["start"]] + c["after"] + base[c["end"]:]
    return base, changes


def bayes_candidate(candidates, scores):
    """Rank provided transcripts by expected character-edit loss over beam hypotheses."""
    import math

    chars = [normalize_strict(t) for t in candidates]
    peak = max(scores)
    # Scores are length-normalized beam rank scores, used only as relative
    # weights within this one audio/prompt. They are not calibrated posteriors.
    weights = [math.exp(s - peak) for s in scores]
    risks = [sum(w * Levenshtein.distance(a, b) for b, w in zip(chars, weights)) for a in chars]
    return min(range(len(chars)), key=risks.__getitem__)
