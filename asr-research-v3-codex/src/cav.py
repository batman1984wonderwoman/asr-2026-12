"""Counterfactual acoustic verification of a transcript edit lattice."""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from src.fusion import Text, normalize_strict

SR = 16000
POLARITIES = ("可以", "应该", "允许", "建议", "同意", "保证", "需要", "会", "能")


@dataclass(frozen=True)
class Edit:
    lo: int
    hi: int
    after: str
    origin: str
    suffix_end: int


def raw_edges(text, i, j):
    if (0 < i < len(text.positions) and text.positions[i] == text.positions[i - 1]
            or 0 < j < len(text.positions) and text.positions[j] == text.positions[j - 1]):
        return None
    start = text.at(i)
    stop = text.positions[j - 1] + 1 if j > i else start
    return start, stop


def edit_lattice(base, challengers, max_edits=16, probe=False):
    """Existing ASR variants and optional synthetic minimal-pair probes."""
    try:
        base_text = Text.parse(base)
    except ValueError:
        return []
    if not base_text.chars:
        return []
    edits = {}
    for origin, challenger in challengers.items():
        try:
            other = Text.parse(challenger)
        except ValueError:
            continue
        ops = list(Levenshtein.opcodes(base_text.chars, other.chars))
        islands = []
        for op in ops:
            if op.tag == "equal":
                continue
            if islands and op.src_start - islands[-1][1] <= 2 and op.dest_start - islands[-1][3] <= 2:
                i, _, k, _ = islands[-1]
                islands[-1] = (i, op.src_end, k, op.dest_end)
            else:
                islands.append((op.src_start, op.src_end, op.dest_start, op.dest_end))
        for i, j, k, m in islands:
            if max(j - i, m - k) > 16 or (i < 3 and j + 3 > len(base_text.chars)):
                continue
            location = raw_edges(base_text, i, j)
            replacement = raw_edges(other, k, m)
            if location is None or replacement is None:
                continue
            lo, hi = location
            rlo, rhi = replacement
            suffix_end = base_text.at(min(j + 6, len(base_text.chars)))
            after = other.raw[rlo:rhi]
            key = lo, hi, normalize_strict(after)
            edits.setdefault(key, Edit(lo, hi, after, origin, suffix_end))
    if probe:
        for i in range(len(base_text.chars)):
            if i < 3 or i + 7 >= len(base_text.chars):
                continue
            word = next((w for w in POLARITIES if base_text.chars.startswith(w, i)), None)
            if word is None or base_text.chars[i - 1] in "未无别没":
                continue
            if base_text.chars[i - 1] == "不":
                lo, hi = raw_edges(base_text, i - 1, i) or (0, 0)
                if hi > lo:
                    key = lo, hi, ""
                    edits.setdefault(key, Edit(lo, hi, "", "polarity_probe", base_text.at(i + 6)))
            else:
                at = base_text.at(i)
                key = at, at, "不"
                edits.setdefault(key, Edit(at, at, "不", "polarity_probe", base_text.at(i + 6)))
            break
    return list(edits.values())[:max_edits]


def reverse_blocks(wav, samples=3840):
    """Scramble local phoneme trajectories while preserving duration and coarse energy."""
    n_full = len(wav) // samples * samples
    return np.concatenate((wav[:n_full].reshape(-1, samples)[:, ::-1].ravel(), wav[n_full:][::-1]))


def overlap_tokens(offsets, lo, hi):
    return [i for i, (start, end) in enumerate(offsets) if end > lo and start < hi and end > start]


def hypotheses(tokenizer, text, edits):
    patched = [text[:edit.lo] + edit.after + text[edit.hi:] for edit in edits]
    encoding = tokenizer([text, *patched], add_special_tokens=False, return_offsets_mapping=True)
    base_ids = encoding["input_ids"][0]
    if not base_ids or set(base_ids) & set(tokenizer.all_special_ids):
        raise ValueError("base contains reserved tokens or is empty")
    alternatives = []
    for index, edit in enumerate(edits, 1):
        alt_ids = encoding["input_ids"][index]
        if not alt_ids or set(alt_ids) & set(tokenizer.all_special_ids):
            continue
        base_span = overlap_tokens(encoding["offset_mapping"][0], edit.lo, edit.suffix_end)
        end_alt = edit.suffix_end + len(edit.after) - (edit.hi - edit.lo)
        alt_span = overlap_tokens(encoding["offset_mapping"][index], edit.lo, end_alt)
        if not base_span or not alt_span:
            continue
        # Include the same suffix characters in both hypotheses so omissions
        # must also predict the next actual phrase from the same audio.
        denom = max(len(normalize_strict(text[edit.lo:edit.hi])), len(normalize_strict(edit.after)), 1)
        denom += len(normalize_strict(text[edit.hi:edit.suffix_end]))
        alternatives.append((edit, alt_ids, base_span, alt_span, denom))
    return base_ids, alternatives


def audio_embedding(model, wav, language):
    prompt = model._build_text_prompt(context="", force_language=language)
    inputs = model.processor(text=[prompt], audio=[wav], return_tensors="pt", padding=True)
    inputs = inputs.to(model.model.device).to(model.model.dtype)
    thinker = model.model.thinker
    audio = thinker.get_audio_features(inputs["input_features"], inputs["feature_attention_mask"])
    ids = inputs["input_ids"][0]
    if int((ids == thinker.config.audio_token_id).sum()) != audio.shape[0]:
        raise RuntimeError("audio embedding length disagrees with processor placeholders")
    return ids, audio, inputs


def token_logprobs(thinker, prompt, audio, rows, offsets, pad_id):
    """One encoder result per input view, batch the alternative text branches."""
    device = prompt.device
    prefix_len = prompt.numel()
    batch = len(rows)
    maximum = prefix_len + max(map(len, rows))
    ids = torch.full((batch, maximum), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    ids[:, :prefix_len] = prompt
    for i, row in enumerate(rows):
        ids[i, prefix_len:prefix_len + len(row)] = torch.tensor(row, device=device)
        mask[i, :prefix_len + len(row)] = 1
    embeddings = thinker.get_input_embeddings()(ids)
    audio_slots = prompt == thinker.config.audio_token_id
    embeddings[:, :prefix_len][:, audio_slots, :] = audio.to(embeddings.dtype)
    positions, _ = thinker.get_rope_index(mask)
    states = thinker.model(inputs_embeds=embeddings, attention_mask=mask,
                          position_ids=positions, use_cache=False).last_hidden_state
    r_idx = torch.tensor([i for i, selected in enumerate(offsets) for _ in selected], device=device)
    t_idx = torch.tensor([prefix_len + i for selected in offsets for i in selected], device=device)
    logits = thinker.lm_head(states[r_idx, t_idx - 1]).float()
    chosen = logits.gather(1, ids[r_idx, t_idx, None]).squeeze(-1)
    scores = (chosen - torch.logsumexp(logits, dim=-1)).cpu().tolist()
    out, ix = [], 0
    for offset in offsets:
        out.append(dict(zip(offset, scores[ix:ix + len(offset)])))
        ix += len(offset)
    return out


@torch.inference_mode()
def check_forward(model, wav, text, language):
    """Validate batched hidden-state scoring against the ordinary Thinker forward."""
    tok = model.processor.tokenizer
    ids = tok(text, add_special_tokens=False)["input_ids"][:8]
    prompt, audio, inputs = audio_embedding(model, wav, language)
    thinker = model.model.thinker
    target = torch.tensor(ids, device=prompt.device)
    full = torch.cat((prompt, target))[None, :]
    reference = thinker(input_ids=full, attention_mask=torch.ones_like(full),
                        input_features=inputs["input_features"], feature_attention_mask=inputs["feature_attention_mask"],
                        use_cache=False).logits[0, len(prompt)-1:len(prompt)-1+len(ids)].float()
    expect = (reference.gather(1, target[:, None]).squeeze(1) - reference.logsumexp(dim=-1)).tolist()
    result = token_logprobs(thinker, prompt, audio, [ids], [tuple(range(len(ids)))], tok.eos_token_id)[0]
    error = max(abs(expect[i] - result[i]) for i in range(len(ids)))
    if error > 0.05:
        raise RuntimeError(f"Optimized logprob path deviates from ordinary Thinker: {error:.4f}")
    return error


@torch.inference_mode()
def verify(model, wav, text, edits, language="Chinese", contrast_weight=0.5, min_margin=0.10,
           run_silence=True):
    token = model.processor.tokenizer
    base_ids, alternatives = hypotheses(token, text, edits) if edits else ([], [])
    if not alternatives:
        return {"cav": text, "teacher_real": text, "cav_silence": text, "evidence": [],
                "audio_encodes": 0, "decoder_batches": 0, "view_latency_seconds": {}}
    views = {"real": wav, "reversed_blocks": reverse_blocks(wav)}
    if run_silence:
        views["silence"] = np.zeros_like(wav)
    by_view = {}
    view_times = {}
    batches = 0
    thinker = model.model.thinker
    for view, wave in views.items():
        started = perf_counter()
        prompt, audio, _ = audio_embedding(model, wave, language)
        by_view[view] = []
        for start in range(0, len(alternatives), 4):
            chunk = alternatives[start:start + 4]
            base_union = sorted({i for _, _, base_span, _, _ in chunk for i in base_span})
            values = token_logprobs(thinker, prompt, audio, [base_ids, *[c[1] for c in chunk]],
                                    [base_union, *[c[3] for c in chunk]], token.eos_token_id)
            batches += 1
            for (_, _, old, new, scale), alt in zip(chunk, values[1:]):
                a, b = sum(alt[i] for i in new), sum(values[0][i] for i in old)
                by_view[view].append((a - b) / scale)
        view_times[view] = perf_counter() - started
    evidence = []
    for i, (edit, _, _, _, _) in enumerate(alternatives):
        margins = {name: values[i] for name, values in by_view.items()}
        if not all(isfinite(v) for v in margins.values()):
            raise RuntimeError(f"Non-finite local margins: {margins}")
        evidence.append({
            "start": edit.lo, "end": edit.hi, "before": text[edit.lo:edit.hi],
            "after": edit.after, "origin": edit.origin,
            **margins, "contrast": margins["real"] - contrast_weight * margins["reversed_blocks"],
            "contrast_silence": margins["real"] - contrast_weight * margins.get("silence", 0.0),
        })

    def decide(score):
        accepted = []
        for row in sorted(evidence, key=lambda e: -e[score]):
            a, b = row["start"], row["end"]
            if row["origin"] == "polarity_probe" or not row["after"] or row[score] <= min_margin:
                continue
            if score != "real" and row["real"] < -0.05:
                continue
            if any(a <= r["end"] and b >= r["start"] for r in accepted):
                continue
            accepted.append(row)
        merged = text
        for row in sorted(accepted, key=lambda e: -e["start"]):
            merged = merged[:row["start"]] + row["after"] + merged[row["end"]:]
        return merged

    return {"cav": decide("contrast"), "teacher_real": decide("real"),
            "cav_silence": decide("contrast_silence"), "evidence": evidence,
            "audio_encodes": len(views), "decoder_batches": batches, "view_latency_seconds": view_times}
