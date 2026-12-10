"""Offline evaluation metrics across datasets."""

from __future__ import annotations

import itertools
import math
import re
import string
from collections import Counter

_CN_PUNCT = (
    "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～"
    "｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
)
_ALL_PUNCT = set(string.punctuation + _CN_PUNCT)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_zh_answer(text):
    return "".join(
        ch
        for ch in str(text or "").lower()
        if ch not in _ALL_PUNCT and not ch.isspace()
    )


def _token_f1(pred_tokens, gold_tokens):
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _zh_tokens(text):
    try:
        import jieba  # type: ignore

        raw_tokens = jieba.cut(str(text), cut_all=False)
    except ImportError:
        raw_tokens = re.findall(r"[\u3400-\u9fff]|[a-z0-9]+", str(text).lower())
    tokens = [normalize_zh_answer(t) for t in raw_tokens]
    return [t for t in tokens if t]


def qa_f1_zh_score(prediction, ground_truth):
    pred_toks = _zh_tokens(prediction)
    gold_toks = _zh_tokens(ground_truth)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    return _token_f1(pred_toks, gold_toks)


def char_f1_zh_score(prediction, ground_truth):
    a = list(normalize_zh_answer(prediction))
    b = list(normalize_zh_answer(ground_truth))
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return _token_f1(a, b)


def em_zh_score(prediction, ground_truth):
    return float(normalize_zh_answer(prediction) == normalize_zh_answer(ground_truth))


def _parse_finqa_scalar(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (
            ("num", float(value)) if math.isfinite(float(value)) else ("invalid", None)
        )
    text = str(value or "").strip().lower()
    if text in ("yes", "no"):
        return "bool", text
    if text in ("", "unknown", "none"):
        return "abstain", None
    if text.endswith("%"):
        text = text[:-1].strip()
        try:
            num = float(text) / 100.0
            return ("num", num) if math.isfinite(num) else ("invalid", None)
        except ValueError:
            return "invalid", None
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?", text):
        num = float(text)
        return ("num", num) if math.isfinite(num) else ("invalid", None)
    return "invalid", None


def score_finqa(pred_answer, gold_exe_ans, ok=True):
    if not ok:
        return {"em": 0.0, "tolerant": 0.0, "primary": 0.0, "parsed": False}
    kind, pred = _parse_finqa_scalar(pred_answer)
    if kind in ("abstain", "invalid"):
        return {"em": 0.0, "tolerant": 0.0, "primary": 0.0, "parsed": False}
    em = tolerant = False
    if isinstance(gold_exe_ans, str):
        em = tolerant = kind == "bool" and pred == gold_exe_ans.strip().lower()
    elif kind == "num":
        gold = float(gold_exe_ans)
        em = round(pred, 5) == gold
        tolerant = abs(pred - gold) <= max(1e-5, 1e-3 * abs(gold))
    return {
        "em": float(em),
        "tolerant": float(tolerant),
        "primary": float(em),
        "parsed": True,
    }


def _normalize_en(text):
    s = str(text or "").lower().strip()
    s = _ARTICLES.sub(" ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def _to_number(text):
    cleaned = str(text or "").strip().replace(",", "")
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    try:
        val = float(cleaned)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _tatqa_answer_list(answer, answer_type):
    if answer_type in ("span", "multi-span"):
        return [str(x) for x in answer] if isinstance(answer, list) else [str(answer)]
    if answer_type == "count":
        try:
            return [str(int(float(answer)))]
        except (TypeError, ValueError):
            return [str(answer)]
    return [str(answer)]


def _bag_f1(pred_bag, gold_bag):
    if not pred_bag and not gold_bag:
        return 1.0
    if not pred_bag or not gold_bag:
        return 0.0
    inter = len(pred_bag & gold_bag)
    p = inter / len(pred_bag)
    r = inter / len(gold_bag)
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _aligned_bag_f1(pred_spans, gold_spans):
    pred_bags = [set(_normalize_en(s).split()) for s in pred_spans]
    gold_bags = [set(_normalize_en(s).split()) for s in gold_spans]
    n_g, n_p = len(gold_bags), len(pred_bags)
    denom = max(n_g, n_p, 1)
    if n_g == 0 or n_p == 0:
        return 1.0 if (n_g == 0 and n_p == 0) else 0.0
    matrix = [[_bag_f1(pb, gb) for pb in pred_bags] for gb in gold_bags]
    if n_g <= 6 and n_p <= 6:
        best = 0.0
        if n_g <= n_p:
            for cols in itertools.permutations(range(n_p), n_g):
                best = max(best, sum(matrix[r][c] for r, c in enumerate(cols)))
        else:
            for rows in itertools.permutations(range(n_g), n_p):
                best = max(best, sum(matrix[r][c] for c, r in enumerate(rows)))
        return round(best / denom, 2)
    # Greedy fallback for unexpectedly large span lists
    used_p = set()
    total = 0.0
    for r in range(n_g):
        best_c = max(
            (c for c in range(n_p) if c not in used_p),
            key=lambda c: matrix[r][c],
            default=None,
        )
        if best_c is not None:
            used_p.add(best_c)
            total += matrix[r][best_c]
    return round(total / denom, 2)


def score_tatqa(pred_answer, pred_scale, gold_question, ok=True):
    if not ok or pred_answer is None:
        return {"em": 0.0, "f1": 0.0, "scale": 0.0, "primary": 0.0, "parsed": False}
    pred_scale_norm = str(pred_scale or "").strip().lower()
    gold_scale_norm = str(gold_question.get("scale") or "").strip().lower()
    scale_ok = pred_scale_norm == gold_scale_norm

    answer_type = gold_question.get("answer_type", "span")
    gold_list = _tatqa_answer_list(gold_question["answer"], answer_type)
    pred_list = (
        [str(x) for x in pred_answer]
        if isinstance(pred_answer, list)
        else [str(pred_answer)]
    )

    if answer_type == "arithmetic":
        gold_num = _to_number(gold_list[0])
        pred_num = _to_number(pred_list[0]) if len(pred_list) == 1 else None
        if gold_num is not None and pred_num is not None:
            em = f1 = float(round(pred_num, 2) == round(gold_num, 2))
        else:
            norm_p = _normalize_en(pred_list[0])
            norm_g = _normalize_en(gold_list[0])
            em = f1 = float(norm_p == norm_g)
    else:
        norm_pred = [_normalize_en(s) for s in pred_list]
        norm_gold = [_normalize_en(s) for s in gold_list]
        em = float(
            set(norm_pred) == set(norm_gold) and len(norm_pred) == len(norm_gold)
        )
        f1 = _aligned_bag_f1(pred_list, gold_list)

    if not scale_ok:
        em = 0.0
        f1 = 0.0
    return {
        "em": float(em),
        "f1": float(f1),
        "scale": float(scale_ok),
        "primary": float(f1),
        "parsed": True,
    }


def score_university(pred_answer, gold_answer, ok=True):
    if not ok or pred_answer is None:
        return {"em": 0.0, "char_f1": 0.0, "primary": 0.0, "parsed": False}
    em = em_zh_score(pred_answer, gold_answer)
    cf1 = char_f1_zh_score(pred_answer, gold_answer)
    return {"em": em, "char_f1": cf1, "primary": cf1, "parsed": True}


def score_multifieldqa_zh(pred_answer, gold_answers, ok=True):
    if not ok or pred_answer is None or not gold_answers:
        return {
            "qa_f1_zh": 0.0,
            "em": 0.0,
            "char_f1": 0.0,
            "primary": 0.0,
            "parsed": False,
        }
    qa_f1 = max(qa_f1_zh_score(pred_answer, g) for g in gold_answers)
    em = max(em_zh_score(pred_answer, g) for g in gold_answers)
    cf1 = max(char_f1_zh_score(pred_answer, g) for g in gold_answers)
    return {
        "qa_f1_zh": float(qa_f1),
        "em": float(em),
        "char_f1": float(cf1),
        "primary": float(qa_f1),
        "parsed": True,
    }
