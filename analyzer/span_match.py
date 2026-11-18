from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.\-_][A-Za-z0-9]+)*")


def tokenize(span: str) -> List[str]:
    if not span:
        return []
    return [t.lower() for t in _TOKEN_RE.findall(span)]


def token_f1(pred: str, gold: str) -> float:
    p_tokens = tokenize(pred)
    g_tokens = tokenize(gold)
    if not p_tokens or not g_tokens:
        return 0.0
    p_set, g_set = set(p_tokens), set(g_tokens)
    common = p_set & g_set
    if not common:
        return 0.0
    p = len(common) / len(p_set)
    r = len(common) / len(g_set)
    return 2 * p * r / (p + r)


def jaccard(pred: str, gold: str) -> float:
    p_set = set(tokenize(pred))
    g_set = set(tokenize(gold))
    if not p_set and not g_set:
        return 0.0
    union = p_set | g_set
    if not union:
        return 0.0
    return len(p_set & g_set) / len(union)


def best_token_f1(pred: str, gold_entities: Iterable[str]) -> float:
    return max((token_f1(pred, g) for g in gold_entities), default=0.0)


def best_jaccard(pred: str, gold_entities: Iterable[str]) -> float:
    return max((jaccard(pred, g) for g in gold_entities), default=0.0)


def relaxed_match(
    pred: str,
    gold_entities: Iterable[str],
    f1_threshold: float = 0.5,
) -> bool:
    p_low = (pred or "").lower().strip()
    if not p_low:
        return False
    for g in gold_entities:
        g_low = (g or "").lower().strip()
        if not g_low:
            continue
        if p_low == g_low or p_low in g_low or g_low in p_low:
            return True
        if token_f1(pred, g) >= f1_threshold:
            return True
    return False


def exact_match(pred: str, gold_entities: Iterable[str]) -> bool:
    p_low = (pred or "").lower().strip()
    if not p_low:
        return False
    return p_low in {(g or "").lower().strip() for g in gold_entities}


def score_doc_label(
    pred: str,
    gold_entities: Sequence[str],
    match_mode: str = "exact",
    f1_threshold: float = 0.5,
) -> Tuple[int, float]:
    if not pred or pred.lower().strip() == "no answer":
        return 0, 0.0
    if match_mode == "exact":
        return (1 if exact_match(pred, gold_entities) else 0), 1.0 if exact_match(pred, gold_entities) else 0.0
    if match_mode == "token_f1":
        s = best_token_f1(pred, gold_entities)
        return (1 if s >= f1_threshold else 0), s
    if match_mode == "jaccard":
        s = best_jaccard(pred, gold_entities)
        return (1 if s >= f1_threshold else 0), s
    if match_mode == "relaxed":
        return (1 if relaxed_match(pred, gold_entities, f1_threshold) else 0), 1.0 if relaxed_match(pred, gold_entities, f1_threshold) else 0.0
    raise ValueError(f"Unknown match_mode: {match_mode}")
