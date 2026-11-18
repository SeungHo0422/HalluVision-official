from __future__ import annotations

import re
from typing import Dict, List, Optional

N_ANSWERS = 5

_CANONICAL = re.compile(r"^\s*\{[^{}]*\}\s*$", re.S)
_ANSWER_LINE = re.compile(
    r"(?:\*\*)?answer\s*(\d)\s*(?:\*\*)?\s*[::]\s*(?:\*\*)?\s*(.+?)\s*(?:\*\*)?$",
    re.I | re.M,
)
_QUESTION_LINE = re.compile(r"(?:\*\*)?question\s*(\d)\s*(?:\*\*)?\s*[::]", re.I)
_QUESTION_KEYWORD = re.compile(
    r"main\s+(MALWARE|SYSTEM|VULNERABILITY|INDICATOR|ORGANIZATION)\b", re.I
)
_KEYWORD_INDEX = {
    "MALWARE": 1, "SYSTEM": 2, "VULNERABILITY": 3, "INDICATOR": 4, "ORGANIZATION": 5,
}


def _clean_answer(text: str) -> str:
    text = text.strip().strip("`").strip()
    text = re.sub(r"^\*+|\*+$", "", text).strip()
    text = text.replace(",", " ")
    text = re.sub(r"\s+", " ", text)
    if text.lower() in {"none", "n/a", "not applicable", "no answer.", ""}:
        return "no answer"
    return text


def parse_answers(qa_text: str) -> Optional[List[str]]:
    if not qa_text or not qa_text.strip():
        return None

    text = qa_text.strip()

    if _CANONICAL.match(text):
        parts = [p.strip() for p in text.strip("{} \n").split(",")]
        if len(parts) == N_ANSWERS:
            return parts

    found: Dict[int, str] = {}
    for m in _ANSWER_LINE.finditer(text):
        idx = int(m.group(1))
        if 1 <= idx <= N_ANSWERS and idx not in found:
            found[idx] = _clean_answer(m.group(2))
    if len(found) == N_ANSWERS:
        return [found[i] for i in range(1, N_ANSWERS + 1)]

    lines = text.splitlines()
    q_positions = []
    for i, line in enumerate(lines):
        m = _QUESTION_LINE.search(line)
        if m:
            q_positions.append((int(m.group(1)), i))
    if q_positions:
        for idx, pos in q_positions:
            if not (1 <= idx <= N_ANSWERS) or idx in found:
                continue
            same_line = lines[pos].split("?", 1)
            candidate = same_line[1] if len(same_line) > 1 and same_line[1].strip() else ""
            if not candidate:
                for nxt in lines[pos + 1:]:
                    if not nxt.strip():
                        continue
                    if _QUESTION_LINE.search(nxt):
                        break
                    candidate = nxt
                    break
            if candidate:
                found[idx] = _clean_answer(candidate)
        if len(found) == N_ANSWERS:
            return [found[i] for i in range(1, N_ANSWERS + 1)]

    kw_hits = []
    for i, line in enumerate(lines):
        m = _QUESTION_KEYWORD.search(line)
        if m:
            kw_hits.append((_KEYWORD_INDEX[m.group(1).upper()], i))
    if kw_hits:
        for idx, pos in kw_hits:
            if idx in found:
                continue
            tail = lines[pos].split("?", 1)
            candidate = tail[1] if len(tail) > 1 and tail[1].strip() else ""
            if not candidate:
                for nxt in lines[pos + 1:]:
                    if not nxt.strip():
                        continue
                    if _QUESTION_KEYWORD.search(nxt):
                        break
                    candidate = nxt
                    break
            if candidate:
                found[idx] = _clean_answer(candidate)
        if len(found) == N_ANSWERS:
            return [found[i] for i in range(1, N_ANSWERS + 1)]

    return None


def normalize_qa_text(qa_text: str) -> str:
    answers = parse_answers(qa_text)
    if answers is None:
        return ""
    return "{" + ", ".join(answers) + "}"
