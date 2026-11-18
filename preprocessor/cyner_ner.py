from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

TARGETS = ["System", "Malware", "Organization", "Indicator", "Vulnerability"]


def clean(ents):
    seen, out = set(), []
    for e in ents:
        if len(e) <= 2 or e in seen:
            continue
        seen.add(e)
        out.append(e)
    return out


def extract(model, text):
    import nltk

    raw = {t: [] for t in TARGETS}
    for sent in nltk.sent_tokenize(text):
        if not sent.strip():
            continue
        for ent in model.get_entities(sent):
            if ent.entity_type in TARGETS:
                raw[ent.entity_type].append(ent.text)
    return {t: clean(raw[t]) for t in TARGETS}


def run_set(model, docs, text_key, out_path, label):
    results = {}
    t0 = time.time()
    for n, d in enumerate(docs, 1):
        doc_id = d["id"]
        results[str(doc_id)] = {"id": doc_id, **extract(model, d.get(text_key) or "")}
        if n % 25 == 0 or n == len(docs):
            el = time.time() - t0
            print(f"[{label}] {n}/{len(docs)}  {el:.0f}s  eta {el / n * (len(docs) - n):.0f}s",
                  flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"[{label}] -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="CyNER entity extraction")
    ap.add_argument("--input", required=True,
                    help="JSON list (or dict) of records with an id and the text field")
    ap.add_argument("--text-key", default="summary_text")
    ap.add_argument("--output", required=True)
    ap.add_argument("--ckpt", default=os.environ.get("CYNER_CKPT", "cyner_ckpt"),
                    help="fine-tuned CyNER checkpoint dir (env CYNER_CKPT)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import cyner
    import nltk

    with open(args.input, encoding="utf-8") as f:
        raw = json.load(f)
    records = list(raw.values()) if isinstance(raw, dict) else raw
    docs = [{"id": r.get("id", i), args.text_key: r.get(args.text_key) or ""}
            for i, r in enumerate(records)]
    if args.limit:
        docs = docs[: args.limit]

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    model = cyner.CyNER(transformer_model=args.ckpt, use_heuristic=True, flair_model="ner")
    run_set(model, docs, args.text_key, args.output, os.path.basename(args.output))


if __name__ == "__main__":
    main()
