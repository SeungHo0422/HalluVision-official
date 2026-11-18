from __future__ import annotations

import argparse
import json
from pathlib import Path

LABELS = ["Malware", "System", "Indicator", "Vulnerability", "Organization"]


def tv_distance(c_o: list[int], c_g: list[int]) -> float | None:
    so, sg = sum(c_o), sum(c_g)
    if so == 0 or sg == 0:
        return None
    p_o = [x / so for x in c_o]
    p_g = [x / sg for x in c_g]
    return 0.5 * sum(abs(a - b) for a, b in zip(p_o, p_g))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True)
    parser.add_argument("--summary-ner", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    orig = json.loads(Path(args.original).read_text())
    summ = json.loads(Path(args.summary_ner).read_text())

    out = {}
    for did, s in summ.items():
        o = orig.get(did)
        if o is None:
            continue
        tv = tv_distance(
            [len(set(o.get(l, []))) for l in LABELS],
            [len(set(s.get(l, []))) for l in LABELS],
        )
        if tv is not None:
            out[did] = {"_overall_": {"freq_sim": 1.0 - tv}}

    Path(args.output).write_text(json.dumps(out))
    print(f"{len(out)} docs -> {args.output}")


if __name__ == "__main__":
    main()
