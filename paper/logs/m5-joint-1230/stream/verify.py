"""Check the recorded summaries with the standard library, without a GPU or model files."""

import json
from collections import Counter
from itertools import product
from pathlib import Path


def main():
    if not __debug__:
        raise RuntimeError("Run without python -O")
    lines = (Path(__file__).parent / "report.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    modes = [("baseline", 0)] + [("merged", k) for k in range(4)]
    expected = set(product(("0.32.4", "0.33.0"), (False, True), (262161, 524305)))
    groups = {(x["mlx"], x["packed_kv"], x["prompt"]) for x in entries}
    assert groups == expected
    counts = Counter()
    for ver, packed, n in sorted(groups):
        records = [x for x in entries if (x["mlx"], x["packed_kv"], x["prompt"]) == (ver, packed, n)]
        assert sorted((x["role"], x["mode"]) for x in records) == modes
        ref = next(x for x in records if x["role"] == "baseline")
        assert (ref["min_keys"], ref["max_keys"]) == ((n - 1) // 2, (n - 1) // 2 + 53)
        assert (ref["ids"], ref["logits"], ref["tokens"]) == (122 * 512, 77 * 8192, 66)
        for k in ("ids", "logits", "tokens"):
            counts[k] += ref[k]
        for record in records:
            mode = record["mode"]
            assert record["split_calls"] == (77 if mode & 1 else 0)
            assert record["pair_calls"] == (6 if mode & 2 else 0)
            assert record["calls"] == 77
            for key in ("prompt_sha", "answer_sha", "logits_sha", "ids_sha"):
                assert len(record[key]) == 64 and bytes.fromhex(record[key]) == bytes.fromhex(ref[key])
            for key in ("numpy", "torch", "python", "min_keys", "max_keys", "ids", "logits", "tokens"):
                assert record[key] == ref[key]
        print(f"{ver}  packed_kv={str(packed):5}  prompt={n}  4/4 match")
    print("Across all fixtures per mode:", dict(counts))


if __name__ == "__main__":
    main()
