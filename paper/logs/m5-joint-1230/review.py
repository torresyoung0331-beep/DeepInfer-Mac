"""Sanity checks and per-shape medians for factorial.py; ratios are latency reductions."""

from pathlib import Path
from statistics import median
import json

root = Path(__file__).resolve().parent


def rows(name):
    return [json.loads(line) for line in (root / (name + ".jsonl")).read_text().splitlines()]


def reduction(a, b):
    return 100.0 * (1 - b / a)


check = rows("verify")
assert len(check) == 4 and all(d["configs"] == ["base", "selector", "scorer", "both"] for d in check)
print(
    {
        k: sum(x[k] for x in check)
        for k in ("rows", "batches", "bf16_equal_per_mode", "ordered_equal_per_mode")
    }
)
a, b = rows("forward"), rows("reverse")
assert len(a) == len(b) == 12
for x, y in zip(a, b[::-1]):
    assert all(x[k] == y[k] for k in ("capture", "start", "keys"))
    for d in (x, y):
        assert d["rounds"] == 48 and d["warmups"] == 8
        for key, v in d["trials_ns"].items():
            assert len(v) == d["rounds"] and min(v) > 0 and median(v) == d["median_ns"][key]
for name, data in (("forward", a), ("reverse", b)):
    print(name)
    for first, second in [
        ("base", "selector"),
        ("base", "scorer"),
        ("base", "both"),
        ("scorer", "both"),
        ("selector", "both"),
    ]:
        reductions = [reduction(d["median_ns"][first], d["median_ns"][second]) for d in data]
        wins = sum(x > 0 for x in reductions)
        print(
            first,
            "->",
            second,
            "median %.2f%% [%.2f%%, %.2f%%], %d/12 faster"
            % (median(reductions), min(reductions), max(reductions), wins),
        )
    pm = [reduction(d["peak_extra_bytes"]["base"], d["peak_extra_bytes"]["both"]) for d in data]
    print("peak extra bytes change %.2f%% less [%.2f%%, %.2f%%]" % (median(pm), min(pm), max(pm)))
