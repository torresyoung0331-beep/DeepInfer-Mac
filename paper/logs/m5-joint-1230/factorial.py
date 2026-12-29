"""Compare pristine dispatch, PR 78, PR 80, and the combination on real two-row captures."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from m5_two_row_ab import ATTN, FLAG, ix
from m5_pro_verify_dispatch import observe

CONFIGS = ("base", "selector", "scorer", "both")
SELECTOR = "DEEPINFER_M5_RADIX_SPLIT"
# Each mode occurs equally in every position, and each ordered transition
# occurs once within the four permutations of a balanced block.
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
assert len({(a, b) for order in ORDER for a, b in zip(order, order[1:])}) == 12


def activate(k):
    os.environ[FLAG] = str((k >> 1) & 1)
    os.environ[SELECTOR] = str(k & 1)


def check(fn, expected):
    """Observe both dispatch decisions separately from any timing."""
    captures = []
    for k in range(4):
        activate(k)
        stats = {}
        ids, (obs,) = observe(lambda: fn(stats), bool(k & 1))
        assert stats["dense_mode"] == ["short_m5_two_row" if k >= 2 else "short_query_fast"]
        assert obs["calls"] == k & 1 and obs["scores"].dtype == mx.bfloat16
        mx.eval(ids, obs["scores"])
        np.testing.assert_array_equal(np.asarray(ids), expected)
        np.testing.assert_array_equal(np.asarray(obs["ids"]), expected)
        bits = np.asarray(obs["scores"].view(mx.uint16))
        if captures:
            np.testing.assert_array_equal(bits, captures[0])
        else:
            captures.append(bits.copy())
    return captures[0].size


def time_one(fn, expected, rounds, reverse):
    timings = {name: [] for name in CONFIGS}
    peaks = {name: 0 for name in CONFIGS}
    for i in range(-8, rounds):
        order = ORDER[(-1 - i if reverse else i) % 4]
        for k in order[::-1] if reverse else order:
            activate(k)
            name = CONFIGS[k]
            stats = {}
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            t = perf_counter_ns()
            ids = fn(stats)
            mx.eval(ids)
            dt = perf_counter_ns() - t
            extra = mx.get_peak_memory() - before
            assert stats["dense_mode"] == ["short_m5_two_row" if k >= 2 else "short_query_fast"]
            np.testing.assert_array_equal(np.asarray(ids), expected)
            del ids
            if i >= 0:
                timings[name].append(dt)
                peaks[name] = max(peaks[name], extra)
    return dict(
        rounds=rounds,
        warmups=8,
        median_ns={k: median(v) for k, v in timings.items()},
        peak_extra_bytes=peaks,
        trials_ns=timings,
    )


def measure(root, capture, rounds, reverse):
    name = "m4-layer2-" + capture + ".npz"
    with np.load(root / name, allow_pickle=False) as d:
        qs, ws, keys = [mx.array(d[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible, truth = d["visible"], d["topk"]
    mx.eval(qs, ws, keys)
    positions = list(range(0, len(qs), 2))
    assert len(qs) == 2 * len(positions)
    if rounds:
        positions = [positions[0], positions[len(positions) // 2], positions[-1]]
    total = 0
    for pos in positions[::-1] if reverse else positions:
        sl = slice(pos, pos + 2)
        q, w, vis = qs[sl], ws[sl], mx.array(visible[sl], mx.int32)
        mx.eval(q, w, vis)
        width = min(len(keys), int(visible[sl].max()))
        assert 131072 <= width <= 262272 and ix._m5_two_row_layout(q, w, keys)

        def fn(stats):
            return ix.run_flash_indexer(ATTN, q, w, vis, keys, len(keys), None, profile=stats)

        total += check(fn, truth[sl])
        if rounds:
            timing = time_one(fn, truth[sl], rounds, reverse)
            print(
                json.dumps(dict(capture=name, start=pos, keys=width, reverse=reverse, **timing)),
                flush=True,
            )
    if not rounds:
        print(
            json.dumps(
                dict(
                    capture=name,
                    rows=len(qs),
                    batches=len(positions),
                    configs=CONFIGS,
                    bf16_equal_per_mode=total,
                    ordered_equal_per_mode=truth.size,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path)
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--reverse", action="store_true")
    opts = p.parse_args()
    assert opts.rounds >= 0 and opts.rounds % 4 == 0
    assert not any(key.startswith("DEEPINFER_") for key in os.environ)
    assert mx.__version__ == "0.33.0" and mx.default_device() == mx.gpu
    assert mx.device_info()["device_name"] == "Apple M5" and mx.metal.is_nax_available()
    mx.set_cache_limit(96 << 20)
    names = ["262144", "393216", "524288", "393216-coherent16"]
    for name in names[::-1] if opts.reverse else names:
        measure(opts.captures, name, opts.rounds, opts.reverse)
