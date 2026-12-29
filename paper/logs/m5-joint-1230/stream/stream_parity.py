"""Exercise DeepInfer's public LLM.stream on random tiny on-disk weights, including actual reused turns."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import test_parity as T
import tiny_ckpt
from deepinfer_mac.engine import LLM, SamplingParams
from deepinfer_mac.model import flash_indexer_mlx as ix

CONFIG = dict(
    n_layers=4,
    n_mtp_layers=0,
    compress_ratios=(0, 0, 2, 2),
    kv_source_layers=(2,),
    index_source_layers=(2,),
    candidate_source_layer=-1,
    index_n_heads=32,
    index_head_dim=128,
    index_topk=512,
    candidate_topk_blocks=2048,
    candidate_block_size=8,
    vocab_size=8192,
    original_seq_len=65536,
    rope_factor=16,
    compress_rope_theta=160000.0,
)
SIZE = (2, 2, 1, 8, 2, 3, 16, 2, 2, 2)


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def suite(root, prompt_length, mode, packed):
    os.environ["DEEPINFER_M5_RADIX_SPLIT"] = str(mode & 1)
    os.environ["DEEPINFER_M5_TWO_ROW"] = str(mode >> 1)
    rng = np.random.default_rng(20261229)
    initial = rng.integers(100, 8192, size=prompt_length, dtype="i4")
    prompt = initial.tolist()
    sp = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True, seed=0, blacklist=(0, 2))
    engine = LLM(
        root,
        expert_cache_gb=0.02,
        bounded_replay=True,
        prefill_chunk=512,
        keep_tokens=16,
        speculative=False,
        packed_kv=packed,
    )
    mx.set_cache_limit(96 << 20)
    original, index, radix = engine.model.forward, ix.run_flash_indexer, ix._packed_radix_topk
    answers, logits, selected = [], [], []
    paths = []

    # Record actual kernel dispatch separately from the token/logit comparison.
    def mark(*args, **kw):
        paths[-1]["packed"] += 1
        return radix(*args, **kw)

    def trace(*args, **kw):
        profile = {}
        paths.append(dict(rows=len(args[1]), width=args[5], packed=0))
        idx = index(*args, **kw, profile=profile)
        paths[-1]["mode"] = profile.get("dense_mode")
        arr = np.asarray(idx).copy()
        assert (np.diff(arr, axis=-1) > 0).all() and (arr >= 0).all() and (arr < np.asarray(args[3])[:, None]).all()
        selected.append(arr)
        return idx

    # Evaluate cache updates between non-final prefill chunks. No timings are taken.
    def flush(st, tokens, *args, **kw):
        result = original(st, tokens, *args, **kw)
        if result is None:
            cache = st.comp[2]
            mx.eval(*(r.kv for r in st.rings), cache.kv.buf, cache.index_k.buf)
        else:
            arr = np.asarray(result).copy()
            assert np.isfinite(arr).all() and arr.shape == (1, 8192) and arr.dtype == np.float32
            logits.append(arr)
        return result

    try:
        with (
            patch.object(engine.model, "forward", flush),
            patch.object(ix, "run_flash_indexer", trace),
            patch.object(ix, "_packed_radix_topk", mark),
        ):
            for rows in (None, *SIZE):
                # The last sampled token has not been fed. With n more prompt IDs
                # _feed_body sees exactly n rows before the final prompt token.
                if rows is not None:
                    prompt.extend(answers[-1])
                    prompt.extend(rng.integers(100, 8192, size=rows, dtype="i4").tolist())
                start = len(paths)
                ans = [e.token_id for e in engine.stream(prompt, sp)]
                reuse = engine.last_stats["reused_tokens"]
                assert len(ans) == sp.max_tokens
                assert reuse == (0 if rows is None else len(prompt) - rows - 1)
                assert paths[start]["rows"] == (16 if rows is None else rows)
                answers.append(ans)
    finally:
        engine.close()
    scores = np.vstack(logits).view("u4")
    picks = np.vstack(selected)
    answer = np.array(answers, dtype="i4")
    assert len(paths) == len(logits) == len(answers) * (sp.max_tokens + 1)
    widths = [p["width"] for p in paths]
    assert min(widths) >= 131072 and max(widths) <= 262272
    assert all(p["packed"] == (mode & 1) for p in paths)
    assert all((p["mode"] == ["short_m5_two_row"]) == (mode >= 2 and p["rows"] == 2) for p in paths)
    assert sum(p["rows"] == 2 for p in paths) == SIZE.count(2)
    return dict(logits=scores, ids=picks, answer=answer), dict(
        mlx=mx.__version__,
        torch=T.torch.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        mode=mode,
        prompt=prompt_length,
        prompt_sha=sha(initial),
        packed_kv=packed,
        split_calls=sum(p["packed"] for p in paths),
        pair_calls=sum(p["mode"] == ["short_m5_two_row"] for p in paths),
        calls=len(paths),
        min_keys=min(widths),
        max_keys=max(widths),
        tokens=answer.size,
        answer_sha=sha(answer),
        logits=scores.size,
        logits_sha=sha(scores),
        ids=picks.size,
        ids_sha=sha(picks),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=("baseline", "merged"))
    ap.add_argument("directory", type=Path)
    ap.add_argument("--packed", action="store_true", help="Also use packed KV storage in the model")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run without python -O so dispatch checks are active")
    if mx.device_info().get("device_name") != "Apple M5" or mx.__version__ not in {"0.32.4", "0.33.0"}:
        raise RuntimeError("This check expects a base Apple M5 with MLX 0.32.4 or 0.33.0")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        raise RuntimeError("Use a fresh environment with no DEEPINFER_* overrides")
    args.directory.mkdir(exist_ok=True)
    with TemporaryDirectory() as d:
        ref, model = T.build(**CONFIG)
        root = tiny_ckpt.write(ref, T.tiny_args(**CONFIG), Path(d), T.TOKENIZER, bits=(8, 8, 8))
        del ref, model
        for length in (262161, 524305):
            path = args.directory / f"stream-{mx.__version__}-{length}-{args.packed}.npz"
            for k in [0] if args.role == "baseline" else range(4):
                arrays, stats = suite(root, length, k, args.packed)
                if args.role == "baseline":
                    with path.open("xb") as raw:
                        np.savez(raw, **arrays)
                else:
                    with np.load(path, allow_pickle=False) as inp:
                        for key, data in arrays.items():
                            np.testing.assert_array_equal(inp[key], data)
                print(json.dumps(dict(role=args.role, **stats), separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
