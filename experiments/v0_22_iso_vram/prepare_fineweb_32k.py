#!/usr/bin/env python3
"""Prepare disjoint FineWeb-Edu 32k BPE memmap splits (val/test/train).

Streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`) without full download and
tokenizes using the ungated 32,000-vocab Llama-2 BPE tokenizer from
`TinyLlama/TinyLlama-1.1B-Chat-v1.0`.

Outputs under `data/fineweb_edu_32k/`:
  - val.bin   (uint16, >= 5,000,000 tokens, whole documents)
  - test.bin  (uint16, >= 5,000,000 tokens, whole documents)
  - train.bin (uint16, >= 220,000,000 tokens, whole documents)
  - meta.json (exact token counts, UTF-8 byte counts, bytes_per_token per split)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "fineweb_edu_32k"
DEFAULT_TOKENIZER = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_CONFIG = "sample-10BT"


def is_complete(out_dir: Path) -> bool:
    return all(
        (out_dir / name).exists()
        for name in ("meta.json", "val.bin", "test.bin", "train.bin")
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stream & tokenize FineWeb-Edu into 32k BPE uint16 memmaps")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER)
    p.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    p.add_argument("--val-tokens", type=int, default=5_000_000)
    p.add_argument("--test-tokens", type=int, default=5_000_000)
    p.add_argument("--train-tokens", type=int, default=220_000_000)
    p.add_argument("--batch-docs", type=int, default=256)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir
    if is_complete(out_dir) and not args.force:
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        print(f"Dataset already prepared at {out_dir}: {json.dumps(meta, indent=2)}", flush=True)
        return 0

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    print(f"Loading tokenizer: {args.tokenizer}", flush=True)
    tok_path = hf_hub_download(repo_id=args.tokenizer, filename="tokenizer.json", token=False)
    tok = Tokenizer.from_file(tok_path)
    if hasattr(tok, "compile"):
        tok = tok.compile()
    vocab_size = tok.get_vocab_size()
    if vocab_size != 32000:
        raise ValueError(f"Expected vocab_size == 32000, got {vocab_size} from {args.tokenizer}")
    eos_id = tok.token_to_id("</s>")
    if eos_id is None:
        raise ValueError(f"Tokenizer {args.tokenizer} has no </s> EOS token")
    print(f"Tokenizer ok: vocab_size={vocab_size}, eos_id={eos_id}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    split_specs = [
        ("val", int(args.val_tokens)),
        ("test", int(args.test_tokens)),
        ("train", int(args.train_tokens)),
    ]
    split_idx = 0
    cur_name, cur_target = split_specs[split_idx]
    cur_fh = open(out_dir / f"{cur_name}.bin", "wb")
    stats: dict[str, dict[str, Any]] = {
        name: {"tokens": 0, "utf8_bytes": 0, "docs": 0}
        for name, _ in split_specs
    }

    print(f"Streaming {args.dataset} ({args.config}, split=train)...", flush=True)
    ds = load_dataset(args.dataset, name=args.config, split="train", streaming=True, token=False)

    t0 = time.monotonic()
    last_log = t0
    buf_texts: list[str] = []
    done = False

    def flush_batch(texts: list[str]) -> bool:
        nonlocal split_idx, cur_name, cur_target, cur_fh
        encodings = tok.encode_batch(texts, add_special_tokens=False)
        for text, enc in zip(texts, encodings):
            ids = enc.ids
            if not ids:
                continue
            arr = np.empty(len(ids) + 1, dtype=np.uint16)
            arr[:-1] = ids
            arr[-1] = eos_id
            cur_fh.write(arr.tobytes())
            st = stats[cur_name]
            st["tokens"] += int(arr.size)
            st["utf8_bytes"] += len(text.encode("utf-8"))
            st["docs"] += 1

            if st["tokens"] >= cur_target:
                cur_fh.close()
                bpt = st["utf8_bytes"] / max(1, st["tokens"])
                print(
                    f"Completed split '{cur_name}': tokens={st['tokens']:,} "
                    f"docs={st['docs']:,} bytes_per_token={bpt:.4f} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
                split_idx += 1
                if split_idx >= len(split_specs):
                    return True
                cur_name, cur_target = split_specs[split_idx]
                cur_fh = open(out_dir / f"{cur_name}.bin", "wb")
        return False

    try:
        for row in ds:
            text = row.get("text", "")
            if not text:
                continue
            buf_texts.append(text)
            if len(buf_texts) >= args.batch_docs:
                done = flush_batch(buf_texts)
                buf_texts.clear()
                now = time.monotonic()
                if now - last_log >= 15.0:
                    st = stats[cur_name]
                    print(
                        f"  [{cur_name}] tokens={st['tokens']:,}/{cur_target:,} "
                        f"docs={st['docs']:,} ({now - t0:.1f}s)",
                        flush=True,
                    )
                    last_log = now
                if done:
                    break
        if not done and buf_texts:
            done = flush_batch(buf_texts)
            buf_texts.clear()
    finally:
        if not cur_fh.closed:
            cur_fh.close()

    if not done:
        raise RuntimeError(f"Stream ended before completing all splits; stats={stats}")

    meta: dict[str, Any] = {
        "dataset": args.dataset,
        "config": args.config,
        "tokenizer": args.tokenizer,
        "vocab_size": vocab_size,
        "eos_id": int(eos_id),
        "dtype": "uint16",
        "splits": {},
    }
    for name, _ in split_specs:
        st = stats[name]
        meta["splits"][name] = {
            "file": f"{name}.bin",
            "tokens": int(st["tokens"]),
            "utf8_bytes": int(st["utf8_bytes"]),
            "bytes_per_token": round(st["utf8_bytes"] / max(1, st["tokens"]), 6),
            "docs": int(st["docs"]),
        }

    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved {meta_path}\n{json.dumps(meta, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
