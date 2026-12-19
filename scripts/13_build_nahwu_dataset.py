from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SHARDS_DIR = ROOT / "data" / "nahwu_v4_shards"
DEFAULT_GANDUL_PATH = ROOT / "data" / "makna_gandul_gold.jsonl"
DEFAULT_TRAIN_OUT = ROOT / "data" / "nahwu_v4_train.jsonl"
DEFAULT_VAL_OUT = ROOT / "data" / "nahwu_v4_val.jsonl"

NAHWU_SYSTEM_PROMPT = (
    "Sampeyan minangka kiai lan ahli nahwu-sharaf pesantren Jawa. "
    "Tugas sampeyan yaiku menehi makna gandul basa Jawa pesantren, "
    "terjemahan basa Indonesia, lan bedah nahwu/i'rab sing akurat "
    "tumrap matan kitab kuning Arab miturut mode sing dijaluk."
)

# Exact copy from 07_train_gemma4_gandul_lora.py
GANDUL_SYSTEM_PROMPT = (
    "Sampeyan minangka kiai lan ahli nahwu-sharaf pesantren Jawa. "
    "Tugas sampeyan yaiku menehi makna gandul basa Jawa pesantren "
    "(nganggo tetenger i'rab klasik kayata utawi, iku, sapa, apa, ing, "
    "saking, ing dalem, kelawan, ing atase, mangka, lamun) tumrap matan "
    "kitab kuning Arab ing format: <matan arab> : <makna gandul jawa pesantren>."
)

REQUIRED_NAHWU_FIELDS = (
    "matan_gundul",
    "matan_berharakat_gandul",
    "terjemahan_id",
    "bedah_nahwu",
)


def normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def load_nahwu_shards(shards_dir: Path) -> list[dict[str, str]]:
    shard_files = sorted(shards_dir.glob("shard_*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.jsonl files found in {shards_dir}")

    unique_records: list[dict[str, str]] = []
    seen: dict[str, tuple[str, int]] = {}
    total_raw = 0
    dup_count = 0

    for shard_path in shard_files:
        with shard_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                total_raw += 1
                item = json.loads(stripped)
                for field in REQUIRED_NAHWU_FIELDS:
                    val = item.get(field)
                    if not isinstance(val, str) or not val.strip():
                        raise ValueError(
                            f"Missing or empty '{field}' at {shard_path.name}:{line_no}"
                        )
                rec = {field: item[field].strip() for field in REQUIRED_NAHWU_FIELDS}
                key = normalize_key(rec["matan_gundul"])
                if key in seen:
                    dup_count += 1
                    orig_shard, orig_line = seen[key]
                    print(
                        f"[DUPLICATE] Removed {shard_path.name}:{line_no} "
                        f"(matches {orig_shard}:{orig_line}): {key!r}"
                    )
                    continue
                seen[key] = (shard_path.name, line_no)
                unique_records.append(rec)

    print(
        f"Loaded {len(shard_files)} shards: {total_raw} raw records, "
        f"{dup_count} duplicates removed, {len(unique_records)} unique records."
    )
    return unique_records


def load_gandul_replay(
    gandul_path: Path, replay_count: int, rng: random.Random
) -> list[dict[str, str]]:
    if not gandul_path.is_file():
        raise FileNotFoundError(f"Makna gandul JSONL not found: {gandul_path}")

    unique_entries: list[dict[str, str]] = []
    seen: set[str] = set()
    total_raw = 0

    with gandul_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            total_raw += 1
            item = json.loads(stripped)
            arabic = str(item.get("arabic", "")).strip()
            gandul = str(item.get("gandul", "")).strip()
            if not arabic or not gandul:
                raise ValueError(
                    f"Missing 'arabic' or 'gandul' at {gandul_path.name}:{line_no}"
                )
            key = normalize_key(arabic)
            if key in seen:
                continue
            seen.add(key)
            unique_entries.append({"arabic": arabic, "gandul": gandul})

    if replay_count > len(unique_entries):
        raise ValueError(
            f"Requested --replay-count {replay_count} exceeds "
            f"{len(unique_entries)} unique entries in {gandul_path.name}"
        )

    sampled = rng.sample(unique_entries, replay_count)
    print(
        f"Loaded {gandul_path.name}: {total_raw} raw, "
        f"{len(unique_entries)} unique, sampled {len(sampled)} replay entries."
    )
    return sampled


def split_train_val(
    items: list[dict[str, str]], val_ratio: float, rng: random.Random
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    pool = list(items)
    rng.shuffle(pool)
    val_size = max(1, round(len(pool) * val_ratio)) if pool else 0
    val_items = pool[:val_size]
    train_items = pool[val_size:]
    return train_items, val_items


def expand_nahwu_record(rec: dict[str, str]) -> list[dict[str, str]]:
    full_entry = {
        "mode": "full",
        "user": f"[MODE: FULL]\n{rec['matan_gundul']}",
        "assistant": (
            f"[MAKNA GANDUL]\n{rec['matan_berharakat_gandul']}\n\n"
            f"[TERJEMAHAN INDONESIA]\n{rec['terjemahan_id']}\n\n"
            f"[BEDAH NAHWU]\n{rec['bedah_nahwu']}"
        ),
        "system": NAHWU_SYSTEM_PROMPT,
    }
    parse_entry = {
        "mode": "parse",
        "user": f"[MODE: PARSE]\n{rec['matan_berharakat_gandul']}",
        "assistant": (
            f"[TERJEMAHAN INDONESIA]\n{rec['terjemahan_id']}\n\n"
            f"[BEDAH NAHWU]\n{rec['bedah_nahwu']}"
        ),
        "system": NAHWU_SYSTEM_PROMPT,
    }
    return [full_entry, parse_entry]


def format_gandul_record(rec: dict[str, str]) -> dict[str, str]:
    return {
        "mode": "gandul",
        "user": f"Wenehana makna gandul basa Jawa pesantren kanggo matan iki:\n{rec['arabic']}",
        "assistant": rec["gandul"],
        "system": GANDUL_SYSTEM_PROMPT,
    }


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build multi-mode Ahli Nahwu dataset for Gemma 4 E2B v4."
    )
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--gandul-path", type=Path, default=DEFAULT_GANDUL_PATH)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--val-out", type=Path, default=DEFAULT_VAL_OUT)
    parser.add_argument("--replay-count", type=int, default=800)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    nahwu_unique = load_nahwu_shards(args.shards_dir)
    nahwu_train_recs, nahwu_val_recs = split_train_val(
        nahwu_unique, args.val_ratio, rng
    )

    gandul_sampled = load_gandul_replay(args.gandul_path, args.replay_count, rng)
    gandul_train_recs, gandul_val_recs = split_train_val(
        gandul_sampled, args.val_ratio, rng
    )

    train_rows: list[dict[str, str]] = []
    for rec in nahwu_train_recs:
        train_rows.extend(expand_nahwu_record(rec))
    for rec in gandul_train_recs:
        train_rows.append(format_gandul_record(rec))

    val_rows: list[dict[str, str]] = []
    for rec in nahwu_val_recs:
        val_rows.extend(expand_nahwu_record(rec))
    for rec in gandul_val_recs:
        val_rows.append(format_gandul_record(rec))

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    write_jsonl(args.train_out, train_rows)
    write_jsonl(args.val_out, val_rows)

    train_counts = Counter(r["mode"] for r in train_rows)
    val_counts = Counter(r["mode"] for r in val_rows)

    print(f"\nWrote train: {args.train_out} ({len(train_rows)} total)")
    for mode in ("full", "parse", "gandul"):
        print(f"  {mode}: {train_counts[mode]}")

    print(f"Wrote val: {args.val_out} ({len(val_rows)} total)")
    for mode in ("full", "parse", "gandul"):
        print(f"  {mode}: {val_counts[mode]}")

    # Zero-leakage sanity check on Nahwu matan_gundul
    train_nahwu_keys = {normalize_key(r["matan_gundul"]) for r in nahwu_train_recs}
    val_nahwu_keys = {normalize_key(r["matan_gundul"]) for r in nahwu_val_recs}
    overlap = train_nahwu_keys & val_nahwu_keys
    if overlap:
        raise RuntimeError(f"Leakage detected between train and val: {len(overlap)} keys")
    print("\nLeakage check passed: 0 overlap between train and val Nahwu records.")


if __name__ == "__main__":
    main()
