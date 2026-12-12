from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
GANDUL_SEPARATOR = " : "

IRAB_MARKERS: tuple[str, ...] = (
    "utawi",
    "iku",
    "sapa",
    "apa",
    "ing",
    "saking",
    "ing dalem",
    "kelawan",
    "ing atase",
    "keduwe",
    "marang",
    "hale",
    "lamun",
    "mangka",
    "saktemene",
    "satuhune",
    "kejaba",
)


@dataclass(frozen=True)
class GoldPair:
    arabic: str
    gandul: str
    meaning: str


def strip_arabic_diacritics(text: str) -> str:
    return ARABIC_DIACRITICS_RE.sub("", text)


def load_and_validate_gold(gold_path: Path) -> list[GoldPair]:
    if not gold_path.is_file():
        raise FileNotFoundError(f"Gold JSONL not found: {gold_path}")

    pairs: list[GoldPair] = []
    seen_arabic: set[str] = set()
    seen_gundul: set[str] = set()

    with gold_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no}: expected JSON object")

            arabic = str(item.get("arabic", "")).strip()
            gandul = str(item.get("gandul", "")).strip()
            if not arabic or not gandul:
                raise ValueError(
                    f"Line {line_no}: missing non-empty 'arabic' or 'gandul'"
                )
            if not ARABIC_CHAR_RE.search(arabic):
                raise ValueError(f"Line {line_no}: 'arabic' has no Arabic characters")
            if GANDUL_SEPARATOR not in gandul:
                raise ValueError(
                    f"Line {line_no}: 'gandul' missing '{GANDUL_SEPARATOR}' separator"
                )

            prefix, meaning = gandul.split(GANDUL_SEPARATOR, 1)
            if prefix != arabic:
                raise ValueError(
                    f"Line {line_no}: 'gandul' prefix does not match 'arabic'"
                )
            if not meaning.strip():
                raise ValueError(f"Line {line_no}: empty Javanese meaning after ' : '")

            if arabic in seen_arabic:
                raise ValueError(f"Line {line_no}: duplicate 'arabic' entry")
            gundul_key = strip_arabic_diacritics(arabic)
            if gundul_key in seen_gundul:
                raise ValueError(
                    f"Line {line_no}: duplicate gundul text after stripping diacritics"
                )

            seen_arabic.add(arabic)
            seen_gundul.add(gundul_key)
            pairs.append(GoldPair(arabic=arabic, gandul=gandul, meaning=meaning))

    if not pairs:
        raise ValueError(f"Gold JSONL is empty: {gold_path}")
    return pairs


def expand_pair(pair: GoldPair) -> list[dict[str, str]]:
    gundul_arabic = strip_arabic_diacritics(pair.arabic)
    gundul_gandul = f"{gundul_arabic}{GANDUL_SEPARATOR}{pair.meaning}"
    return [
        {"arabic": pair.arabic, "gandul": pair.gandul, "style": "berharakat"},
        {"arabic": gundul_arabic, "gandul": gundul_gandul, "style": "gundul"},
    ]


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def compute_irab_coverage(pairs: list[GoldPair]) -> dict[str, int]:
    coverage: dict[str, int] = {}
    for marker in IRAB_MARKERS:
        pattern = re.compile(rf"(?<!\w){re.escape(marker)}(?!\w)", re.IGNORECASE)
        coverage[marker] = sum(1 for p in pairs if pattern.search(p.meaning))
    return coverage


def build_dataset(
    gold_path: Path,
    train_path: Path,
    val_path: Path,
    val_ratio: float,
    seed: int,
) -> None:
    pairs = load_and_validate_gold(gold_path)

    indices = list(range(len(pairs)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_pair_count = max(1, round(len(pairs) * val_ratio))
    val_index_set = set(indices[:val_pair_count])

    train_pairs = [p for i, p in enumerate(pairs) if i not in val_index_set]
    val_pairs = [p for i, p in enumerate(pairs) if i in val_index_set]

    train_rows = [row for pair in train_pairs for row in expand_pair(pair)]
    val_rows = [row for pair in val_pairs for row in expand_pair(pair)]

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    coverage = compute_irab_coverage(pairs)
    total_rows = len(train_rows) + len(val_rows)

    print(f"Gold pairs : {len(pairs)}")
    print(f"Total rows : {total_rows} (berharakat + gundul)")
    print(f"Train rows : {len(train_rows)} ({len(train_pairs)} pairs) -> {train_path}")
    print(f"Val rows   : {len(val_rows)} ({len(val_pairs)} pairs) -> {val_path}")
    print("I'rab marker coverage across gold pairs:")
    for marker, count in coverage.items():
        pct = (count / len(pairs)) * 100.0
        print(f"  - {marker:<10s}: {count:>3d}/{len(pairs)} ({pct:5.1f}%)")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build vocalized + Arab Gundul Pesantren Makna Gandul train/val JSONL."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=repo_root / "data" / "makna_gandul_gold.jsonl",
        help="Input gold vocalized JSONL path.",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=repo_root / "data" / "makna_gandul_train.jsonl",
        help="Output training JSONL path.",
    )
    parser.add_argument(
        "--val",
        type=Path,
        default=repo_root / "data" / "makna_gandul_val.jsonl",
        help="Output validation JSONL path.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Fraction of gold pairs assigned to validation split (default: 0.10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic split seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset(
        gold_path=args.gold,
        train_path=args.train,
        val_path=args.val,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
