from __future__ import annotations

import argparse
import os
import random
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Iterator

import numpy as np
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

PEGON_CHARS = (
    "\u0686",  # Ca
    "\u06A0",  # Nga
    "\u06A4",  # Pa
    "\u06AC",  # Ga
    "\u06BD",  # Nya
    "\u0653",  # Pepet/Madda
)
PEGON_CHAR_SET = frozenset(PEGON_CHARS)

DIGRAPHS: dict[str, str] = {
    "ng": "\u06A0",
    "ny": "\u06BD",
    "sy": "\u0634",
    "kh": "\u062E",
    "dz": "\u0630",
    "ts": "\u062B",
    "dh": "\u0636",
    "th": "\u0637",
}

MONOGRAPHS: dict[str, str] = {
    "a": "\u0627",
    "b": "\u0628",
    "c": "\u0686",
    "d": "\u062F",
    "e": "\u0653",
    "f": "\u0641",
    "g": "\u06AC",
    "h": "\u0647",
    "i": "\u064A",
    "j": "\u062C",
    "k": "\u0643",
    "l": "\u0644",
    "m": "\u0645",
    "n": "\u0646",
    "o": "\u0648",
    "p": "\u06A4",
    "q": "\u0642",
    "r": "\u0631",
    "s": "\u0633",
    "t": "\u062A",
    "u": "\u0648",
    "v": "\u06A4",
    "w": "\u0648",
    "y": "\u064A",
    "z": "\u0632",
}

ACCENT_MAP = str.maketrans(
    {
        "\u00E0": "a",
        "\u00E1": "a",
        "\u00E2": "a",
        "\u00E4": "a",
        "\u00E8": "\u00E9",
        "\u00EA": "e",
        "\u00EB": "e",
        "\u00EC": "i",
        "\u00ED": "i",
        "\u00EE": "i",
        "\u00EF": "i",
        "\u00F2": "o",
        "\u00F3": "o",
        "\u00F4": "o",
        "\u00F6": "o",
        "\u00F9": "u",
        "\u00FA": "u",
        "\u00FB": "u",
        "\u00FC": "u",
    }
)

WORD_RE = re.compile(r"[a-z\u00E0-\u00FC]+")

_WORKER_FONTS: list[str] = []


def verify_raqm() -> None:
    if not features.check("raqm"):
        raise RuntimeError(
            "Pillow libraqm support is required for RTL Arabic/Pegon shaping."
        )


def load_allowed_chars(dict_path: Path) -> set[str]:
    if not dict_path.is_file():
        raise FileNotFoundError(f"Dictionary not found: {dict_path}")
    lines = dict_path.read_text(encoding="utf-8").splitlines()
    chars = {line.rstrip("\r\n") for line in lines if line.rstrip("\r\n") != ""}
    chars.add(" ")
    return chars


def discover_fonts(fonts_dir: Path) -> list[str]:
    font_paths = sorted(str(p) for p in fonts_dir.glob("*.ttf"))
    if not font_paths:
        raise FileNotFoundError(f"No .ttf fonts found in {fonts_dir}")
    return font_paths


def normalize_latin_word(raw_word: str) -> str:
    word = unicodedata.normalize("NFC", raw_word.lower()).translate(ACCENT_MAP)
    return re.sub(r"[^a-z\u00E9]", "", word)


def latin_word_to_pegon(word: str) -> str:
    if not word:
        return ""

    out: list[str] = []
    if word[0] in ("i", "u", "o", "e", "\u00E9"):
        out.append("\u0627")

    i = 0
    n = len(word)
    while i < n:
        pair = word[i : i + 2]
        if pair in DIGRAPHS:
            out.append(DIGRAPHS[pair])
            i += 2
            continue

        ch = word[i]
        if ch == "\u00E9":
            out.append("\u064A")
        elif ch == "e":
            # Avoid stacking combining madda directly on itself.
            if out and out[-1] == "\u0653":
                out.append("\u064A")
            else:
                out.append("\u0653")
        elif ch in MONOGRAPHS:
            out.append(MONOGRAPHS[ch])
        else:
            return ""
        i += 1

    return "".join(out)


def is_valid_pegon_line(
    line: str,
    allowed_chars: set[str],
    max_chars: int = 80,
) -> bool:
    if not (6 <= len(line) <= max_chars):
        return False
    return all(ch in allowed_chars for ch in line)


def stream_pegon_lines(
    count: int,
    allowed_chars: set[str],
    seed: int,
    min_words: int = 3,
    max_words: int = 8,
    max_chars: int = 80,
) -> Iterator[str]:
    rng = random.Random(seed)
    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.jv",
        split="train",
        streaming=True,
    )

    emitted = 0
    word_buffer: list[str] = []
    target_chunk = rng.randint(min_words, max_words)

    for row in dataset:
        text = row.get("text") or ""
        for match in WORD_RE.finditer(text.lower()):
            cleaned = normalize_latin_word(match.group(0))
            if len(cleaned) < 2:
                continue
            pegon_word = latin_word_to_pegon(cleaned)
            if not pegon_word:
                continue
            word_buffer.append(pegon_word)

            if len(word_buffer) >= target_chunk:
                line = " ".join(word_buffer[:target_chunk])
                word_buffer = word_buffer[target_chunk:]
                target_chunk = rng.randint(min_words, max_words)
                if is_valid_pegon_line(line, allowed_chars, max_chars=max_chars):
                    yield line
                    emitted += 1
                    if emitted >= count:
                        return


def _init_worker(font_paths: list[str]) -> None:
    global _WORKER_FONTS
    _WORKER_FONTS = font_paths


def render_kitab_line(
    text: str,
    font_path: str,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Image.Image:
    font_size = rng.randint(28, 44)
    font = ImageFont.truetype(
        font_path,
        size=font_size,
        layout_engine=ImageFont.Layout.RAQM,
    )

    if rng.random() < 0.65:
        bg_color = (
            rng.randint(236, 252),
            rng.randint(224, 244),
            rng.randint(192, 220),
        )
    else:
        v = rng.randint(244, 255)
        bg_color = (v, v, v)

    ink_color = (
        rng.randint(15, 55),
        rng.randint(12, 48),
        rng.randint(10, 42),
    )

    probe = Image.new("RGB", (1, 1), bg_color)
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), text, font=font, direction="rtl")
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    margin_x = max(24, font_size)
    margin_y = max(24, font_size)
    canvas = Image.new(
        "RGB",
        (text_w + 2 * margin_x, text_h + 2 * margin_y),
        bg_color,
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin_x - bbox[0], margin_y - bbox[1]),
        text,
        font=font,
        fill=ink_color,
        direction="rtl",
    )

    angle = rng.uniform(-1.5, 1.5)
    rotated = canvas.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=bg_color,
    )

    arr = np.asarray(rotated, dtype=np.int16)
    bg_arr = np.array(bg_color, dtype=np.int16).reshape(1, 1, 3)
    ink_mask = np.any(np.abs(arr - bg_arr) > 12, axis=2)

    ys, xs = np.nonzero(ink_mask)
    if ys.size > 0 and xs.size > 0:
        pad_x = rng.randint(6, 12)
        pad_y = rng.randint(4, 9)
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(rotated.width, int(xs.max()) + pad_x + 1)
        y1 = min(rotated.height, int(ys.max()) + pad_y + 1)
        cropped = rotated.crop((x0, y0, x1, y1))
    else:
        cropped = rotated

    if rng.random() < 0.5:
        cropped = cropped.filter(
            ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9))
        )

    sigma = rng.uniform(2.0, 6.5)
    noisy = np.asarray(cropped, dtype=np.float32) + np_rng.normal(
        0.0, sigma, size=(cropped.height, cropped.width, 3)
    ).astype(np.float32)
    noisy_u8 = np.clip(noisy, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_u8, mode="RGB")


def _render_task(task: tuple[int, str, str, int]) -> tuple[str, str]:
    idx, text, images_dir, seed = task
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    font_path = rng.choice(_WORKER_FONTS)

    img = render_kitab_line(text, font_path, rng, np_rng)
    filename = f"synth_{idx:06d}.jpg"
    out_path = Path(images_dir) / filename
    img.save(out_path, format="JPEG", quality=92)
    return f"images/{filename}", text


def save_sample_preview(
    records: list[tuple[str, str]],
    out_dir: Path,
    preview_path: Path,
    num_samples: int = 3,
) -> None:
    chosen = [r for r in records if any(ch in PEGON_CHAR_SET for ch in r[1])][
        :num_samples
    ]
    if len(chosen) < num_samples:
        chosen = records[:num_samples]
    if not chosen:
        return

    imgs = [Image.open(out_dir / rel_path).convert("RGB") for rel_path, _ in chosen]
    gap = 12
    max_w = max(im.width for im in imgs) + 24
    total_h = sum(im.height for im in imgs) + gap * (len(imgs) + 1)

    stacked = Image.new("RGB", (max_w, total_h), (220, 220, 220))
    y = gap
    for im in imgs:
        x = (max_w - im.width) // 2
        stacked.paste(im, (x, y))
        y += im.height + gap
    stacked.save(preview_path, format="PNG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic kitab-style Pegon OCR dataset from Javanese Wikipedia."
    )
    parser.add_argument("--count", type=int, default=50000)
    parser.add_argument("--fonts-dir", type=Path, default=Path("fonts"))
    parser.add_argument(
        "--dict-path", type=Path, default=Path("train_data/pegon_v6_dict.txt")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("train_data"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-words", type=int, default=2)
    parser.add_argument("--max-words", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=38)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify_raqm()
    allowed_chars = load_allowed_chars(args.dict_path)
    font_paths = discover_fonts(args.fonts_dir)

    images_dir = args.out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    lines = list(
        stream_pegon_lines(
            args.count,
            allowed_chars,
            seed=args.seed,
            min_words=args.min_words,
            max_words=args.max_words,
            max_chars=args.max_chars,
        )
    )
    if len(lines) < args.count:
        raise RuntimeError(
            f"Stream exhausted early: got {len(lines)} lines, requested {args.count}"
        )

    tasks = [
        (idx, text, str(images_dir), args.seed * 1000003 + idx)
        for idx, text in enumerate(lines)
    ]

    with Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(font_paths,),
    ) as pool:
        records = pool.map(_render_task, tasks, chunksize=64)

    split_idx = int(len(records) * 0.95)
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    train_list_path = args.out_dir / "train_list.txt"
    val_list_path = args.out_dir / "val_list.txt"

    with train_list_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(f"{rel}\t{txt}" for rel, txt in train_records) + "\n")
    with val_list_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(f"{rel}\t{txt}" for rel, txt in val_records) + "\n")

    preview_path = args.out_dir / "sample_preview.png"
    save_sample_preview(records, args.out_dir, preview_path)

    char_counts: Counter[str] = Counter()
    for _, txt in records:
        char_counts.update(txt)

    print(
        f"Generated {len(records)} images: train={len(train_records)}, val={len(val_records)}"
    )
    print(f"Preview saved: {preview_path}")
    print("Pegon character frequencies:")
    for ch in PEGON_CHARS:
        print(f"  U+{ord(ch):04X} ({ch}): {char_counts[ch]}")


if __name__ == "__main__":
    main()
