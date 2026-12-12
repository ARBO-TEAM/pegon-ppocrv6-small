from __future__ import annotations

import argparse
import json
import os
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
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


@dataclass(frozen=True)
class StyleSpec:
    name: str
    weight: float
    min_words: int
    max_words: int
    min_font_size: int
    max_font_size: int
    angle_ranges: tuple[tuple[float, float], ...]
    warm_paper_prob: float
    alt_paper_tint: tuple[int, int, int]
    blur_prob: float
    blur_range: tuple[float, float]
    noise_prob: float
    noise_sigma_range: tuple[float, float]
    camera_downscale: float | None = None


STYLE_SPECS: tuple[StyleSpec, ...] = (
    StyleSpec(
        name="slanted",
        weight=0.55,
        min_words=1,
        max_words=4,
        min_font_size=18,
        max_font_size=34,
        angle_ranges=((-40.0, -12.0), (12.0, 40.0)),
        warm_paper_prob=0.70,
        alt_paper_tint=(246, 244, 238),
        blur_prob=0.45,
        blur_range=(0.25, 0.8),
        noise_prob=0.75,
        noise_sigma_range=(1.8, 5.5),
    ),
    StyleSpec(
        name="horizontal",
        weight=0.30,
        min_words=2,
        max_words=5,
        min_font_size=22,
        max_font_size=40,
        angle_ranges=((-3.0, 3.0),),
        warm_paper_prob=0.65,
        alt_paper_tint=(250, 250, 250),
        blur_prob=0.40,
        blur_range=(0.25, 0.75),
        noise_prob=0.70,
        noise_sigma_range=(1.5, 5.0),
    ),
    StyleSpec(
        name="noisy",
        weight=0.15,
        min_words=1,
        max_words=4,
        min_font_size=16,
        max_font_size=26,
        angle_ranges=((-25.0, 25.0),),
        warm_paper_prob=1.0,
        alt_paper_tint=(246, 240, 224),
        blur_prob=0.35,
        blur_range=(0.2, 0.6),
        noise_prob=1.0,
        noise_sigma_range=(3.5, 8.5),
        camera_downscale=0.65,
    ),
)

STYLE_BY_NAME: dict[str, StyleSpec] = {spec.name: spec for spec in STYLE_SPECS}
STYLE_WEIGHTS: tuple[float, ...] = tuple(spec.weight for spec in STYLE_SPECS)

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
    max_chars: int = 36,
) -> bool:
    if not (2 <= len(line) <= max_chars):
        return False
    return all(ch in allowed_chars for ch in line)


def stream_styled_pegon_lines(
    count: int,
    allowed_chars: set[str],
    seed: int,
    max_chars: int = 36,
) -> Iterator[tuple[str, str]]:
    rng = random.Random(seed)
    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.jv",
        split="train",
        streaming=True,
    )

    emitted = 0
    word_buffer: list[str] = []
    current_style = rng.choices(STYLE_SPECS, weights=STYLE_WEIGHTS, k=1)[0]
    target_words = rng.randint(current_style.min_words, current_style.max_words)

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

            if len(word_buffer) >= target_words:
                line = " ".join(word_buffer[:target_words])
                word_buffer = word_buffer[target_words:]
                if is_valid_pegon_line(line, allowed_chars, max_chars=max_chars):
                    yield line, current_style.name
                    emitted += 1
                    if emitted >= count:
                        return
                    current_style = rng.choices(
                        STYLE_SPECS, weights=STYLE_WEIGHTS, k=1
                    )[0]
                target_words = rng.randint(
                    current_style.min_words, current_style.max_words
                )


def _init_worker(font_paths: list[str]) -> None:
    global _WORKER_FONTS
    _WORKER_FONTS = font_paths


def _sample_paper_color(spec: StyleSpec, rng: random.Random) -> tuple[int, int, int]:
    if rng.random() < spec.warm_paper_prob:
        return (
            rng.randint(234, 250),
            rng.randint(220, 240),
            rng.randint(186, 216),
        )
    base_r, base_g, base_b = spec.alt_paper_tint
    jitter = rng.randint(-6, 5)
    return (
        max(0, min(255, base_r + jitter)),
        max(0, min(255, base_g + jitter)),
        max(0, min(255, base_b + jitter)),
    )


def render_kitab_sample(
    text: str,
    style_name: str,
    font_path: str,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Image.Image:
    spec = STYLE_BY_NAME[style_name]
    font_size = rng.randint(spec.min_font_size, spec.max_font_size)
    font = ImageFont.truetype(
        font_path,
        size=font_size,
        layout_engine=ImageFont.Layout.RAQM,
    )

    bg_color = _sample_paper_color(spec, rng)
    ink_color = (
        rng.randint(15, 58),
        rng.randint(12, 50),
        rng.randint(10, 44),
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

    angle_low, angle_high = rng.choice(spec.angle_ranges)
    angle = rng.uniform(angle_low, angle_high)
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
        pad_x = rng.randint(8, 16)
        pad_y = rng.randint(6, 12)
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(rotated.width, int(xs.max()) + pad_x + 1)
        y1 = min(rotated.height, int(ys.max()) + pad_y + 1)
        cropped = rotated.crop((x0, y0, x1, y1))
    else:
        cropped = rotated

    if spec.camera_downscale is not None:
        orig_size = cropped.size
        small_w = max(1, round(orig_size[0] * spec.camera_downscale))
        small_h = max(1, round(orig_size[1] * spec.camera_downscale))
        cropped = cropped.resize((small_w, small_h), resample=Image.Resampling.BILINEAR)
        cropped = cropped.resize(orig_size, resample=Image.Resampling.BILINEAR)

    if rng.random() < spec.blur_prob:
        cropped = cropped.filter(
            ImageFilter.GaussianBlur(radius=rng.uniform(*spec.blur_range))
        )

    if rng.random() < spec.noise_prob:
        sigma = rng.uniform(*spec.noise_sigma_range)
        noisy = np.asarray(cropped, dtype=np.float32) + np_rng.normal(
            0.0, sigma, size=(cropped.height, cropped.width, 3)
        ).astype(np.float32)
        noisy_u8 = np.clip(noisy, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_u8, mode="RGB")

    return cropped


def _render_task(task: tuple[int, str, str, str, int]) -> dict[str, str]:
    idx, text, style_name, images_dir, seed = task
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    font_path = rng.choice(_WORKER_FONTS)

    img = render_kitab_sample(text, style_name, font_path, rng, np_rng)
    filename = f"vl_{idx:06d}.jpg"
    out_path = Path(images_dir) / filename
    img.save(out_path, format="JPEG", quality=92)
    return {"image": f"images/{filename}", "text": text, "style": style_name}


def save_sample_preview(
    records: list[dict[str, str]],
    out_dir: Path,
    preview_path: Path,
    per_style: int = 2,
) -> None:
    rows: list[list[Image.Image]] = []
    for spec in STYLE_SPECS:
        style_records = [r for r in records if r["style"] == spec.name]
        preferred = [
            r for r in style_records if any(ch in PEGON_CHAR_SET for ch in r["text"])
        ]
        chosen = preferred[:per_style]
        if len(chosen) < per_style:
            seen = {r["image"] for r in chosen}
            for rec in style_records:
                if rec["image"] not in seen:
                    chosen.append(rec)
                    seen.add(rec["image"])
                if len(chosen) >= per_style:
                    break
        if chosen:
            rows.append(
                [Image.open(out_dir / r["image"]).convert("RGB") for r in chosen]
            )

    if not rows:
        return

    gap = 14
    cols = max(len(row) for row in rows)
    cell_w = max(im.width for row in rows for im in row)
    row_heights = [max(im.height for im in row) for row in rows]
    total_w = cols * cell_w + gap * (cols + 1)
    total_h = sum(row_heights) + gap * (len(rows) + 1)

    grid = Image.new("RGB", (total_w, total_h), (222, 222, 222))
    y = gap
    for row, row_h in zip(rows, row_heights):
        x = gap
        for im in row:
            px = x + (cell_w - im.width) // 2
            py = y + (row_h - im.height) // 2
            grid.paste(im, (px, py))
            x += cell_w + gap
        y += row_h + gap

    grid.save(preview_path, format="PNG")


def write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate kitab-style horizontal and slanted Pegon VLM dataset."
    )
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument(
        "--fonts-dir",
        type=Path,
        default=Path("/root/ocr-pegon-work/PaddleOCR/fonts"),
    )
    parser.add_argument(
        "--dict-path",
        type=Path,
        default=Path("/root/ocr-pegon-work/PaddleOCR/train_data/pegon_v6_dict.txt"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/ocr-pegon-work/vl_data"),
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise ValueError(f"--count must be positive, got {args.count}")
    if args.workers <= 0:
        raise ValueError(f"--workers must be positive, got {args.workers}")

    verify_raqm()
    allowed_chars = load_allowed_chars(args.dict_path)
    font_paths = discover_fonts(args.fonts_dir)

    images_dir = args.out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    samples = list(
        stream_styled_pegon_lines(
            args.count,
            allowed_chars,
            seed=args.seed,
            max_chars=36,
        )
    )
    if len(samples) < args.count:
        raise RuntimeError(
            f"Stream exhausted early: got {len(samples)} lines, requested {args.count}"
        )

    tasks = [
        (idx, text, style_name, str(images_dir), args.seed * 1000003 + idx)
        for idx, (text, style_name) in enumerate(samples)
    ]

    with Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(font_paths,),
    ) as pool:
        records = pool.map(_render_task, tasks, chunksize=32)

    split_idx = int(len(records) * 0.95)
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    write_jsonl(args.out_dir / "train.jsonl", train_records)
    write_jsonl(args.out_dir / "val.jsonl", val_records)

    preview_path = args.out_dir / "vl_sample_preview.png"
    save_sample_preview(records, args.out_dir, preview_path, per_style=2)

    style_counts = Counter(rec["style"] for rec in records)
    char_counts: Counter[str] = Counter()
    for rec in records:
        char_counts.update(rec["text"])

    print(
        f"Generated {len(records)} images: train={len(train_records)}, val={len(val_records)}"
    )
    print(f"Preview saved: {preview_path}")
    print("Style distribution:")
    for spec in STYLE_SPECS:
        n = style_counts[spec.name]
        pct = 100.0 * n / len(records)
        print(f"  {spec.name}: {n} ({pct:.1f}%)")
    print("Pegon character frequencies:")
    for ch in PEGON_CHARS:
        print(f"  U+{ord(ch):04X} ({ch}): {char_counts[ch]}")


if __name__ == "__main__":
    main()
