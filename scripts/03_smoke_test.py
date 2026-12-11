from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

PEGON_CHARS = ("\u0686", "\u06A0", "\u06A4", "\u06AC", "\u06BD", "\u0653")
PEGON_CHAR_SET = frozenset(PEGON_CHARS)


def load_dictionary(dict_path: Path) -> list[str]:
    if not dict_path.is_file():
        raise FileNotFoundError(f"Dictionary not found: {dict_path}")
    lines = dict_path.read_text(encoding="utf-8").splitlines()
    return [line.rstrip("\r\n") for line in lines if line.rstrip("\r\n") != ""]


def build_ctc_vocab(dict_chars: list[str], num_classes: int) -> list[str]:
    vocab = [""] + list(dict_chars)
    if num_classes == len(dict_chars) + 2:
        vocab.append(" ")
    elif num_classes != len(dict_chars) + 1:
        raise ValueError(
            f"Model output classes ({num_classes}) does not match dict len ({len(dict_chars)}) + 1 or + 2"
        )
    return vocab


def ctc_greedy_decode(logits: np.ndarray, vocab: list[str]) -> str:
    if logits.ndim == 3:
        logits = logits[0]
    indices = np.argmax(logits, axis=-1).tolist()
    chars: list[str] = []
    prev_idx = 0
    for idx in indices:
        if idx != 0 and idx != prev_idx and idx < len(vocab):
            chars.append(vocab[idx])
        prev_idx = idx
    return "".join(chars)


def resolve_input_spec(session: ort.InferenceSession) -> tuple[str, int, int, int | None]:
    inp = session.get_inputs()[0]
    shape = inp.shape
    channels = int(shape[1]) if len(shape) > 1 and isinstance(shape[1], int) else 3
    height = int(shape[2]) if len(shape) > 2 and isinstance(shape[2], int) else 48
    width = int(shape[3]) if len(shape) > 3 and isinstance(shape[3], int) else None
    return inp.name, channels, height, width


def preprocess_rec_image(
    img_path: Path,
    channels: int,
    target_h: int,
    fixed_w: int | None,
) -> np.ndarray:
    img = Image.open(img_path).convert("RGB" if channels == 3 else "L")
    w, h = img.size
    ratio = w / float(max(1, h))

    if fixed_w is not None:
        resized_w = min(fixed_w, max(1, int(math.ceil(target_h * ratio))))
        padded_w = fixed_w
    else:
        max_w = 480
        resized_w = min(max_w, max(1, int(math.ceil(target_h * ratio))))
        padded_w = max_w

    resized = img.resize((resized_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    if channels == 3:
        # PaddleOCR RecResizeImg reads BGR via cv2.
        arr = arr[:, :, ::-1]
        arr = (arr / 255.0 - 0.5) / 0.5
        chw = arr.transpose(2, 0, 1)
    else:
        arr = (arr / 255.0 - 0.5) / 0.5
        chw = arr[np.newaxis, :, :]

    padded = np.zeros((channels, target_h, padded_w), dtype=np.float32)
    padded[:, :, :resized_w] = chw
    return padded[np.newaxis, :, :, :]


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def select_pegon_samples(
    val_list_path: Path,
    num_samples: int,
) -> list[tuple[str, str]]:
    if not val_list_path.is_file():
        raise FileNotFoundError(f"Validation list not found: {val_list_path}")

    pegon_rows: list[tuple[str, str]] = []
    fallback_rows: list[tuple[str, str]] = []
    for raw in val_list_path.read_text(encoding="utf-8").splitlines():
        if "\t" not in raw:
            continue
        rel_path, label = raw.split("\t", 1)
        if any(ch in PEGON_CHAR_SET for ch in label):
            pegon_rows.append((rel_path, label))
        else:
            fallback_rows.append((rel_path, label))

    selected: list[tuple[str, str]] = []
    covered: set[str] = set()
    for row in pegon_rows:
        row_pegon = {ch for ch in row[1] if ch in PEGON_CHAR_SET}
        if row_pegon - covered:
            selected.append(row)
            covered |= row_pegon
            if len(selected) >= num_samples:
                return selected

    for row in pegon_rows + fallback_rows:
        if row not in selected:
            selected.append(row)
            if len(selected) >= num_samples:
                break

    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ONNX smoke test on validation Pegon images."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("pegon_ppocrv6_small_rec.onnx"),
    )
    parser.add_argument(
        "--dict-path",
        type=Path,
        default=Path("train_data/pegon_v6_dict.txt"),
    )
    parser.add_argument(
        "--val-list",
        type=Path,
        default=Path("train_data/val_list.txt"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("train_data"),
    )
    parser.add_argument("--num-samples", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f"ONNX model not found: {args.model}")

    session = ort.InferenceSession(
        str(args.model),
        providers=["CPUExecutionProvider"],
    )
    input_name, channels, target_h, fixed_w = resolve_input_spec(session)
    dict_chars = load_dictionary(args.dict_path)
    samples = select_pegon_samples(args.val_list, args.num_samples)
    if not samples:
        raise RuntimeError(f"No valid samples found in {args.val_list}")

    vocab: list[str] | None = None
    total_chars = 0
    total_edits = 0
    predicted_pegon: set[str] = set()

    print(
        f"Loaded ONNX model: {args.model} (input={input_name}, shape=[N, {channels}, {target_h}, {fixed_w or 'W'}])"
    )

    for idx, (rel_path, gt) in enumerate(samples, start=1):
        img_path = args.data_dir / rel_path
        tensor = preprocess_rec_image(img_path, channels, target_h, fixed_w)
        outputs = session.run(None, {input_name: tensor})
        logits = outputs[0]

        if vocab is None:
            vocab = build_ctc_vocab(dict_chars, int(logits.shape[-1]))

        pred = ctc_greedy_decode(logits, vocab)
        edits = levenshtein_distance(gt, pred)
        denom = max(1, len(gt))
        acc = max(0.0, 1.0 - edits / denom)

        total_chars += denom
        total_edits += edits
        predicted_pegon.update(ch for ch in pred if ch in PEGON_CHAR_SET)

        print(f"[{idx}] {rel_path}")
        print(f"  GT  : {gt}")
        print(f"  PRED: {pred}")
        print(f"  Char Accuracy: {acc * 100.0:.2f}%")

    overall_acc = max(0.0, 1.0 - total_edits / max(1, total_chars))
    print(f"\nOverall Char Accuracy: {overall_acc * 100.0:.2f}%")
    if predicted_pegon:
        found = ", ".join(f"U+{ord(ch):04X} ({ch})" for ch in sorted(predicted_pegon))
        print(f"Pegon characters predicted: {found}")
    else:
        print("WARNING: No Pegon characters appeared in predictions.")


if __name__ == "__main__":
    main()
