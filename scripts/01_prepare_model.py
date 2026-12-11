from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import paddle
from huggingface_hub import hf_hub_download

REPO_ID = "medyas/arabic_PP-OCRv6_small_rec"
DOWNLOAD_FILES = (
    "arabic_PP-OCRv6_small_rec.pdparams",
    "PP-OCRv6_small_rec.yml",
    "ppocrv5_arabic_dict.txt",
)

PEGON_CHARS = (
    "\u0686",  # Ca
    "\u06A0",  # Nga
    "\u06A4",  # Pa
    "\u06AC",  # Ga
    "\u06BD",  # Nya
    "\u0653",  # Pepet/Madda
)
FORBIDDEN_VARIANTS = frozenset(("\u08B4", "\u0762", "\u06AF", "\u06D1"))


def download_base_assets(dest_dir: Path) -> dict[str, Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename in DOWNLOAD_FILES:
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=str(dest_dir),
        )
        paths[filename] = Path(local_path)
    return paths


def read_dict_lines(dict_path: Path) -> list[str]:
    raw_lines = dict_path.read_text(encoding="utf-8").splitlines()
    return [line.rstrip("\r\n") for line in raw_lines if line.rstrip("\r\n") != ""]


def build_pegon_dict(base_dict_path: Path, out_dict_path: Path) -> tuple[int, int]:
    chars = read_dict_lines(base_dict_path)
    old_len = len(chars)
    existing = set(chars)
    added = 0

    for ch in PEGON_CHARS:
        if ch in FORBIDDEN_VARIANTS:
            raise ValueError(f"Forbidden variant in PEGON_CHARS: U+{ord(ch):04X}")
        if ch not in existing:
            chars.append(ch)
            existing.add(ch)
            added += 1

    out_dict_path.parent.mkdir(parents=True, exist_ok=True)
    with out_dict_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(chars) + "\n")

    return old_len, added


def is_ctc_head_tensor_key(key: str) -> bool:
    kl = key.lower()
    if "norm" in kl or "bn" in kl:
        return False
    return ("ctc" in kl or "head" in kl) and any(
        tok in kl for tok in ("fc", "linear", "weight", "bias")
    )


def expand_tensor_array(
    arr: np.ndarray,
    old_dict_len: int,
    added_chars: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if added_chars == 0:
        return arr

    last_dim = arr.shape[-1]
    if arr.ndim == 2:
        new_slice = rng.normal(0.0, 0.01, size=(arr.shape[0], added_chars)).astype(
            arr.dtype
        )
    elif arr.ndim == 1:
        new_slice = np.zeros((added_chars,), dtype=arr.dtype)
    else:
        raise ValueError(f"Unsupported CTCHead tensor ndim: {arr.ndim}")

    if last_dim == old_dict_len + 2:
        return np.concatenate([arr[..., :-1], new_slice, arr[..., -1:]], axis=-1)
    if last_dim == old_dict_len + 1:
        return np.concatenate([arr, new_slice], axis=-1)

    raise ValueError(
        f"Unexpected last_dim={last_dim} for old_dict_len={old_dict_len}"
    )


def expand_state_dict(
    state: dict[str, Any],
    old_dict_len: int,
    added_chars: int,
    rng: np.random.Generator,
    prefix: str = "",
) -> tuple[dict[str, Any], list[tuple[str, tuple[int, ...], tuple[int, ...]]]]:
    target_dims = {old_dict_len + 1, old_dict_len + 2}
    updated: dict[str, Any] = {}
    expanded_log: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    for key, value in state.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            sub_dict, sub_log = expand_state_dict(
                value, old_dict_len, added_chars, rng, prefix=full_key
            )
            updated[key] = sub_dict
            expanded_log.extend(sub_log)
            continue

        is_paddle_tensor = isinstance(value, paddle.Tensor)
        is_ndarray = isinstance(value, np.ndarray)
        if not (is_paddle_tensor or is_ndarray):
            updated[key] = value
            continue

        arr = value.numpy() if is_paddle_tensor else value
        if (
            arr.ndim in (1, 2)
            and arr.shape[-1] in target_dims
            and is_ctc_head_tensor_key(full_key)
        ):
            old_shape = tuple(int(d) for d in arr.shape)
            new_arr = expand_tensor_array(arr, old_dict_len, added_chars, rng)
            new_shape = tuple(int(d) for d in new_arr.shape)
            updated[key] = (
                paddle.to_tensor(new_arr, dtype=value.dtype)
                if is_paddle_tensor
                else new_arr
            )
            expanded_log.append((full_key, old_shape, new_shape))
        else:
            updated[key] = value

    return updated, expanded_log


def perform_weight_surgery(
    src_ckpt: Path,
    dst_ckpt: Path,
    old_dict_len: int,
    added_chars: int,
    seed: int = 42,
) -> list[tuple[str, tuple[int, ...], tuple[int, ...]]]:
    state = paddle.load(str(src_ckpt))
    if not isinstance(state, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(state).__name__}")

    rng = np.random.default_rng(seed)
    updated_state, expanded_log = expand_state_dict(
        state, old_dict_len=old_dict_len, added_chars=added_chars, rng=rng
    )
    if not expanded_log:
        raise RuntimeError(
            f"No CTCHead tensors matched last_dim in ({old_dict_len + 1}, {old_dict_len + 2})"
        )

    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(updated_state, str(dst_ckpt))
    return expanded_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Arabic PP-OCRv6 Small, build Pegon dict, and expand CTCHead."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("pretrain_models/arabic_v6"),
    )
    parser.add_argument(
        "--dict-out",
        type=Path,
        default=Path("train_data/pegon_v6_dict.txt"),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assets = download_base_assets(args.model_dir)
    base_dict_path = assets["ppocrv5_arabic_dict.txt"]
    base_ckpt_path = assets["arabic_PP-OCRv6_small_rec.pdparams"]
    pegon_ckpt_path = args.model_dir / "pegon_init.pdparams"

    old_len, added = build_pegon_dict(base_dict_path, args.dict_out)
    print(
        f"Dictionary written: {args.dict_out} (base={old_len}, added={added}, total={old_len + added})"
    )

    expanded = perform_weight_surgery(
        src_ckpt=base_ckpt_path,
        dst_ckpt=pegon_ckpt_path,
        old_dict_len=old_len,
        added_chars=added,
        seed=args.seed,
    )
    print(f"Saved expanded checkpoint: {pegon_ckpt_path}")
    for name, old_shape, new_shape in expanded:
        print(f"  {name}: {old_shape} -> {new_shape}")


if __name__ == "__main__":
    main()
