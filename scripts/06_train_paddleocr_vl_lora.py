from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    text: str
    style: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(jsonl_path: Path, data_dir: Path) -> list[SampleRecord]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {jsonl_path}")
    records: list[SampleRecord] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            img_path = data_dir / item["image"]
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Missing image at line {line_no} of {jsonl_path}: {img_path}"
                )
            records.append(
                SampleRecord(
                    image_path=img_path,
                    text=str(item["text"]),
                    style=str(item.get("style", "unknown")),
                )
            )
    if not records:
        raise ValueError(f"Dataset manifest is empty: {jsonl_path}")
    return records


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def char_accuracy(pred: str, target: str) -> float:
    max_len = max(len(pred), len(target))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(pred, target)
    return max(0.0, 1.0 - dist / max_len)


def build_user_message(img: Image.Image) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "OCR:"},
        ],
    }


def build_assistant_message(target_text: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": target_text}],
    }


def move_inputs_to_device(
    inputs: dict[str, Any],
    device: torch.device,
    float_dtype: torch.dtype,
) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, val in inputs.items():
        if isinstance(val, torch.Tensor):
            if val.is_floating_point():
                moved[key] = val.to(device=device, dtype=float_dtype)
            else:
                moved[key] = val.to(device=device)
        else:
            moved[key] = val
    return moved


def prepare_train_inputs(
    processor: Any,
    record: SampleRecord,
    device: torch.device,
) -> dict[str, Any]:
    with Image.open(record.image_path) as raw_img:
        img = raw_img.convert("RGB")

    user_msg = build_user_message(img)
    assistant_msg = build_assistant_message(record.text)

    prompt_inputs = processor.apply_chat_template(
        [user_msg],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    full_inputs = processor.apply_chat_template(
        [user_msg, assistant_msg],
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels

    return move_inputs_to_device(dict(full_inputs), device, torch.bfloat16)


def select_eval_subset(
    val_records: list[SampleRecord],
    eval_samples: int,
    seed: int,
) -> list[SampleRecord]:
    if eval_samples <= 0 or eval_samples >= len(val_records):
        return list(val_records)

    rng = random.Random(seed)
    by_style: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in val_records:
        by_style[rec.style].append(rec)

    for recs in by_style.values():
        rng.shuffle(recs)

    selected: list[SampleRecord] = []
    style_names = sorted(by_style.keys())
    idx_by_style = {name: 0 for name in style_names}

    while len(selected) < eval_samples:
        added = False
        for name in style_names:
            idx = idx_by_style[name]
            if idx < len(by_style[name]):
                selected.append(by_style[name][idx])
                idx_by_style[name] = idx + 1
                added = True
                if len(selected) >= eval_samples:
                    break
        if not added:
            break

    return selected


@torch.inference_mode()
def evaluate_model(
    model: Any,
    processor: Any,
    eval_records: list[SampleRecord],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", None)
    if prev_use_cache is not None:
        model.config.use_cache = True

    scores_all: list[float] = []
    scores_by_style: dict[str, list[float]] = defaultdict(list)

    for rec in eval_records:
        with Image.open(rec.image_path) as raw_img:
            img = raw_img.convert("RGB")
        user_msg = build_user_message(img)
        prompt_inputs = processor.apply_chat_template(
            [user_msg],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt_inputs = move_inputs_to_device(dict(prompt_inputs), device, torch.bfloat16)
        prompt_len = int(prompt_inputs["input_ids"].shape[1])

        generated_ids = model.generate(
            **prompt_inputs,
            max_new_tokens=96,
            do_sample=False,
            use_cache=True,
        )
        new_tokens = generated_ids[:, prompt_len:]
        pred = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

        acc = char_accuracy(pred, rec.text)
        scores_all.append(acc)
        scores_by_style[rec.style].append(acc)

    if prev_use_cache is not None:
        model.config.use_cache = prev_use_cache
    model.train()

    metrics: dict[str, float] = {
        "overall": sum(scores_all) / max(1, len(scores_all)),
    }
    for style_name, vals in sorted(scores_by_style.items()):
        metrics[style_name] = sum(vals) / len(vals)
    return metrics


def enable_gradient_checkpointing(model: Any) -> bool:
    if not hasattr(model, "gradient_checkpointing_enable"):
        return False
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return True


def copy_remote_code_files(model_id: str, merged_dir: Path) -> int:
    local_candidate = Path(model_id)
    if local_candidate.is_dir():
        snapshot_dir = local_candidate
    else:
        snapshot_dir = Path(snapshot_download(model_id, local_files_only=True))

    copied = 0
    for py_file in sorted(snapshot_dir.glob("*.py")):
        shutil.copy2(py_file, merged_dir / py_file.name)
        copied += 1
    return copied


def export_merged_model(
    model_id: str,
    best_lora_dir: Path,
    merged_dir: Path,
    processor: Any,
) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(best_lora_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir))
    processor.save_pretrained(str(merged_dir))
    copied = copy_remote_code_files(model_id, merged_dir)
    print(f"Merged standalone model saved to {merged_dir} ({copied} remote .py files copied)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tuning of PaddleOCR-VL-1.8 on kitab Pegon dataset."
    )
    parser.add_argument("--model-id", type=str, default="PaddlePaddle/PaddleOCR-VL-1.8")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/root/ocr-pegon-work/vl_data"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/ocr-pegon-work/paddleocr_vl_pegon"),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--eval-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be positive, got {args.grad_accum}")
    if args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive, got {args.lora_r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")

    set_seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_lora_dir = args.out_dir / "best_lora"
    merged_dir = args.out_dir / "merged"

    train_records = load_jsonl(args.data_dir / "train.jsonl", args.data_dir)
    val_records = load_jsonl(args.data_dir / "val.jsonl", args.data_dir)
    eval_subset = select_eval_subset(val_records, args.eval_samples, seed=args.seed)
    print(
        f"Loaded train={len(train_records)}, val={len(val_records)}, eval_subset={len(eval_subset)}"
    )

    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    gc_enabled = enable_gradient_checkpointing(model)
    print(f"Gradient checkpointing enabled: {gc_enabled}")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(train_records) / args.grad_accum)
    total_optim_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_optim_steps * 0.05))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    best_char_acc = -1.0
    global_micro_step = 0
    window_loss_sum = 0.0
    window_steps = 0
    window_start_time = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        epoch_records = list(train_records)
        random.Random(args.seed + epoch).shuffle(epoch_records)
        num_samples = len(epoch_records)

        for idx, rec in enumerate(epoch_records):
            window_idx = idx // args.grad_accum
            window_size = min(
                args.grad_accum, num_samples - window_idx * args.grad_accum
            )

            batch = prepare_train_inputs(processor, rec, device)
            outputs = model(**batch)
            loss = outputs.loss
            (loss / window_size).backward()

            window_loss_sum += float(loss.detach().item())
            window_steps += 1
            global_micro_step += 1

            is_accum_boundary = (idx + 1) % args.grad_accum == 0 or (idx + 1) == num_samples
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if global_micro_step % 100 == 0:
                elapsed = max(1e-6, time.perf_counter() - window_start_time)
                avg_loss = window_loss_sum / max(1, window_steps)
                speed = window_steps / elapsed
                cur_lr = scheduler.get_last_lr()[0]
                vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
                print(
                    f"[epoch {epoch}/{args.epochs} step {idx + 1}/{num_samples}] "
                    f"loss={avg_loss:.4f} lr={cur_lr:.2e} "
                    f"speed={speed:.2f} samples/s vram={vram_gb:.2f} GB"
                )
                window_loss_sum = 0.0
                window_steps = 0
                window_start_time = time.perf_counter()

        metrics = evaluate_model(model, processor, eval_subset, device)
        overall_acc = metrics["overall"]
        horiz_acc = metrics.get("horizontal", float("nan"))
        slant_acc = metrics.get("slanted", float("nan"))
        extra = ""
        if "noisy" in metrics:
            extra = f" noisy={metrics['noisy']:.4f}"
        print(
            f"[epoch {epoch}/{args.epochs} eval] "
            f"overall={overall_acc:.4f} horizontal={horiz_acc:.4f} "
            f"slanted={slant_acc:.4f}{extra}"
        )

        if overall_acc > best_char_acc:
            best_char_acc = overall_acc
            best_lora_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_lora_dir))
            print(f"Saved new best LoRA adapter (char_acc={best_char_acc:.4f}) to {best_lora_dir}")

    del model, optimizer, scheduler, trainable_params
    gc.collect()
    torch.cuda.empty_cache()

    export_merged_model(args.model_id, best_lora_dir, merged_dir, processor)


if __name__ == "__main__":
    main()
