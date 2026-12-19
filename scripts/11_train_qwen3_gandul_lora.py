from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

QWEN35_LANGUAGE_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(?:linear_attn\.(?:out_proj|in_proj_qkv|in_proj_z)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))$"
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

SYSTEM_PROMPT = (
    "Sampeyan minangka kiai lan ahli nahwu-sharaf pesantren Jawa. "
    "Tugas sampeyan yaiku menehi makna gandul basa Jawa pesantren "
    "(nganggo tetenger i'rab klasik kayata utawi, iku, sapa, apa, ing, "
    "saking, ing dalem, kelawan, ing atase, mangka, lamun) tumrap matan "
    "kitab kuning Arab ing format: <matan arab> : <makna gandul jawa pesantren>."
)


@dataclass(frozen=True)
class GandulSample:
    arabic: str
    gandul: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(jsonl_path: Path) -> list[GandulSample]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")
    samples: list[GandulSample] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            arabic = str(item.get("arabic", "")).strip()
            gandul = str(item.get("gandul", "")).strip()
            if not arabic or not gandul:
                raise ValueError(
                    f"Missing 'arabic' or 'gandul' at line {line_no} of {jsonl_path}"
                )
            samples.append(GandulSample(arabic=arabic, gandul=gandul))
    if not samples:
        raise ValueError(f"JSONL file is empty: {jsonl_path}")
    return samples


def build_messages(arabic: str, gandul: str | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Wenehana makna gandul basa Jawa pesantren kanggo matan iki:\n{arabic}",
        },
    ]
    if gandul is not None:
        messages.append({"role": "assistant", "content": gandul})
    return messages


def encode_sample(
    tokenizer: Any,
    sample: GandulSample,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    prompt_text = tokenizer.apply_chat_template(
        build_messages(sample.arabic),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = tokenizer.apply_chat_template(
        build_messages(sample.arabic, sample.gandul),
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if tokenizer.eos_token and not full_text.endswith(tokenizer.eos_token):
        full_text = full_text + tokenizer.eos_token

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
    )["input_ids"]
    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
    )["input_ids"]

    prompt_len = min(len(prompt_ids), len(full_ids))
    if prompt_len >= len(full_ids):
        raise ValueError(
            f"Prompt length ({prompt_len}) reached --max-seq-len ({max_seq_len}); "
            "no assistant tokens remain for loss computation."
        )

    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return full_ids, labels


def collate_batch(
    batch_items: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_len = max(len(input_ids) for input_ids, _ in batch_items)
    input_ids_batch: list[list[int]] = []
    attention_mask_batch: list[list[int]] = []
    labels_batch: list[list[int]] = []

    for input_ids, labels in batch_items:
        pad_len = max_len - len(input_ids)
        input_ids_batch.append(input_ids + [pad_token_id] * pad_len)
        attention_mask_batch.append([1] * len(input_ids) + [0] * pad_len)
        labels_batch.append(labels + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids_batch, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(
            attention_mask_batch, dtype=torch.long, device=device
        ),
        "labels": torch.tensor(labels_batch, dtype=torch.long, device=device),
    }


def evaluate_val_loss(
    model: Any,
    val_encoded: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_token_id: int,
    device: torch.device,
) -> float:
    model.eval()
    loss_sum = 0.0
    total_samples = 0
    with torch.no_grad():
        for start in range(0, len(val_encoded), batch_size):
            batch_items = val_encoded[start : start + batch_size]
            batch = collate_batch(batch_items, pad_token_id, device)
            outputs = model(**batch)
            n = len(batch_items)
            loss_sum += float(outputs.loss.detach().item()) * n
            total_samples += n
    model.train()
    return loss_sum / max(1, total_samples)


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


def load_qwen_model(model_id: str, drop_visual: bool = False) -> tuple[Any, str]:
    cfg = AutoConfig.from_pretrained(model_id)
    model_type = getattr(cfg, "model_type", "")
    if model_type == "qwen3_5":
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
        )
        if drop_visual and hasattr(model, "model") and hasattr(model.model, "visual"):
            model.model.visual = None
        return model, model_type
    return (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
        ),
        model_type,
    )


def export_merged_model(
    model_id: str,
    best_lora_dir: Path,
    merged_dir: Path,
    tokenizer: Any,
) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)
    base_model, _ = load_qwen_model(model_id, drop_visual=False)
    peft_model = PeftModel.from_pretrained(base_model, str(best_lora_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"Merged standalone model saved to {merged_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tuning of Qwen3 for Jawa Pesantren Makna Gandul."
    )
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("data/makna_gandul_train.jsonl"),
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path("data/makna_gandul_val.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/ocr-pegon-work/qwen3_06b_gandul"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-lora", type=Path, default=None)
    parser.add_argument("--merge", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be positive, got {args.grad_accum}")
    if args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive, got {args.lora_r}")
    if args.lora_alpha <= 0:
        raise ValueError(f"--lora-alpha must be positive, got {args.lora_alpha}")
    if args.max_seq_len <= 0:
        raise ValueError(f"--max-seq-len must be positive, got {args.max_seq_len}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")

    set_seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_lora_dir = args.out_dir / "best_lora"
    merged_dir = args.out_dir / "merged"

    train_samples = load_jsonl(args.train_jsonl)
    print(f"Loaded {len(train_samples)} training samples from {args.train_jsonl}")

    val_samples: list[GandulSample] = []
    if args.val_jsonl is not None and args.val_jsonl.is_file():
        val_samples = load_jsonl(args.val_jsonl)[:200]
        print(f"Loaded {len(val_samples)} validation samples from {args.val_jsonl}")
    else:
        print(f"Validation JSONL not found ({args.val_jsonl}); using train loss for best_lora.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )

    train_encoded = [
        encode_sample(tokenizer, sample, args.max_seq_len) for sample in train_samples
    ]
    val_encoded = [
        encode_sample(tokenizer, sample, args.max_seq_len) for sample in val_samples
    ]

    model, model_type = load_qwen_model(args.model_id, drop_visual=True)
    model = model.to(device)
    torch.cuda.empty_cache()

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    gc_enabled = enable_gradient_checkpointing(model)
    print(f"Gradient checkpointing enabled: {gc_enabled}")

    if args.init_lora is not None:
        if not args.init_lora.is_dir():
            raise FileNotFoundError(f"--init-lora directory not found: {args.init_lora}")
        model = PeftModel.from_pretrained(model, str(args.init_lora), is_trainable=True)
        print(f"Resumed trainable LoRA adapter from {args.init_lora}")
    else:
        target_modules: Any = (
            QWEN35_LANGUAGE_TARGET_REGEX if model_type == "qwen3_5" else TARGET_MODULES
        )
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    num_batches = math.ceil(len(train_encoded) / args.batch_size)
    steps_per_epoch = math.ceil(num_batches / args.grad_accum)
    total_optim_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_optim_steps * 0.05))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    best_metric_loss = float("inf")
    log_every_batches = max(1, 200 // args.batch_size)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        epoch_items = list(train_encoded)
        random.Random(args.seed + epoch).shuffle(epoch_items)
        batches = [
            epoch_items[i : i + args.batch_size]
            for i in range(0, len(epoch_items), args.batch_size)
        ]
        num_samples = len(epoch_items)
        epoch_loss_sum = 0.0
        samples_seen = 0
        epoch_start = time.perf_counter()

        for batch_idx, batch_items in enumerate(batches):
            window_idx = batch_idx // args.grad_accum
            window_size = min(
                args.grad_accum, len(batches) - window_idx * args.grad_accum
            )

            batch = collate_batch(batch_items, pad_token_id, device)
            outputs = model(**batch)
            loss = outputs.loss
            (loss / window_size).backward()

            n = len(batch_items)
            epoch_loss_sum += float(loss.detach().item()) * n
            samples_seen += n

            is_accum_boundary = (
                (batch_idx + 1) % args.grad_accum == 0
                or (batch_idx + 1) == len(batches)
            )
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (batch_idx + 1) % log_every_batches == 0:
                dt_now = max(1e-6, time.perf_counter() - epoch_start)
                vram_now = torch.cuda.max_memory_allocated(device) / 1e9
                print(
                    f"[epoch {epoch}/{args.epochs} sample {samples_seen}/{num_samples}] "
                    f"loss={epoch_loss_sum / samples_seen:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"speed={samples_seen / dt_now:.2f} samples/s vram={vram_now:.2f} GB"
                )

        avg_train_loss = epoch_loss_sum / max(1, samples_seen)
        elapsed = max(1e-6, time.perf_counter() - epoch_start)
        cur_lr = scheduler.get_last_lr()[0]
        vram_gb = torch.cuda.max_memory_allocated(device) / 1e9

        val_msg = ""
        metric_loss = avg_train_loss
        if val_encoded:
            val_loss = evaluate_val_loss(
                model, val_encoded, args.batch_size, pad_token_id, device
            )
            val_msg = f" val_loss={val_loss:.4f}"
            metric_loss = val_loss

        print(
            f"[epoch {epoch}/{args.epochs}] train_loss={avg_train_loss:.4f}{val_msg} "
            f"lr={cur_lr:.2e} speed={num_samples / elapsed:.2f} samples/s "
            f"vram={vram_gb:.2f} GB"
        )

        if metric_loss < best_metric_loss:
            best_metric_loss = metric_loss
            best_lora_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_lora_dir))
            tokenizer.save_pretrained(str(best_lora_dir))
            metric_name = "val_loss" if val_encoded else "train_loss"
            print(
                f"Saved new best LoRA adapter ({metric_name}={best_metric_loss:.4f}) "
                f"to {best_lora_dir}"
            )

    if args.merge:
        del model, optimizer, scheduler, trainable_params
        gc.collect()
        torch.cuda.empty_cache()
        export_merged_model(args.model_id, best_lora_dir, merged_dir, tokenizer)


if __name__ == "__main__":
    main()
