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
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

LORA_TARGET_MODULES = (
    r".*language_model\.layers\.\d+\.(self_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)


@dataclass(frozen=True)
class NahwuSample:
    mode: str
    system: str
    user: str
    assistant: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(jsonl_path: Path) -> list[NahwuSample]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")
    samples: list[NahwuSample] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            mode = str(item.get("mode", "")).strip()
            system = str(item.get("system", "")).strip()
            user = str(item.get("user", "")).strip()
            assistant = str(item.get("assistant", "")).strip()
            if not system or not user or not assistant:
                raise ValueError(
                    f"Missing 'system', 'user', or 'assistant' at line {line_no} of {jsonl_path}"
                )
            samples.append(
                NahwuSample(mode=mode, system=system, user=user, assistant=assistant)
            )
    if not samples:
        raise ValueError(f"JSONL is empty: {jsonl_path}")
    return samples


def build_messages(
    sample: NahwuSample,
    include_assistant: bool = False,
) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": sample.system},
        {"role": "user", "content": sample.user},
    ]
    if include_assistant:
        messages.append({"role": "assistant", "content": sample.assistant})
    return messages


def encode_sample(
    tokenizer: Any,
    sample: NahwuSample,
    max_seq_len: int,
) -> tuple[list[int], int]:
    prompt_text = tokenizer.apply_chat_template(
        build_messages(sample, include_assistant=False),
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        build_messages(sample, include_assistant=True),
        tokenize=False,
        add_generation_prompt=False,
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
    return full_ids, prompt_len


def prepare_batch_inputs(
    tokenizer: Any,
    batch_samples: list[NahwuSample],
    max_seq_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoded = [encode_sample(tokenizer, s, max_seq_len) for s in batch_samples]
    max_len = max(len(ids) for ids, _ in encoded)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    bsz = len(encoded)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for row_idx, (ids, prompt_len) in enumerate(encoded):
        seq_len = len(ids)
        seq_tensor = torch.tensor(ids, dtype=torch.long)
        input_ids[row_idx, :seq_len] = seq_tensor
        attention_mask[row_idx, :seq_len] = 1
        labels[row_idx, prompt_len:seq_len] = seq_tensor[prompt_len:seq_len]

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
    }


def drop_multimodal_towers(model: Any) -> None:
    inner = getattr(model, "model", model)
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(inner, attr) and getattr(inner, attr) is not None:
            setattr(inner, attr, None)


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


def evaluate(
    model: Any,
    tokenizer: Any,
    val_samples: list[NahwuSample],
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    total_samples = 0

    with torch.inference_mode():
        for start in range(0, len(val_samples), batch_size):
            batch_samples = val_samples[start : start + batch_size]
            batch = prepare_batch_inputs(tokenizer, batch_samples, max_seq_len, device)
            outputs = model(**batch)
            bsz = len(batch_samples)
            loss_sum += float(outputs.loss.detach().item()) * bsz
            total_samples += bsz

    if was_training:
        model.train()
    return loss_sum / max(1, total_samples)


def export_merged_model(
    model_id: str,
    best_lora_dir: Path,
    merged_dir: Path,
    tokenizer: Any,
) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
    )
    drop_multimodal_towers(base_model)
    peft_model = PeftModel.from_pretrained(base_model, str(best_lora_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"Merged standalone model saved to {merged_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incremental LoRA fine-tuning of Gemma 4 E2B for multi-mode Ahli Nahwu."
    )
    parser.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("data/nahwu_v4_train.jsonl"),
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path("data/nahwu_v4_val.jsonl"),
    )
    parser.add_argument(
        "--init-lora",
        type=Path,
        default=Path("/root/ocr-pegon-work/gemma4_gandul_v3/best_lora"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/ocr-pegon-work/gemma4_nahwu_v4"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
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
    val_samples = load_jsonl(args.val_jsonl)
    print(f"Loaded {len(train_samples)} train samples from {args.train_jsonl}")
    print(f"Loaded {len(val_samples)} val samples from {args.val_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
    )
    drop_multimodal_towers(model)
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
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=LORA_TARGET_MODULES,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    batches_per_epoch = math.ceil(len(train_samples) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_optim_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_optim_steps * 0.05))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    best_val_loss = float("inf")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        epoch_samples = list(train_samples)
        random.Random(args.seed + epoch).shuffle(epoch_samples)
        num_samples = len(epoch_samples)
        num_batches = math.ceil(num_samples / args.batch_size)

        epoch_loss_sum = 0.0
        seen_samples = 0
        epoch_start = time.perf_counter()

        for batch_idx in range(num_batches):
            window_idx = batch_idx // args.grad_accum
            window_size = min(
                args.grad_accum, num_batches - window_idx * args.grad_accum
            )

            start = batch_idx * args.batch_size
            batch_samples = epoch_samples[start : start + args.batch_size]
            bsz = len(batch_samples)

            batch = prepare_batch_inputs(tokenizer, batch_samples, args.max_seq_len, device)
            outputs = model(**batch)
            loss = outputs.loss
            (loss / window_size).backward()

            prev_seen = seen_samples
            seen_samples += bsz
            epoch_loss_sum += float(loss.detach().item()) * bsz

            is_accum_boundary = (
                (batch_idx + 1) % args.grad_accum == 0 or (batch_idx + 1) == num_batches
            )
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (prev_seen // 100) < (seen_samples // 100):
                dt_now = max(1e-6, time.perf_counter() - epoch_start)
                vram_now = torch.cuda.max_memory_allocated(device) / 1e9
                print(
                    f"[epoch {epoch}/{args.epochs} sample {seen_samples}/{num_samples}] "
                    f"loss={epoch_loss_sum / seen_samples:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} "
                    f"speed={seen_samples / dt_now:.2f} samples/s "
                    f"vram={vram_now:.2f} GB"
                )

        train_loss = epoch_loss_sum / max(1, seen_samples)
        val_loss = evaluate(
            model, tokenizer, val_samples, args.batch_size, args.max_seq_len, device
        )
        elapsed = max(1e-6, time.perf_counter() - epoch_start)
        cur_lr = scheduler.get_last_lr()[0]
        vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
        print(
            f"[epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} lr={cur_lr:.2e} "
            f"speed={seen_samples / elapsed:.2f} samples/s vram={vram_gb:.2f} GB"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lora_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_lora_dir))
            tokenizer.save_pretrained(str(best_lora_dir))
            print(
                f"Saved new best LoRA adapter (val_loss={best_val_loss:.4f}) to {best_lora_dir}"
            )

    if args.merge:
        del model, optimizer, scheduler, trainable_params
        gc.collect()
        torch.cuda.empty_cache()
        export_merged_model(args.model_id, best_lora_dir, merged_dir, tokenizer)


if __name__ == "__main__":
    main()
