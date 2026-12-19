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
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

LORA_TARGET_MODULES = [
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
    "saking, ing dalem, kelawan, ing atase, keduwe, marang, hale, lamun, "
    "mangka, saktemene, kejaba) tumrap matan kitab kuning Arab. "
    "Wangsuli mung makna gandul basa Jawa wae tanpa nulis ulang teks Arab."
)

USER_PROMPT_TEMPLATE = "Wenehana makna gandul basa Jawa pesantren kanggo matan iki:\n{arabic}"


@dataclass(frozen=True)
class GandulSample:
    arabic: str
    meaning: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_meaning(gandul: str, line_no: int, jsonl_path: Path) -> str:
    if " : " not in gandul:
        raise ValueError(
            f"Missing ' : ' delimiter in 'gandul' at line {line_no} of {jsonl_path}"
        )
    meaning = gandul.split(" : ", 1)[1].strip()
    if not meaning:
        raise ValueError(
            f"Empty Javanese meaning after ' : ' at line {line_no} of {jsonl_path}"
        )
    return meaning


def load_jsonl(jsonl_path: Path, limit: int | None = None) -> list[GandulSample]:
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
            meaning = extract_meaning(gandul, line_no, jsonl_path)
            samples.append(GandulSample(arabic=arabic, meaning=meaning))
            if limit is not None and len(samples) >= limit:
                break
    if not samples:
        raise ValueError(f"JSONL file is empty: {jsonl_path}")
    return samples


def build_messages(arabic: str, meaning: str | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(arabic=arabic)},
    ]
    if meaning is not None:
        messages.append({"role": "assistant", "content": meaning})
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
    )
    full_text = tokenizer.apply_chat_template(
        build_messages(sample.arabic, sample.meaning),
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


def build_optimizer(
    trainable_params: list[torch.nn.Parameter],
    lr: float,
) -> tuple[torch.optim.Optimizer, bool]:
    try:
        return (
            torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01, fused=True),
            True,
        )
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01), False


def save_checkpoint(
    model: Any,
    tokenizer: Any,
    save_dir: Path,
    metric_name: str,
    metric_value: float,
    mode: str,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    label = "model" if mode == "full" else "LoRA adapter"
    print(f"Saved new best {label} ({metric_name}={metric_value:.4f}) to {save_dir}")


def export_merged_model(
    model_id: str,
    best_lora_dir: Path,
    merged_dir: Path,
    tokenizer: Any,
) -> None:
    from peft import PeftModel

    merged_dir.mkdir(parents=True, exist_ok=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(best_lora_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"Merged standalone model saved to {merged_dir}")


def resolve_save_dir(out_dir: Path, save_best_to: str | None, mode: str) -> Path:
    default_name = "best_model" if mode == "full" else "best_lora"
    target = Path(save_best_to) if save_best_to else Path(default_name)
    return target if target.is_absolute() else out_dir / target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Gemma 3 1B IT to output only Javanese Makna Gandul."
    )
    parser.add_argument("--model-id", type=str, default="google/gemma-3-1b-it")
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
        default=Path("/root/ocr-pegon-work/gemma3_1b_v5_jawa_only"),
    )
    parser.add_argument("--mode", choices=("full", "lora"), default="full")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-limit", type=int, default=300)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--save-best-to", type=str, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be positive, got {args.grad_accum}")
    if args.lr is not None and args.lr <= 0:
        raise ValueError(f"--lr must be positive, got {args.lr}")
    if args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive, got {args.lora_r}")
    if args.lora_alpha <= 0:
        raise ValueError(f"--lora-alpha must be positive, got {args.lora_alpha}")
    if args.max_seq_len <= 0:
        raise ValueError(f"--max-seq-len must be positive, got {args.max_seq_len}")
    if args.val_limit < 0:
        raise ValueError(f"--val-limit must be non-negative, got {args.val_limit}")
    if args.eval_every_steps < 0:
        raise ValueError(
            f"--eval-every-steps must be non-negative, got {args.eval_every_steps}"
        )


def main() -> None:
    args = parse_args()
    validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")

    lr: float = args.lr if args.lr is not None else (2e-5 if args.mode == "full" else 2e-4)
    set_seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_save_dir = resolve_save_dir(args.out_dir, args.save_best_to, args.mode)
    merged_dir = args.out_dir / "merged"

    train_samples = load_jsonl(args.train_jsonl)
    print(f"Loaded {len(train_samples)} training samples from {args.train_jsonl}")

    val_samples: list[GandulSample] = []
    if args.val_jsonl is not None and args.val_jsonl.is_file() and args.val_limit > 0:
        val_samples = load_jsonl(args.val_jsonl, limit=args.val_limit)
        print(f"Loaded {len(val_samples)} validation samples from {args.val_jsonl}")
    elif args.val_limit == 0:
        print("Validation disabled (--val-limit 0); using train loss for best checkpoint.")
    else:
        print(
            f"Validation JSONL not found ({args.val_jsonl}); using train loss for best checkpoint."
        )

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

    model: Any = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
    )
    model = model.to(device)
    torch.cuda.empty_cache()

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    gc_enabled = enable_gradient_checkpointing(model)
    print(f"Mode: {args.mode} | lr: {lr:.2e} | gradient_checkpointing: {gc_enabled}")

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=LORA_TARGET_MODULES,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    else:
        for param in model.parameters():
            param.requires_grad = True
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters: {total_params:,} (100.00%)")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer, fused_used = build_optimizer(trainable_params, lr)
    print(f"Optimizer: AdamW (fused={fused_used})")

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
    optim_step = 0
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
                optim_step += 1

                if (
                    args.eval_every_steps > 0
                    and val_encoded
                    and optim_step % args.eval_every_steps == 0
                ):
                    val_loss = evaluate_val_loss(
                        model, val_encoded, args.batch_size, pad_token_id, device
                    )
                    vram_now = torch.cuda.max_memory_allocated(device) / 1e9
                    print(
                        f"[epoch {epoch}/{args.epochs} optim_step {optim_step}/{total_optim_steps}] "
                        f"val_loss={val_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"vram={vram_now:.2f} GB"
                    )
                    if val_loss < best_metric_loss:
                        best_metric_loss = val_loss
                        save_checkpoint(
                            model, tokenizer, best_save_dir, "val_loss", val_loss, args.mode
                        )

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
        metric_name = "train_loss"
        metric_loss = avg_train_loss
        if val_encoded:
            val_loss = evaluate_val_loss(
                model, val_encoded, args.batch_size, pad_token_id, device
            )
            val_msg = f" val_loss={val_loss:.4f}"
            metric_name = "val_loss"
            metric_loss = val_loss

        print(
            f"[epoch {epoch}/{args.epochs}] train_loss={avg_train_loss:.4f}{val_msg} "
            f"lr={cur_lr:.2e} speed={num_samples / elapsed:.2f} samples/s "
            f"vram={vram_gb:.2f} GB"
        )

        if metric_loss < best_metric_loss:
            best_metric_loss = metric_loss
            save_checkpoint(
                model, tokenizer, best_save_dir, metric_name, best_metric_loss, args.mode
            )

    if args.mode == "lora":
        del model, optimizer, scheduler, trainable_params
        gc.collect()
        torch.cuda.empty_cache()
        export_merged_model(args.model_id, best_save_dir, merged_dir, tokenizer)


if __name__ == "__main__":
    main()
