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
        raise FileNotFoundError(f"Training JSONL not found: {jsonl_path}")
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
        raise ValueError(f"Training JSONL is empty: {jsonl_path}")
    return samples


def build_messages(arabic: str, gandul: str | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Wenehana makna gandul basa Jawa pesantren kanggo matan iki:\n{arabic}"},
    ]
    if gandul is not None:
        messages.append({"role": "assistant", "content": gandul})
    return messages


def prepare_train_inputs(
    tokenizer: Any,
    sample: GandulSample,
    max_seq_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    prompt_text = tokenizer.apply_chat_template(
        build_messages(sample.arabic),
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        build_messages(sample.arabic, sample.gandul),
        tokenize=False,
        add_generation_prompt=False,
    )
    if tokenizer.eos_token and not full_text.endswith(tokenizer.eos_token):
        full_text = full_text + tokenizer.eos_token

    prompt_enc = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    )
    full_enc = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    )

    input_ids = full_enc["input_ids"]
    attention_mask = full_enc["attention_mask"]
    prompt_len = min(int(prompt_enc["input_ids"].shape[1]), int(input_ids.shape[1]))
    if prompt_len >= int(input_ids.shape[1]):
        raise ValueError(
            f"Prompt length ({prompt_len}) reached --max-seq-len ({max_seq_len}); "
            "no assistant tokens remain for loss computation."
        )

    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
    }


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
    peft_model = PeftModel.from_pretrained(base_model, str(best_lora_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"Merged standalone model saved to {merged_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tuning of Gemma 4 E2B/E4B for Jawa Pesantren Makna Gandul."
    )
    parser.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("data/makna_gandul_sample.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/ocr-pegon-work/gemma4_gandul"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-lora", type=Path, default=None)
    parser.add_argument("--merge", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be positive, got {args.grad_accum}")
    if args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive, got {args.lora_r}")
    if args.max_seq_len <= 0:
        raise ValueError(f"--max-seq-len must be positive, got {args.max_seq_len}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")

    set_seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_lora_dir = args.out_dir / "best_lora"
    merged_dir = args.out_dir / "merged"

    samples = load_jsonl(args.train_jsonl)
    print(f"Loaded {len(samples)} training samples from {args.train_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
    )
    inner = getattr(model, "model", model)
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(inner, attr) and getattr(inner, attr) is not None:
            setattr(inner, attr, None)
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
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(samples) / args.grad_accum)
    total_optim_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_optim_steps * 0.05))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    best_epoch_loss = float("inf")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        epoch_samples = list(samples)
        random.Random(args.seed + epoch).shuffle(epoch_samples)
        num_samples = len(epoch_samples)
        epoch_loss_sum = 0.0
        epoch_start = time.perf_counter()

        for idx, sample in enumerate(epoch_samples):
            window_idx = idx // args.grad_accum
            window_size = min(
                args.grad_accum, num_samples - window_idx * args.grad_accum
            )

            batch = prepare_train_inputs(tokenizer, sample, args.max_seq_len, device)
            outputs = model(**batch)
            loss = outputs.loss
            (loss / window_size).backward()

            epoch_loss_sum += float(loss.detach().item())

            is_accum_boundary = (idx + 1) % args.grad_accum == 0 or (idx + 1) == num_samples
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (idx + 1) % 200 == 0:
                dt_now = max(1e-6, time.perf_counter() - epoch_start)
                vram_now = torch.cuda.max_memory_allocated(device) / 1e9
                print(
                    f"[epoch {epoch}/{args.epochs} step {idx + 1}/{num_samples}] "
                    f"loss={epoch_loss_sum / (idx + 1):.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"speed={(idx + 1) / dt_now:.2f} samples/s vram={vram_now:.2f} GB"
                )

        avg_loss = epoch_loss_sum / max(1, num_samples)
        elapsed = max(1e-6, time.perf_counter() - epoch_start)
        cur_lr = scheduler.get_last_lr()[0]
        vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
        print(
            f"[epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} "
            f"lr={cur_lr:.2e} speed={num_samples / elapsed:.2f} samples/s "
            f"vram={vram_gb:.2f} GB"
        )

        if avg_loss < best_epoch_loss:
            best_epoch_loss = avg_loss
            best_lora_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_lora_dir))
            tokenizer.save_pretrained(str(best_lora_dir))
            print(f"Saved new best LoRA adapter (loss={best_epoch_loss:.4f}) to {best_lora_dir}")

    if args.merge:
        del model, optimizer, scheduler, trainable_params
        gc.collect()
        torch.cuda.empty_cache()
        export_merged_model(args.model_id, best_lora_dir, merged_dir, tokenizer)


if __name__ == "__main__":
    main()
