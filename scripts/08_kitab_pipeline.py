from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "Sampeyan minangka kiai lan ahli nahwu-sharaf pesantren Jawa. "
    "Tugas sampeyan yaiku menehi makna gandul basa Jawa pesantren "
    "(nganggo tetenger i'rab klasik kayata utawi, iku, sapa, apa, ing, "
    "saking, ing dalem, kelawan, ing atase, mangka, lamun) tumrap matan "
    "kitab kuning Arab ing format: <matan arab> : <makna gandul jawa pesantren>."
)


@dataclass(frozen=True)
class PipelineResult:
    image: str
    ocr_text: str
    gandul_text: str
    ocr_sec: float
    gandul_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_env_with_lib_dir(binary_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_dir = str(binary_path.parent)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing}" if existing else lib_dir
    return env


def build_gandul_user_prompt(ocr_text: str) -> str:
    return f"Wenehana makna gandul basa Jawa pesantren kanggo matan iki:\n{ocr_text}"


def run_stage1_ocr(
    image: Path,
    ocr_gguf: Path,
    ocr_mmproj: Path,
    mtmd_bin: Path,
    threads: int,
) -> tuple[str, float]:
    for label, path in (
        ("Image", image),
        ("OCR GGUF", ocr_gguf),
        ("OCR mmproj", ocr_mmproj),
        ("llama-mtmd-cli", mtmd_bin),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    cmd = [
        str(mtmd_bin),
        "-m",
        str(ocr_gguf),
        "--mmproj",
        str(ocr_mmproj),
        "--image",
        str(image),
        "-t",
        str(threads),
        "--jinja",
        "--temp",
        "0",
        "-n",
        "128",
        "--no-warmup",
        "-p",
        "OCR:",
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=build_env_with_lib_dir(mtmd_bin),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"Stage 1 llama-mtmd-cli failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    ocr_text = "\n".join(lines).strip()
    return ocr_text, elapsed


def run_stage2_hf(
    ocr_text: str,
    model_id: str,
    lora_dir: Path | None,
) -> tuple[str, float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if lora_dir is not None and not lora_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {lora_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    if lora_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_dir)).to(device)
    model.eval()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_gandul_user_prompt(ocr_text)},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            use_cache=True,
        )

    new_tokens = generated_ids[:, prompt_len:]
    gandul_text = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    elapsed = time.perf_counter() - t0
    return gandul_text, elapsed


def run_stage2_gguf(
    ocr_text: str,
    gemma_gguf: Path,
    llama_cli_bin: Path,
    threads: int,
) -> tuple[str, float]:
    for label, path in (
        ("Gemma GGUF", gemma_gguf),
        ("llama-cli", llama_cli_bin),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    cmd = [
        str(llama_cli_bin),
        "-m",
        str(gemma_gguf),
        "-t",
        str(threads),
        "--jinja",
        "--single-turn",
        "--no-display-prompt",
        "--temp",
        "0",
        "-n",
        "256",
        "-sys",
        SYSTEM_PROMPT,
        "-p",
        build_gandul_user_prompt(ocr_text),
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=build_env_with_lib_dir(llama_cli_bin),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"Stage 2 llama-cli failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )

    gandul_text = proc.stdout.strip()
    return gandul_text, elapsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end 2-stage Kitab OCR (PaddleOCR-VL GGUF) -> Makna Gandul (Gemma 4)."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--ocr-gguf",
        type=Path,
        default=Path("paddleocr_vl_pegon_gguf/paddleocr_vl_pegon_q4_k_m.gguf"),
    )
    parser.add_argument(
        "--ocr-mmproj",
        type=Path,
        default=Path("paddleocr_vl_pegon_gguf/paddleocr_vl_pegon_mmproj_f16.gguf"),
    )
    parser.add_argument(
        "--mtmd-bin",
        type=Path,
        default=Path("/root/ocr-pegon-work/llama.cpp/build/bin/llama-mtmd-cli"),
    )
    parser.add_argument(
        "--gemma-backend",
        choices=["hf", "gguf", "none"],
        default="hf",
    )
    parser.add_argument(
        "--gemma-model",
        type=str,
        default="google/gemma-4-E2B-it",
    )
    parser.add_argument("--gemma-lora", type=Path, default=None)
    parser.add_argument(
        "--llama-cli-bin",
        type=Path,
        default=Path("/root/ocr-pegon-work/llama.cpp/build/bin/llama-cli"),
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads <= 0:
        raise ValueError(f"--threads must be positive, got {args.threads}")

    ocr_text, ocr_sec = run_stage1_ocr(
        image=args.image,
        ocr_gguf=args.ocr_gguf,
        ocr_mmproj=args.ocr_mmproj,
        mtmd_bin=args.mtmd_bin,
        threads=args.threads,
    )

    if args.gemma_backend == "none":
        gandul_text, gandul_sec = "", 0.0
    elif args.gemma_backend == "hf":
        gandul_text, gandul_sec = run_stage2_hf(
            ocr_text=ocr_text,
            model_id=args.gemma_model,
            lora_dir=args.gemma_lora,
        )
    else:
        gandul_text, gandul_sec = run_stage2_gguf(
            ocr_text=ocr_text,
            gemma_gguf=Path(args.gemma_model),
            llama_cli_bin=args.llama_cli_bin,
            threads=args.threads,
        )

    result = PipelineResult(
        image=str(args.image),
        ocr_text=ocr_text,
        gandul_text=gandul_text,
        ocr_sec=round(ocr_sec, 4),
        gandul_sec=round(gandul_sec, 4),
    )

    print(f"[Stage 1 OCR | {result.ocr_sec:.2f}s]")
    print(result.ocr_text)
    if args.gemma_backend != "none":
        print(f"\n[Stage 2 Makna Gandul ({args.gemma_backend}) | {result.gandul_sec:.2f}s]")
        print(result.gandul_text)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"\nSaved JSON output to {args.out_json}")


if __name__ == "__main__":
    main()
