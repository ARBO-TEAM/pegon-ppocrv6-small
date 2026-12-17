from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_IMAGE_LONG_SIDE = 1280
HEALTH_TIMEOUT_SEC = 120.0
HTTP_TIMEOUT_SEC = 300.0
MIN_CLAUSE_CHARS = 18

DEFAULT_SERVER_BIN = Path("/root/ocr-pegon-work/llama.cpp/build_cuda/bin/llama-server")
FALLBACK_SERVER_BIN = Path("/root/ocr-pegon-work/llama.cpp/build/bin/llama-server")

MODE_MODEL_DEFAULTS: dict[str, tuple[Path, Path]] = {
    "arabic": (
        Path("paddleocr_vl_base_gguf/paddleocr_vl_1.8_q4_k_m.gguf"),
        Path("paddleocr_vl_base_gguf/paddleocr_vl_1.8_mmproj_f16.gguf"),
    ),
    "pegon": (
        Path("paddleocr_vl_pegon_gguf/paddleocr_vl_pegon_q4_k_m.gguf"),
        Path("paddleocr_vl_pegon_gguf/paddleocr_vl_pegon_mmproj_f16.gguf"),
    ),
}

GANDUL_SYSTEM_PROMPT = (
    "Sampeyan minangka kiai lan ahli nahwu-sharaf pesantren Jawa. "
    "Tugas sampeyan yaiku menehi makna gandul basa Jawa pesantren "
    "(nganggo tetenger i'rab klasik kayata utawi, iku, sapa, apa, ing, "
    "saking, ing dalem, kelawan, ing atase, keduwe/marang, hale, lamun, "
    "mangka, saktemene, kejaba) tumrap matan kitab kuning Arab ing format: "
    "<matan arab> : <makna gandul jawa pesantren>."
)

ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
ARABIC_BASE_CHAR_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A\u066E-\u06D3]")
ARABIC_DIACRITIC_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
PAGE_MARKER_RE = re.compile(r"^\s*[-=]{2,}.*?[-=]{2,}\s*$", re.MULTILINE)
SOFT_WRAP_RE = re.compile(r"(?<![،.؛۔:：؟!\n])\r?\n(?!\s*(?:$))")
CLAUSE_SPLIT_RE = re.compile(r"[\r\n،.؛۔]+")
CLAUSE_GANDUL_STRIP_RE = re.compile(r"[:：()\[\]{}﴿﴾«»*]+")
FOOTNOTE_ATTACHED_RE = re.compile(r"(?<=[\u0621-\u064A\u066E-\u06D3])[٠-٩0-9]+")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PipelineConfig:
    images: tuple[Path, ...]
    mode: str
    ocr_gguf: Path
    ocr_mmproj: Path
    gemma_gguf: Path
    server_bin: Path
    ocr_port: int
    gandul_port: int
    ngl: int
    ocr_ngl: int
    gandul_ngl: int
    ocr_device: str | None
    gandul_device: str | None
    no_mmproj_offload: bool
    ocr_slots: int
    gandul_slots: int
    max_ocr_tokens: int
    max_gandul_tokens: int
    max_clauses: int
    out_jsonl: Path
    out_md: Path


@dataclass(frozen=True)
class ServerSpec:
    name: str
    port: int
    cmd: tuple[str, ...]
    env: dict[str, str]


@dataclass(frozen=True)
class ClauseTranslation:
    clause: str
    gandul: str


@dataclass(frozen=True)
class ImageResult:
    image: str
    mode: str
    ocr_text: str
    clauses: list[str]
    translations: list[ClauseTranslation]
    gandul_text: str
    ocr_sec: float
    gandul_sec: float
    total_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BulkSummary:
    mode: str
    total_images: int
    startup_sec: float
    wall_sec: float
    avg_sec_per_image: float
    images_per_min: float


def build_env_with_lib_dir(binary_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_dir = str(binary_path.parent)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing}" if existing else lib_dir
    return env


def resolve_server_bin(requested: Path) -> Path:
    if requested.is_file():
        return requested
    if requested == DEFAULT_SERVER_BIN and FALLBACK_SERVER_BIN.is_file():
        return FALLBACK_SERVER_BIN
    raise FileNotFoundError(
        f"llama-server binary not found: {requested} "
        f"(fallback also checked: {FALLBACK_SERVER_BIN})"
    )


def discover_images(input_path: Path) -> tuple[Path, ...]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension '{input_path.suffix}' for {input_path}"
            )
        return (input_path,)
    if input_path.is_dir():
        found = sorted(
            (
                p
                for p in input_path.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda p: p.name.lower(),
        )
        if not found:
            raise ValueError(f"No supported images found in directory: {input_path}")
        return tuple(found)
    raise ValueError(f"Input path is neither a file nor a directory: {input_path}")


def build_config(args: argparse.Namespace) -> PipelineConfig:
    default_gguf, default_mmproj = MODE_MODEL_DEFAULTS[args.mode]
    ocr_gguf = args.ocr_gguf if args.ocr_gguf is not None else default_gguf
    ocr_mmproj = args.ocr_mmproj if args.ocr_mmproj is not None else default_mmproj
    server_bin = resolve_server_bin(args.server_bin)

    for label, path in (
        ("OCR GGUF", ocr_gguf),
        ("OCR mmproj", ocr_mmproj),
        ("Gemma GGUF", args.gemma_gguf),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    for name, port in (("--ocr-port", args.ocr_port), ("--gandul-port", args.gandul_port)):
        if not (1 <= port <= 65535):
            raise ValueError(f"{name} must be in 1..65535, got {port}")
    if args.ocr_port == args.gandul_port:
        raise ValueError(f"--ocr-port and --gandul-port must differ, both are {args.ocr_port}")

    ocr_ngl = args.ngl if args.ocr_ngl is None else args.ocr_ngl
    gandul_ngl = args.ngl if args.gandul_ngl is None else args.gandul_ngl
    if args.ngl < 0 or ocr_ngl < 0 or gandul_ngl < 0:
        raise ValueError(f"ngl values must be >= 0, got {args.ngl}/{ocr_ngl}/{gandul_ngl}")
    if args.ocr_slots <= 0:
        raise ValueError(f"--ocr-slots must be > 0, got {args.ocr_slots}")
    if args.gandul_slots <= 0:
        raise ValueError(f"--gandul-slots must be > 0, got {args.gandul_slots}")
    if args.max_ocr_tokens <= 0:
        raise ValueError(f"--max-ocr-tokens must be > 0, got {args.max_ocr_tokens}")
    if args.max_gandul_tokens <= 0:
        raise ValueError(f"--max-gandul-tokens must be > 0, got {args.max_gandul_tokens}")
    if args.max_clauses < 0:
        raise ValueError(f"--max-clauses must be >= 0, got {args.max_clauses}")

    images = discover_images(args.input)
    return PipelineConfig(
        images=images,
        mode=args.mode,
        ocr_gguf=ocr_gguf,
        ocr_mmproj=ocr_mmproj,
        gemma_gguf=args.gemma_gguf,
        server_bin=server_bin,
        ocr_port=args.ocr_port,
        gandul_port=args.gandul_port,
        ngl=args.ngl,
        ocr_ngl=ocr_ngl,
        gandul_ngl=gandul_ngl,
        ocr_device=args.ocr_device,
        gandul_device=args.gandul_device,
        no_mmproj_offload=args.no_mmproj_offload,
        ocr_slots=args.ocr_slots,
        gandul_slots=args.gandul_slots,
        max_ocr_tokens=args.max_ocr_tokens,
        max_gandul_tokens=args.max_gandul_tokens,
        max_clauses=args.max_clauses,
        out_jsonl=args.out_jsonl,
        out_md=args.out_md,
    )


def build_server_specs(config: PipelineConfig) -> tuple[ServerSpec, ServerSpec]:
    env = build_env_with_lib_dir(config.server_bin)
    ocr_cmd: list[str] = [
        str(config.server_bin),
        "-m",
        str(config.ocr_gguf),
        "--mmproj",
        str(config.ocr_mmproj),
        "--port",
        str(config.ocr_port),
        "--host",
        "127.0.0.1",
        "-ngl",
        str(config.ocr_ngl),
        "-c",
        "4096",
        "-np",
        str(config.ocr_slots),
        "--jinja",
        "--log-disable",
    ]
    if config.ocr_device:
        ocr_cmd.extend(["--device", config.ocr_device])
    if config.no_mmproj_offload:
        ocr_cmd.append("--no-mmproj-offload")
    ocr_spec = ServerSpec(name="ocr", port=config.ocr_port, cmd=tuple(ocr_cmd), env=env)

    gandul_cmd: list[str] = [
        str(config.server_bin),
        "-m",
        str(config.gemma_gguf),
        "--port",
        str(config.gandul_port),
        "--host",
        "127.0.0.1",
        "-ngl",
        str(config.gandul_ngl),
        "-c",
        "4096",
        "-np",
        str(config.gandul_slots),
        "--jinja",
        "--reasoning-budget",
        "0",
        "--log-disable",
    ]
    if config.gandul_device:
        gandul_cmd.extend(["--device", config.gandul_device])
    gandul_spec = ServerSpec(name="gandul", port=config.gandul_port, cmd=tuple(gandul_cmd), env=env)
    return ocr_spec, gandul_spec


def wait_for_health(
    spec: ServerSpec,
    proc: subprocess.Popen[str],
    timeout_sec: float = HEALTH_TIMEOUT_SEC,
) -> None:
    url = f"http://127.0.0.1:{spec.port}/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            stderr_out = proc.stderr.read().strip() if proc.stderr is not None else ""
            raise RuntimeError(
                f"{spec.name} llama-server exited early (code {exit_code}): {stderr_out}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise TimeoutError(
        f"{spec.name} llama-server on port {spec.port} did not become healthy within {timeout_sec:.0f}s"
    )


def terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def encode_image_data_url(image_path: Path, max_long_side: int = MAX_IMAGE_LONG_SIDE) -> str:
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
        width, height = img.size
        longest = max(width, height)
        if longest > max_long_side:
            scale = max_long_side / float(longest)
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def post_chat_completion(port: int, payload: dict[str, Any]) -> str:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code} from llama-server on port {port}: {err_body}"
        ) from exc

    data = json.loads(raw)
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "").strip()


def is_noisy_arabic_clause(text: str) -> bool:
    """Reject broken calligraphy/ornament OCR fragments (e.g. trailing tatweel or isolated single letters)."""
    if re.search(r"(?:^|\s)\S*ـ(?:\s|$)", text):
        return True
    tokens = text.split()
    if not tokens:
        return True
    multi_letter_tokens = sum(
        1 for tok in tokens if len(ARABIC_BASE_CHAR_RE.findall(ARABIC_DIACRITIC_RE.sub("", tok))) >= 2
    )
    if multi_letter_tokens < 2:
        return True
    single_noise = sum(
        1 for tok in tokens if len(ARABIC_BASE_CHAR_RE.findall(ARABIC_DIACRITIC_RE.sub("", tok))) <= 1
    )
    return len(tokens) <= 5 and (single_noise / len(tokens)) >= 0.4


def split_arabic_clauses(ocr_text: str, max_clauses: int) -> list[str]:
    normalized = PAGE_MARKER_RE.sub("\n", ocr_text)
    normalized = SOFT_WRAP_RE.sub(" ", normalized)
    raw_parts = CLAUSE_SPLIT_RE.split(normalized)
    cleaned: list[str] = []
    for part in raw_parts:
        sanitized = CLAUSE_GANDUL_STRIP_RE.sub(" ", part)
        sanitized = FOOTNOTE_ATTACHED_RE.sub("", sanitized)
        text = WHITESPACE_RE.sub(" ", sanitized).strip(" \t-–—•·|/;,.،؛۔*\"'")
        if not text:
            continue
        arabic_count = len(ARABIC_SCRIPT_RE.findall(text))
        if arabic_count < 2 or is_noisy_arabic_clause(text):
            continue
        cleaned.append(text)

    merged: list[str] = []
    carry = ""
    for fragment in cleaned:
        if carry:
            fragment = f"{carry} {fragment}"
            carry = ""
        if len(fragment) < MIN_CLAUSE_CHARS:
            if merged:
                merged[-1] = f"{merged[-1]} {fragment}"
            else:
                carry = fragment
        else:
            merged.append(fragment)

    if carry:
        if merged:
            merged[-1] = f"{merged[-1]} {carry}"
        elif len(ARABIC_SCRIPT_RE.findall(carry)) >= 2:
            merged.append(carry)

    if max_clauses > 0:
        return merged[:max_clauses]
    return merged


def run_ocr_request(image_path: Path, ocr_port: int, max_ocr_tokens: int) -> tuple[str, float]:
    t0 = time.perf_counter()
    data_url = encode_image_data_url(image_path)
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "OCR:"},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": max_ocr_tokens,
    }
    text = post_chat_completion(ocr_port, payload)
    elapsed = time.perf_counter() - t0
    return text, elapsed


def run_gandul_request(
    clause: str,
    gandul_port: int,
    max_gandul_tokens: int,
) -> tuple[ClauseTranslation, float]:
    user_prompt = f"Wenehana makna gandul basa Jawa pesantren kanggo matan iki:\n{clause}"
    payload = {
        "messages": [
            {"role": "system", "content": GANDUL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "repeat_penalty": 1.12,
        "max_tokens": max_gandul_tokens,
    }
    gandul = post_chat_completion(gandul_port, payload)
    return ClauseTranslation(clause=clause, gandul=gandul), time.perf_counter()


def run_bulk_pipeline(config: PipelineConfig) -> tuple[list[ImageResult], BulkSummary]:
    ocr_spec, gandul_spec = build_server_specs(config)
    procs: list[subprocess.Popen[str]] = []

    t_startup = time.perf_counter()
    try:
        for spec in (ocr_spec, gandul_spec):
            proc = subprocess.Popen(
                list(spec.cmd),
                env=spec.env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            procs.append(proc)

        for spec, proc in zip((ocr_spec, gandul_spec), procs):
            wait_for_health(spec, proc)
        startup_sec = time.perf_counter() - t_startup
        print(f"Servers ready in {startup_sec:.2f}s (ocr:{config.ocr_port}, gandul:{config.gandul_port})")

        t_bulk = time.perf_counter()
        pending_stage2: list[
            tuple[int, Path, str, float, list[str], float, list[Future[tuple[ClauseTranslation, float]]]]
        ] = []

        with (
            ThreadPoolExecutor(max_workers=config.ocr_slots) as ocr_pool,
            ThreadPoolExecutor(max_workers=config.gandul_slots) as gandul_pool,
        ):
            ocr_future_map: dict[Future[tuple[str, float]], tuple[int, Path]] = {
                ocr_pool.submit(
                    run_ocr_request,
                    image_path,
                    config.ocr_port,
                    config.max_ocr_tokens,
                ): (idx, image_path)
                for idx, image_path in enumerate(config.images)
            }

            for ocr_future in as_completed(ocr_future_map):
                idx, image_path = ocr_future_map[ocr_future]
                ocr_text, ocr_sec = ocr_future.result()
                clauses = split_arabic_clauses(ocr_text, config.max_clauses)
                t_gandul_start = time.perf_counter()
                clause_futures = [
                    gandul_pool.submit(
                        run_gandul_request,
                        clause,
                        config.gandul_port,
                        config.max_gandul_tokens,
                    )
                    for clause in clauses
                ]
                pending_stage2.append(
                    (idx, image_path, ocr_text, ocr_sec, clauses, t_gandul_start, clause_futures)
                )

            results_by_index: dict[int, ImageResult] = {}
            for (
                idx,
                image_path,
                ocr_text,
                ocr_sec,
                clauses,
                t_gandul_start,
                clause_futures,
            ) in pending_stage2:
                translations: list[ClauseTranslation] = []
                last_finish = t_gandul_start
                for fut in clause_futures:
                    translation, finished_at = fut.result()
                    translations.append(translation)
                    if finished_at > last_finish:
                        last_finish = finished_at

                gandul_sec = max(0.0, last_finish - t_gandul_start) if clause_futures else 0.0
                total_sec = ocr_sec + gandul_sec
                gandul_text = "\n".join(t.gandul for t in translations if t.gandul)
                result = ImageResult(
                    image=str(image_path),
                    mode=config.mode,
                    ocr_text=ocr_text,
                    clauses=clauses,
                    translations=translations,
                    gandul_text=gandul_text,
                    ocr_sec=round(ocr_sec, 4),
                    gandul_sec=round(gandul_sec, 4),
                    total_sec=round(total_sec, 4),
                )
                results_by_index[idx] = result
                print(
                    f"[{idx + 1}/{len(config.images)}] {image_path.name} | "
                    f"clauses={len(clauses)} | ocr={result.ocr_sec:.2f}s | "
                    f"gandul={result.gandul_sec:.2f}s | total={result.total_sec:.2f}s"
                )

        wall_sec = time.perf_counter() - t_bulk
        ordered_results = [results_by_index[i] for i in range(len(config.images))]
        count = len(ordered_results)
        avg_sec = wall_sec / count if count else 0.0
        images_per_min = (count / wall_sec) * 60.0 if wall_sec > 0 else 0.0
        summary = BulkSummary(
            mode=config.mode,
            total_images=count,
            startup_sec=round(startup_sec, 4),
            wall_sec=round(wall_sec, 4),
            avg_sec_per_image=round(avg_sec, 4),
            images_per_min=round(images_per_min, 2),
        )
        return ordered_results, summary
    finally:
        for proc in procs:
            terminate_process(proc)


def write_jsonl(results: list[ImageResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item.to_dict(), ensure_ascii=False) for item in results]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")


def write_markdown(results: list[ImageResult], summary: BulkSummary, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Bulk Kitab OCR -> Pesantren Makna Gandul Report",
        "",
        f"- Mode: `{summary.mode}`",
        f"- Images: `{summary.total_images}`",
        f"- Server startup: `{summary.startup_sec:.2f}s`",
        f"- Bulk wall time: `{summary.wall_sec:.2f}s`",
        f"- Average per image: `{summary.avg_sec_per_image:.2f}s`",
        f"- Throughput: `{summary.images_per_min:.2f} images/min`",
        "",
    ]

    for idx, item in enumerate(results, start=1):
        lines.extend(
            [
                f"## {idx}. `{Path(item.image).name}`",
                "",
                f"- Path: `{item.image}`",
                f"- Timing: OCR `{item.ocr_sec:.2f}s`, Gandul `{item.gandul_sec:.2f}s`, Total `{item.total_sec:.2f}s`",
                f"- Clauses: `{len(item.clauses)}`",
                "",
                "### OCR",
                "",
                "```text",
                item.ocr_text,
                "```",
                "",
                "### Makna Gandul",
                "",
            ]
        )
        if item.translations:
            for tr in item.translations:
                lines.append(f"- {tr.gandul}")
        else:
            lines.append("- _(no Arabic/Pegon clauses detected)_")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fast 2-stage bulk Kitab OCR (PaddleOCR-VL GGUF) -> "
            "Pesantren Makna Gandul (Gemma 4 GGUF) pipeline via persistent llama-server daemons."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Single image file or directory of .jpg/.jpeg/.png/.webp images.",
    )
    parser.add_argument(
        "--mode",
        choices=["arabic", "pegon"],
        default="arabic",
        help="OCR model preset: 'arabic' (base PaddleOCR-VL 1.8) or 'pegon' (fine-tuned Pegon).",
    )
    parser.add_argument(
        "--ocr-gguf",
        type=Path,
        default=None,
        help="Optional override path for Stage 1 OCR GGUF model.",
    )
    parser.add_argument(
        "--ocr-mmproj",
        type=Path,
        default=None,
        help="Optional override path for Stage 1 OCR mmproj GGUF.",
    )
    parser.add_argument(
        "--gemma-gguf",
        type=Path,
        default=Path("gemma4_gandul_gguf/gemma4_e2b_gandul_q4_k_m.gguf"),
        help="Path to Stage 2 Gemma 4 Makna Gandul GGUF model.",
    )
    parser.add_argument(
        "--server-bin",
        type=Path,
        default=DEFAULT_SERVER_BIN,
        help=f"Path to llama-server binary (falls back to {FALLBACK_SERVER_BIN}).",
    )
    parser.add_argument("--ocr-port", type=int, default=8081, help="HTTP port for OCR llama-server.")
    parser.add_argument(
        "--gandul-port",
        type=int,
        default=8082,
        help="HTTP port for Gandul llama-server.",
    )
    parser.add_argument(
        "--ngl",
        type=int,
        default=99,
        help="Default GPU offload layers for both servers (set 0 for CPU-only).",
    )
    parser.add_argument("--ocr-ngl", type=int, default=None, help="Override GPU layers for OCR server.")
    parser.add_argument("--gandul-ngl", type=int, default=None, help="Override GPU layers for Gandul server.")
    parser.add_argument("--ocr-device", type=str, default=None, help="llama-server --device for OCR (e.g. none, Vulkan1).")
    parser.add_argument("--gandul-device", type=str, default=None, help="llama-server --device for Gandul (e.g. Vulkan1).")
    parser.add_argument("--no-mmproj-offload", action="store_true", help="Keep OCR mmproj vision encoder on CPU.")
    parser.add_argument("--ocr-slots", type=int, default=2, help="Concurrent slots for OCR server.")
    parser.add_argument(
        "--gandul-slots",
        type=int,
        default=4,
        help="Concurrent slots for Gandul server.",
    )
    parser.add_argument(
        "--max-ocr-tokens",
        type=int,
        default=512,
        help="Max tokens generated per OCR image.",
    )
    parser.add_argument(
        "--max-gandul-tokens",
        type=int,
        default=180,
        help="Max tokens generated per Makna Gandul clause.",
    )
    parser.add_argument(
        "--max-clauses",
        type=int,
        default=12,
        help="Max clauses per page to translate (0 = unlimited).",
    )
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=Path("output_bulk/results.jsonl"),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("output_bulk/results.md"),
        help="Output Markdown report path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_config(args)
    results, summary = run_bulk_pipeline(config)
    write_jsonl(results, config.out_jsonl)
    write_markdown(results, summary, config.out_md)
    print(
        f"Done: {summary.total_images} images in {summary.wall_sec:.2f}s "
        f"({summary.avg_sec_per_image:.2f}s/img, {summary.images_per_min:.2f} img/min) | "
        f"startup={summary.startup_sec:.2f}s"
    )
    print(f"JSONL: {config.out_jsonl}")
    print(f"Markdown: {config.out_md}")


if __name__ == "__main__":
    main()
