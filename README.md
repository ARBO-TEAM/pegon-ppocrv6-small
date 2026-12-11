# Pegon PP-OCRv6 Small

Lightweight single-line OCR recognition model for Javanese and Indonesian Pegon script, fine-tuned from [`medyas/arabic_PP-OCRv6_small_rec`](https://huggingface.co/medyas/arabic_PP-OCRv6_small_rec) (PPLCNetV4 + LightSVTR) and exported to a 12 MB ONNX model for CPU and edge inference.

- **Model Weights & ONNX:** [arbo-team/pegon-ppocrv6-small](https://huggingface.co/arbo-team/pegon-ppocrv6-small)
- **Output Contract:** Single-line cropped Pegon image -> Unicode Pegon text (not Latin transliteration)

![Synthetic Kitab-Style Pegon Samples](sample_preview.png)

## Canonical Pegon Unicode Standard

Every Pegon letter maps to one canonical Unicode codepoint with no duplicate variants:

| Sound | Character | Codepoint |
| :--- | :---: | :--- |
| Ca | چ | `U+0686` |
| Nga | ڠ | `U+06A0` |
| Pa | ڤ | `U+06A4` |
| Ga | ڬ | `U+06AC` |
| Nya | ڽ | `U+06BD` |
| Pepet / Madda | ٓ | `U+0653` |

RTL Arabic/Pegon shaping during synthetic data generation uses Pillow with `libraqm` (`ImageFont.Layout.RAQM`, `direction="rtl"`) and Naskh fonts (`Amiri`, `Noto Naskh Arabic`, `Scheherazade New`).

## Measured Performance

Fine-tuned on an NVIDIA GeForce RTX 5060 Ti 16 GB (Blackwell `sm_120`, PaddlePaddle 3.3.1 CUDA 12.9, AMP `bfloat16`, batch size 64, input `[3, 48, 480]`):

| Stage | Dataset | Epochs | Val Exact-Line Acc | Val Norm Edit Dist | ONNX Smoke Test Char Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Stage 1 | 50k lines (3-8 words) | 25 | 32.72% | 0.8591 | 78.82% |
| Stage 2 Refinement | 50k lines (2-5 words, <=38 chars) | 15 | 66.88% | 0.9660 | **98.15%** |

Exported ONNX artifact: `pegon_ppocrv6_small_rec.onnx` (12 MB, opset 14, 480 constant-folded nodes, verified with `onnxruntime`).

## Quickstart (ONNX Runtime Inference)

Download `pegon_ppocrv6_small_rec.onnx` and `pegon_v6_dict.txt` from [arbo-team/pegon-ppocrv6-small](https://huggingface.co/arbo-team/pegon-ppocrv6-small), then run:

```bash
pip install onnxruntime pillow numpy
python scripts/03_smoke_test.py \
  --onnx pegon_ppocrv6_small_rec.onnx \
  --dict pegon_v6_dict.txt \
  --val-list train_data/val_list.txt
```

## Reproduction Pipeline

1. **Environment & Fonts (Ubuntu / WSL2):**
   ```bash
   bash scripts/setup_env.sh
   ```
2. **Base Model Download & Weight Surgery:**
   ```bash
   python scripts/01_prepare_model.py
   ```
3. **Synthetic Kitab-Style Dataset Generation:**
   ```bash
   python scripts/02_generate_dataset.py --count 50000 --min-words 2 --max-words 5 --max-chars 38
   ```
4. **Fine-Tuning on RTX 5060 Ti 16 GB:**
   ```bash
   python tools/train.py -c configs/PP-OCRv6_small_rec_pegon.yml
   ```
5. **ONNX Export (Paddle 3.3 `linear_v2` compatible):**
   ```bash
   python scripts/04_export_onnx.py
   ```

## Repository Structure

- `configs/PP-OCRv6_small_rec_pegon.yml` — PaddleOCR training and evaluation configuration for RTX 5060 Ti 16 GB.
- `scripts/setup_env.sh` — WSL2/Linux setup for `libraqm`, PaddlePaddle GPU `cu129`, PaddleOCR, and Naskh fonts.
- `scripts/01_prepare_model.py` — Downloads base weights, builds `pegon_v6_dict.txt`, and performs CTCHead weight surgery.
- `scripts/02_generate_dataset.py` — Streams Javanese Wikipedia and renders kitab-style RTL Pegon line images with `libraqm`.
- `scripts/03_smoke_test.py` — ONNX Runtime preprocessing, CTC greedy decoding, and accuracy check.
- `scripts/04_export_onnx.py` — Exports Paddle Inference and opset-14 ONNX graph with `matmul + add` compatibility for Paddle 3.3.
- `pegon_v6_dict.txt` — 747-character dictionary.
- `docs/plan.md` — Execution plan and guardrails.

## License

Apache-2.0. See [LICENSE](LICENSE).
