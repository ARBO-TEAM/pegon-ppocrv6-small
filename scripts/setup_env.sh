#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

WORK_DIR="/root/ocr-pegon-work"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== 1. APT deps ==="
apt-get update -qq
apt-get install -y -qq libraqm-dev libfribidi-dev libharfbuzz-dev python3-venv python3-dev curl libgl1 libglib2.0-0 libgomp1 git

echo "=== 2. Clone PaddleOCR ==="
if [ ! -d PaddleOCR ]; then
  git clone --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git
fi

echo "=== 3. Create venv & install uv ==="
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip uv

echo "=== 4. Install paddlepaddle-gpu cu129 for RTX 5060 Ti sm_120 ==="
uv pip install --python .venv/bin/python paddlepaddle-gpu --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ || \
uv pip install --python .venv/bin/python --prerelease=allow paddlepaddle-gpu --index-url https://www.paddlepaddle.org.cn/packages/nightly/cu129/

echo "=== 5. Install PaddleOCR requirements + extra deps ==="
uv pip install --python .venv/bin/python -r PaddleOCR/requirements.txt
uv pip install --python .venv/bin/python huggingface_hub datasets pillow numpy paddle2onnx onnxruntime

echo "=== 6. Download 3 Pegon Naskh fonts ==="
mkdir -p "$WORK_DIR/PaddleOCR/fonts"
curl -fsSL -o "$WORK_DIR/PaddleOCR/fonts/Amiri-Regular.ttf" \
  "https://github.com/google/fonts/raw/main/ofl/amiri/Amiri-Regular.ttf"
curl -fsSL -o "$WORK_DIR/PaddleOCR/fonts/NotoNaskhArabic-Regular.ttf" \
  "https://github.com/notofonts/arabic/raw/main/fonts/NotoNaskhArabic/hinted/ttf/NotoNaskhArabic-Regular.ttf" || \
curl -fsSL -o "$WORK_DIR/PaddleOCR/fonts/NotoNaskhArabic-Regular.ttf" \
  "https://github.com/google/fonts/raw/main/ofl/notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf"
curl -fsSL -o "$WORK_DIR/PaddleOCR/fonts/ScheherazadeNew-Regular.ttf" \
  "https://github.com/google/fonts/raw/main/ofl/scheherazadenew/ScheherazadeNew-Regular.ttf"

echo "=== 7. Verify Gate 1 + GPU + HF repo files ==="
python -c "from PIL import features; assert features.check('raqm'), 'RAQM missing'; print('RAQM OK')"
ls -lh "$WORK_DIR/PaddleOCR/fonts/"
python -c "import paddle; print('Paddle:', paddle.__version__, 'CUDA:', paddle.is_compiled_with_cuda()); paddle.utils.run_check()"
python -c "from huggingface_hub import list_repo_files; print(list_repo_files('medyas/arabic_PP-OCRv6_small_rec'))"
