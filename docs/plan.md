# Execution Plan: Pegon PP-OCRv6 Small (Arabic Base -> Pegon ONNX)

## Objective
Fine-tune `medyas/arabic_PP-OCRv6_small_rec` (PPLCNetV4 + LightSVTR) to recognize **Javanese/Indonesian Pegon script (Unicode Pegon output)** and export the final model to **ONNX** (~7–8 MB) for lightweight CPU/edge/mobile inference.

## Strict Guardrails (DO NOT VIOLATE)
1. **Input/Output Contract:** Input is a single-line cropped Pegon image; output is **Unicode Pegon text** (NOT Latin transliteration).
2. **Do NOT use `kucingcoder/smart-pegon-text-image-text` for training `rec`:** Its labels are Latin and its images are multi-line/full pages.
3. **Single Unicode Standard per Character:** Never include duplicate Unicode variants for the same Pegon letter. Use strictly:
   - Ca: `\u0686` (`چ`)
   - Nga: `\u06A0` (`ڠ`)
   - Pa: `\u06A4` (`ڤ`)
   - Ga: `\u06AC` (`ڬ`) — do NOT add `\u08B4`, `\u0762`, or `\u06AF`
   - Nya: `\u06BD` (`ڽ`) — do NOT add `\u06D1`
   - Pepet/Madda: `\u0653` (`ٓ`)
4. **Arabic Shaping:** Never use `arabic-reshaper`. Always use Pillow with `libraqm` (`ImageFont.Layout.RAQM` + `direction="rtl"`) so Pegon ligatures render accurately.

---

## Phase 1: Environment & Fonts Setup
1. Install OS dependencies for HarfBuzz/FriBidi:
   ```bash
   sudo apt-get update && sudo apt-get install -y libraqm-dev libfribidi-dev libharfbuzz-dev
   ```
2. Clone PaddleOCR and install Python dependencies:
   ```bash
   git clone [https://github.com/PaddlePaddle/PaddleOCR.git](https://github.com/PaddlePaddle/PaddleOCR.git)
   cd PaddleOCR
   pip install -r requirements.txt
   pip install huggingface_hub datasets pillow numpy paddle2onnx onnxruntime
   ```
3. Download 3 Naskh fonts with full Pegon Unicode support into `./fonts`:
   - `Amiri-Regular.ttf`
   - `NotoNaskhArabic-Regular.ttf`
   - `ScheherazadeNew-Regular.ttf`

**Verification Gate 1:**
Run `python3 -c "from PIL import features; assert features.check('raqm'), 'RAQM missing'"` and confirm `./fonts` contains 3 `.ttf` files.

---

## Phase 2: Base Model Download, Clean Dict & Weight Surgery
Create and run `01_prepare_model.py` inside `PaddleOCR/`:
1. Download `arabic_PP-OCRv6_small_rec.pdparams`, `PP-OCRv6_small_rec.yml`, and `ppocrv5_arabic_dict.txt` from `medyas/arabic_PP-OCRv6_small_rec` into `pretrain_models/arabic_v6/`.
2. Append the 6 Pegon characters (`\u0686`, `\u06A0`, `\u06A4`, `\u06AC`, `\u06BD`, `\u0653`) to the end of `ppocrv5_arabic_dict.txt` (skip if already present) and save to `train_data/pegon_v6_dict.txt`.
3. Perform **Weight Surgery** on `arabic_PP-OCRv6_small_rec.pdparams`:
   - Locate CTCHead FC weight/bias tensors whose last dimension matches `old_dict_len + 1` or `old_dict_len + 2`.
   - Expand the last dimension by `added_chars`, preserving existing Arabic class weights at the front and the space token at the last index; initialize new Pegon class weights with `N(0, 0.01)` and biases with `0`.
   - Save the modified checkpoint to `pretrain_models/arabic_v6/pegon_init.pdparams`.

**Verification Gate 2:**
Confirm `train_data/pegon_v6_dict.txt` and `pretrain_models/arabic_v6/pegon_init.pdparams` exist, and log the exact expanded tensor shapes.

---

## Phase 3: Synthetic Kitab-Style Dataset Generation (50,000 Lines)
Create and run `02_generate_dataset.py` inside `PaddleOCR/`:
1. Stream Javanese text from Hugging Face (`wikimedia/wikipedia`, config `20231101.jv`, `streaming=True`).
2. Split into 3–8 word line chunks and convert Latin -> Unicode Pegon using digraphs (`ng->ڠ`, `ny->ڽ`, `sy->ش`, `kh->خ`, `dz->ذ`, `ts->ث`, `dh->ض`, `th->ط`) and standard Pegon monographs (`c->چ`, `g->ڬ`, `p->ڤ`, etc.), prefixing vowel-initial words (`i/u/o/e`) with `ا`.
3. Render each line with `ImageFont.Layout.RAQM` + `direction="rtl"`, random font from `./fonts`, font size 28–44.
4. Apply kitab-style augmentations: warm/yellowed paper background (65% prob) or white (35%), dark ink, slight rotation (`-1.5°` to `+1.5°`), optional light Gaussian blur (`0.3–0.9`), and mild Gaussian noise.
5. Save 50,000 images to `train_data/images/` and split 95% / 5% into `train_data/train_list.txt` and `train_data/val_list.txt` using PaddleOCR tab-separated format (`images/synth_000000.jpg\t<pegon_text>`).

**Verification Gate 3:**
Confirm `train_list.txt` has ~47,500 lines, `val_list.txt` has ~2,500 lines, and inspect 3 sample images to verify RTL rendering and connected Pegon glyphs (no broken/disconnected boxes).

---

## Phase 4: Fine-Tuning PP-OCRv6 Small
Run training using CLI overrides (adjust `batch_size_per_card` to `64` if VRAM < 12 GB):
```bash
python3 tools/train.py \
  -c pretrain_models/arabic_v6/PP-OCRv6_small_rec.yml \
  -o Global.pretrained_model=pretrain_models/arabic_v6/pegon_init \
     Global.character_dict_path=train_data/pegon_v6_dict.txt \
     Global.save_model_dir=output/pegon_ppocrv6_small_rec \
     Global.epoch_num=25 \
     Optimizer.lr.learning_rate=0.0005 \
     Train.dataset.data_dir=train_data/ \
     Train.dataset.label_file_list=['train_data/train_list.txt'] \
     Train.loader.batch_size_per_card=128 \
     Eval.dataset.data_dir=train_data/ \
     Eval.dataset.label_file_list=['train_data/val_list.txt']
```

**Verification Gate 4:**
Monitor training logs for decreasing CTC loss and rising validation accuracy. Confirm `output/pegon_ppocrv6_small_rec/best_accuracy.pdparams` is saved.

---

## Phase 5: Export to Inference & ONNX + Smoke Test
1. Export Paddle Inference model:
   ```bash
   python3 tools/export_model.py \
     -c pretrain_models/arabic_v6/PP-OCRv6_small_rec.yml \
     -o Global.pretrained_model=output/pegon_ppocrv6_small_rec/best_accuracy \
        Global.character_dict_path=train_data/pegon_v6_dict.txt \
        Global.save_inference_dir=inference/pegon_ppocrv6_small_rec
   ```
2. Convert to ONNX (check whether `export_model.py` produced `inference.json` or `inference.pdmodel` and use the matching filename):
   ```bash
   paddle2onnx \
     --model_dir inference/pegon_ppocrv6_small_rec \
     --model_filename inference.json \
     --params_filename inference.pdiparams \
     --save_file pegon_ppocrv6_small_rec.onnx \
     --opset_version 14 \
     --enable_onnx_checker True
   ```
3. **Final Verification Gate (Smoke Test):**
   Load `pegon_ppocrv6_small_rec.onnx` with `onnxruntime.InferenceSession`, run inference on 5 images from `train_data/val_list.txt`, decode CTC output with `train_data/pegon_v6_dict.txt`, and print `ground_truth` vs `prediction` to confirm Pegon characters (`چ`, `ڠ`, `ڤ`, `ڬ`, `ڽ`) are predicted correctly.
