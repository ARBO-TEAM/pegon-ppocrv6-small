import subprocess
import sys
from pathlib import Path

import paddle
import paddle.nn.functional as F


def _compat_linear(x, weight, bias=None, name=None):
    out = paddle.matmul(x, weight)
    if bias is not None:
        out = paddle.add(out, bias)
    return out


def main() -> None:
    F.linear = _compat_linear
    paddle.nn.functional.linear = _compat_linear

    config = sys.argv[1] if len(sys.argv) > 1 else "pretrain_models/arabic_v6/PP-OCRv6_small_rec_pegon.yml"
    checkpoint = sys.argv[2] if len(sys.argv) > 2 else "output/pegon_ppocrv6_small_rec/best_accuracy"
    save_onnx = sys.argv[3] if len(sys.argv) > 3 else "pegon_ppocrv6_small_rec.onnx"
    infer_dir = "inference/pegon_ppocrv6_small_rec"

    sys.argv = [
        "tools/export_model.py",
        "-c", config,
        "-o",
        f"Global.pretrained_model={checkpoint}",
        "Global.character_dict_path=train_data/pegon_v6_dict.txt",
        f"Global.save_inference_dir={infer_dir}",
    ]
    import tools.export_model as export_model

    export_model.main()

    model_file = "inference.json" if (Path(infer_dir) / "inference.json").is_file() else "inference.pdmodel"
    subprocess.run(
        [
            "paddle2onnx",
            "--model_dir", infer_dir,
            "--model_filename", model_file,
            "--params_filename", "inference.pdiparams",
            "--save_file", save_onnx,
            "--opset_version", "14",
            "--enable_auto_update_opset", "True",
            "--enable_onnx_checker", "True",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
