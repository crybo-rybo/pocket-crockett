#!/usr/bin/env python3
"""Export a trained checkpoint to dual-output ONNX (logits + features) for Jetson TensorRT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.datasets.folder_dataset import normalization_stats
from training.evaluate import load_calibration, load_model_from_run


class OnnxExportWrapper(nn.Module):
    """Emits both classification logits and penultimate features in one forward pass."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self.model, "forward_with_features"):
            return self.model.forward_with_features(x)  # type: ignore[attr-defined]
        features = self.model.features(x)  # type: ignore[attr-defined]
        logits = self.model(x)
        return logits, features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    device = torch.device("cpu")
    model, label_map, config = load_model_from_run(args.run_dir, device)
    data_cfg = config.get("data", {})
    image_size = int(data_cfg.get("image_size", 224))
    normalization = str(data_cfg.get("normalization", "imagenet"))
    mean, std = normalization_stats(normalization)
    output_path = args.output or (args.run_dir / "model.onnx")

    export_model: nn.Module = OnnxExportWrapper(model) if hasattr(model, "features") else model
    export_model.eval()

    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        sample_out = export_model(dummy)

    if isinstance(sample_out, tuple):
        output_names = ["logits", "features"]
        dynamic_axes = {
            "image": {0: "batch"},
            "logits": {0: "batch"},
            "features": {0: "batch"},
        }
        feature_dim = int(sample_out[1].shape[-1])
    else:
        output_names = ["logits"]
        dynamic_axes = {"image": {0: "batch"}, "logits": {0: "batch"}}
        feature_dim = None

    torch.onnx.export(
        export_model,
        dummy,
        output_path,
        input_names=["image"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
    )

    calibration = load_calibration(args.run_dir)
    ood_meta: dict = {}
    ood_json = args.run_dir / "ood.json"
    if ood_json.exists():
        ood_data = json.loads(ood_json.read_text(encoding="utf-8"))
        ood_meta = {
            "method": ood_data.get("method"),
            "threshold": ood_data.get("threshold"),
            "validation_status": ood_data.get("validation_status"),
            "stats_npz": "ood_stats.npz" if (args.run_dir / "ood_stats.npz").exists() else None,
        }

    meta = {
        "onnx_path": str(output_path),
        "onnx_filename": output_path.name,
        "opset": args.opset,
        "outputs": output_names,
        "num_classes": int(label_map["num_classes"]),
        "feature_dim": feature_dim,
        "image_size": image_size,
        "normalization": normalization,
        "mean": list(mean),
        "std": list(std),
        "temperature": calibration["temperature"],
        "confidence_floor": calibration["confidence_floor"],
        "ood": ood_meta,
        "run_dir": str(args.run_dir),
    }
    (args.run_dir / "export_onnx.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
