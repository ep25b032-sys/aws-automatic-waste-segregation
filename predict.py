"""Classify a photo of waste with the AWS champion model (ONNX).

Usage:
    python predict.py path/to/image.jpg [more images ...]

Keep model/aws_champion_model.onnx and model/aws_champion_model.onnx.data
in the same folder: the .data file holds the weights.
"""
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_PATH = Path(__file__).parent / "model" / "aws_champion_model.onnx"

# Output order of the 6 classes.
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Same preprocessing as training: 224x224 RGB, ImageNet mean/std.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(path):
    img = Image.open(path).convert("RGB").resize((224, 224))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None]          # (1, 3, 224, 224)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def main(paths):
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for p in paths:
        x = preprocess(p)
        t0 = time.perf_counter()
        logits = session.run(None, {input_name: x})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        probs = softmax(logits)
        best = int(probs.argmax())
        print(f"{p}: {CLASS_NAMES[best]} ({probs[best]:.0%}, {ms:.1f} ms)")
        for name, prob in sorted(zip(CLASS_NAMES, probs), key=lambda t: -t[1]):
            print(f"    {name:<10} {prob:6.1%}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
