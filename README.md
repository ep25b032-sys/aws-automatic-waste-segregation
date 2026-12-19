# AWS: Automatic Waste Segregation

Mixed waste is hard to recycle, and sorting it by hand is slow. AWS classifies a photo of a piece of waste into one of six categories, so that it can be routed to the right bin automatically.

**Classes:** cardboard · glass · metal · paper · plastic · trash

## The champion model

A compact CNN, trained in PyTorch and exported to ONNX (`model/`).

| | |
|---|---|
| Input | 224 × 224 RGB image, ImageNet mean/std normalisation |
| Feature extractor | 4 blocks of 3×3 conv → ReLU → 2×2 max-pool (32 → 64 → 128 → 256 channels) |
| Attention | Squeeze-and-excitation block that reweights the 256 channels |
| Classifier | Global average pool → FC 256 → 64 → ReLU → FC 64 → 6 |
| Size | 413k parameters, 1.7 MB |
| Speed | About 10–16 ms per image on a 2-core CPU with ONNX Runtime |

That size is small enough to run on edge hardware next to the camera instead of sending images to a server.

## Run it

```
pip install -r requirements.txt
python predict.py my_photo.jpg
```

Keep `aws_champion_model.onnx` and `aws_champion_model.onnx.data` together in `model/`: the `.data` file holds the weights.

Example output:

```
my_photo.jpg: glass (94%, 11.2 ms)
    glass       94.0%
    plastic      3.1%
    ...
```

## Earlier experiment: fusing two models

Before the champion model, we tried late fusion ([Kaggle notebook](https://www.kaggle.com/code/sheyamrna25b068/aws-predict)). The 5-class outputs of a pretrained model and a custom CNN, both run as ONNX, were concatenated and fed to a small fusion head (10 → 256 → 5).

Results on the 4,638-image AWS dataset:

| Class | Accuracy |
|---|---|
| Cardboard | 99.0% |
| Glass | 97.0% |
| Plastic | 87.5% |
| Metal | 79.6% |
| Paper | 57.7% |
| **Overall** | **82.1%** |

Paper was the weak class: 519 of 1,283 paper images were labelled cardboard. This makes sense, because the two often have similar colour and texture.

Colab notebook: [Google Colab](https://colab.research.google.com/drive/1eLMfMlMM26tjOK01VOU3mPsjMWQBbBKv?usp=sharing)

## Repo layout

```
model/aws_champion_model.onnx        network graph
model/aws_champion_model.onnx.data   weights
predict.py                           classify one or more images
requirements.txt
```

## Team

Saishree Taluri, Sheyam R
