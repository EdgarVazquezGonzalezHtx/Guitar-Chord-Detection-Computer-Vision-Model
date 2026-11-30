# Guitar-Chord-Detection-Computer-Vision-Model
Classifies static guitar photos into 11 chords and returns a confidence score.
A webcam script tracks the hands with MediaPipe and predicts the chord live.

## Current baseline

The supplied YOLO export uses a pretrained ResNet-18 with a frozen backbone.
Training fits the 11 class head using cross-entropy and saves the checkpoint
with the highest validation macro F1. All splits and prediction use the same
224×224 ResNet-18 preprocessing. Evaluation reports test accuracy and
macro and per class precision, recall, and F1. Prediction returns the top
chord and its softmax score.

The `--unfreeze` option fine tunes the whole neural network instead of only the
11 class head. Use it with a small learning rate like `--lr 1e-4` which is the default.

| Model | Test accuracy (188 images) |
|---|---|
| Frozen backbone | 0.915 |
| Fine tuned | 0.989 |
| Fine tuned + Hugging Face data | 1.000 |

Fretboard localization and correctness feedback are future work. The confidence
is not calibrated and does not establish correct finger placement.

## Dataset

Data set was downloaded from https://universe.roboflow.com/zhenyuandaxian/detection-model-for-guitar-chord/dataset/6.

Optional extra data: https://huggingface.co/datasets/dduka/guitar-chords. Only the
9 chords it shares with the Roboflow set are used.

## Setup

Requires Python 3.11+.

### With uv (recommended)

```sh
uv sync --extra camera --extra data
uv run python -m unittest discover -s tests -v
uv run python src\guitar_chords\camera.py
```

Put `uv run` in front of the commands below; no activation is needed. uv installs
the exact versions in `uv.lock` and the CUDA build of PyTorch.

### With pip

```sh
python3 -m venv .venv
. .venv/bin/activate # Windows: .venv\Scripts\activate
python -m pip install -e ".[camera,data]"
python -m unittest discover -s tests -v
```

On Windows with an NVIDIA GPU, run this first so PyTorch can use the GPU:
`python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132`

## Camera

```sh
python src/guitar_chords/camera.py
```

The first run downloads: 
MediaPipe's hand model and if `artifacts/merged_ft.pt` is missing, 
the trained model from the
[v1.0 release](https://github.com/EdgarVazquezGonzalezHtx/Guitar-Chord-Detection-Computer-Vision-Model/releases/tag/v1.0) so no training is needed. The chord is predicted from a crop around the fretting hand.
Press Esc to quit. Use `--hand Right` if your fretting hand isn't detected and `--pad`
to change the margin around it(default is 0.07).

## Dataset and commands

Download the Roboflow dataset in **YOLOv8** format. This script unzips it into
`data/raw` in the layout training expects and checks it (it should report 188 test
images). Replace the path with your zip's location:

```sh
python data/new_dataset/prepare_roboflow.py path/to/downloaded.zip
```

Run from the repository root after adding images:

```sh
guitar-chords train --data data/raw --epochs 10
guitar-chords evaluate --checkpoint artifacts/model.pt
guitar-chords predict --checkpoint artifacts/model.pt --image path/to/image.jpg
```

To train the fine tuned model:

```sh
guitar-chords train --data data/raw --epochs 65 --lr 1e-4 --unfreeze --checkpoint artifacts/raw_ft.pt
guitar-chords evaluate --checkpoint artifacts/raw_ft.pt
```

To add the Hugging Face data and train on both datasets:

```sh
python data/new_dataset/huggingface_to_yolo.py dduka/guitar-chords --out data/extra1
python data/new_dataset/mergehf_with_orig.py --base data/raw --add data/extra1 --out data/merged --keep-base-test
guitar-chords train --data data/merged --epochs 65 --lr 1e-4 --unfreeze --checkpoint artifacts/merged_ft.pt
guitar-chords evaluate --checkpoint artifacts/merged_ft.pt
```

`--keep-base-test` keeps the Roboflow test set unchanged, so scores stay comparable.
Fine tuned runs usually peak within 20 to 40 epochs.

Training selects CUDA when available and otherwise uses CPU. The first training
run downloads the pretrained backbone weights. Checkpoints and raw
data stay out of Git. Keep the original dataset paths available for test evaluation.

Code lives in `src/guitar_chords/`; dataset scripts live in `data/new_dataset/`;
dependency-free split and metric tests live in `tests/`. `notebooks/` is reserved
for exploratory analysis.
