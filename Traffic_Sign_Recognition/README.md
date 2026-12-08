# Traffic Sign Recognition Using Deep Learning

A two-model image-classification project for recognizing German Traffic Sign Recognition Benchmark (GTSRB) classes using:

1. **Custom CNN** — a convolutional neural network trained from scratch.
2. **ResNet50** — ImageNet-pretrained ResNet50 with transfer learning and a traffic-sign classification head.

The project includes training, validation, model checkpointing, and single-image prediction. Dataset files and trained weights are intentionally excluded from Git.

## 1. Dataset

This implementation expects the GTSRB training images in class-wise folders, compatible with PyTorch `ImageFolder`:

```text
data/
└── GTSRB/
    └── Train/
        ├── 0/
        │   ├── *.ppm
        ├── 1/
        └── .../
```

Download the GTSRB training set from the official benchmark website: https://benchmark.ini.rub.de/gtsrb_dataset.html

After downloading and extracting, arrange the training images into the structure above. Each class folder name must be its numeric class ID. The training script creates a stratified train/validation split from this folder.

## 2. Environment setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

For GPU training, install the PyTorch build suitable for your CUDA version using the official selector: https://pytorch.org/get-started/locally/

## 3. Train

Train the custom CNN:

```bash
python train.py --model cnn --data data/GTSRB/Train --epochs 15 --batch-size 64
```

Train ResNet50 using transfer learning:

```bash
python train.py --model resnet50 --data data/GTSRB/Train --epochs 10 --batch-size 32
```

Add `--freeze-backbone` to train only the ResNet50 classification head initially:

```bash
python train.py --model resnet50 --data data/GTSRB/Train --epochs 8 --freeze-backbone
```

Checkpoints and class names are saved under `checkpoints/<model>/`. The best validation-accuracy checkpoint is saved as `best.pt`.

## 4. Predict a traffic sign

```bash
python predict.py --model cnn --weights checkpoints/cnn/best.pt --image path/to/sign.png
```

For ResNet50:

```bash
python predict.py --model resnet50 --weights checkpoints/resnet50/best.pt --image path/to/sign.png
```

The prediction script prints the predicted class ID and confidence score.

## 5. Project structure

```text
Traffic_Sign_Recognition/
├── train.py
├── predict.py
├── models.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Algorithms

- **CNN:** convolution and pooling layers learn visual features such as edges, shapes, symbols, and colors. Fully connected layers classify the extracted features.
- **ResNet50:** a 50-layer residual network uses skip connections to support deeper feature learning. ImageNet weights are used as a starting point, and the final classification layer is replaced for the traffic-sign classes.
- **Transfer learning:** ResNet50 is fine-tuned on the traffic-sign dataset.
- **Evaluation:** validation loss and accuracy are reported after each epoch.

## 7. Notes

- The number of classes is inferred from the class subfolders; no hard-coded class count is assumed.
- The training split is stratified to preserve class proportions.
- This repository provides implementation code, not a claim of a measured accuracy. Train with the dataset and report your actual validation/test metrics in your internship submission.
- This is an educational image-classification demo, not a safety-certified road system.
