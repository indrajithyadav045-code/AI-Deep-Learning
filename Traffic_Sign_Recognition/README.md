# Traffic Sign Recognition Using Deep Learning

A reproducible traffic-sign image-classification project comparing a custom **CNN** trained from scratch with **ResNet50** using transfer learning on the German Traffic Sign Recognition Benchmark (GTSRB).

## Models and workflow

- **CNN:** convolution, batch normalization, ReLU, max pooling, global average pooling, and dense classification layers.
- **ResNet50:** ImageNet-pretrained residual network with a replacement classification head.
- **Preprocessing:** resize to 224×224, ImageNet normalization, and light training augmentation.
- **Evaluation:** stratified train/validation split; reports loss and accuracy per epoch and saves the best validation checkpoint.
- **Prediction:** classify a single traffic-sign image and display the predicted class ID and confidence.

## 1. Dataset

This project uses the official GTSRB training images. The benchmark contains 43 traffic-sign classes.

Dataset information: https://benchmark.ini.rub.de/gtsrb_dataset.html  
Archive: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html

## 2. Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

For GPU training, install the PyTorch build matching your CUDA version from https://pytorch.org/get-started/locally/

## 3. Download and prepare the data

The helper downloads the official training archive, verifies its MD5 checksum, extracts it, and converts the original track/CSV organization into class folders used by the training script.

```bash
python prepare_data.py
```

The prepared structure will be `data/GTSRB/Train/0` through `data/GTSRB/Train/42`. The dataset is not committed to Git because it is large.

## 4. Train the models

Train the custom CNN:

```bash
python train.py --model cnn --data data/GTSRB/Train --epochs 10 --batch-size 16
```

Train ResNet50:

```bash
python train.py --model resnet50 --data data/GTSRB/Train --epochs 5 --batch-size 8 --freeze-backbone
```

For better performance, use a CUDA-enabled GPU and increase epochs after confirming the pipeline works. CPU training, especially ResNet50, can take a long time.

Checkpoints and training history are saved under `checkpoints/<model>/`. The best validation checkpoint is saved as `best.pt`.

## 5. Predict an image

```bash
python predict.py --model cnn --weights checkpoints/cnn/best.pt --image path/to/sign.png
python predict.py --model resnet50 --weights checkpoints/resnet50/best.pt --image path/to/sign.png
```

## 6. Results

Record the actual validation accuracy and loss printed by each training run. Do not report expected accuracy as measured results.

| Model | Validation accuracy | Epochs | Notes |
|---|---:|---:|---|
| Custom CNN | To be measured | To be recorded | Train from scratch |
| ResNet50 | To be measured | To be recorded | Transfer learning |

## Limitations

This is an educational image-classification project. It predicts a class for a cropped traffic-sign image; it does not locate signs in a full road scene and is not a safety-certified driving system.
