@echo off
setlocal
echo Traffic Sign Recognition - low-memory training launcher
echo Make sure download_dataset.py has completed first.
if not exist "data\GTSRB" (
  echo Dataset folder not found. Run: python download_dataset.py
  pause
  exit /b 1
)
python train.py --model cnn --data "data\GTSRB\GTSRB\Final_Training\Images" --epochs 8 --batch-size 8
if errorlevel 1 (
  echo CNN training failed. Check the error above.
  pause
  exit /b 1
)
python train.py --model resnet50 --data "data\GTSRB\GTSRB\Final_Training\Images" --epochs 5 --batch-size 4 --freeze-backbone
pause
