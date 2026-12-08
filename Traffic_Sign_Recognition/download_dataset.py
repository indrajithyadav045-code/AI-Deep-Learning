"""Download and extract the official GTSRB training images."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
ARCHIVE = "GTSRB_Final_Training_Images.zip"
ROOT = Path("data/GTSRB")
ZIP_PATH = ROOT / ARCHIVE


def download(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 1_000_000:
        print(f"Using existing archive: {destination}")
        return
    request = urllib.request.Request(url, headers={"User-Agent": "TrafficSignRecognitionStudentProject/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0"))
        received = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            received += len(chunk)
            if total:
                print(f"Downloaded {received / total:.0%}", end="\r")
    print(f"\nDownloaded: {destination}")


def main():
    download(BASE_URL + ARCHIVE, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        bad_file = archive.testzip()
        if bad_file:
            raise SystemExit(f"Archive integrity check failed at {bad_file}")
        archive.extractall(ROOT)

    candidates = [
        ROOT / "GTSRB" / "Final_Training" / "Images",
        ROOT / "Final_Training" / "Images",
        ROOT / "GTSRB" / "Final_Training" / "Images",
    ]
    dataset_dir = next((p for p in candidates if p.is_dir()), None)
    if dataset_dir is None:
        matches = list(ROOT.rglob("Final_Training/Images"))
        dataset_dir = matches[0] if matches else None
    if dataset_dir is None:
        raise SystemExit("Could not locate Final_Training/Images after extraction.")
    class_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    print(f"Dataset ready: {dataset_dir}")
    print(f"Class folders: {len(class_dirs)}")
    print("Next commands (run from this project folder):")
    print(f"python train.py --model cnn --data \"{dataset_dir}\" --epochs 8 --batch-size 8")
    print(f"python train.py --model resnet50 --data \"{dataset_dir}\" --epochs 5 --batch-size 4 --freeze-backbone")


if __name__ == "__main__":
    main()
