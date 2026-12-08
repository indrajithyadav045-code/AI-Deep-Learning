"""Download GTSRB and convert its track-based archive into ImageFolder layout."""
import argparse
import csv
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE_URL = (
    "https://sid.erda.dk/public/archives/"
    "daaeac0d7ce1152aea9b61d9f1e19370/GTSRB-Training_fixed.zip"
)
ARCHIVE_MD5 = "513f3c79a4c5141765e10e952eaa2478"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data", help="where to store dataset")
    parser.add_argument("--force", action="store_true", help="rebuild prepared class folders")
    args = parser.parse_args()

    root = Path(args.root)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "GTSRB-Training_fixed.zip"

    if not archive.exists():
        print("Downloading official GTSRB training archive (~188 MB)...")
        urllib.request.urlretrieve(ARCHIVE_URL, archive)

    actual_md5 = md5(archive)
    if actual_md5 != ARCHIVE_MD5:
        raise SystemExit(
            f"Dataset checksum mismatch: expected {ARCHIVE_MD5}, got {actual_md5}. "
            "Delete the ZIP and download it again."
        )

    extracted = raw_dir / "GTSRB"
    if not extracted.exists():
        print("Extracting dataset...")
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(raw_dir)

    csv_files = list(raw_dir.rglob("GT-*.csv"))
    if not csv_files:
        raise SystemExit("Could not find GT-*.csv annotation files in extracted archive.")

    destination = root / "GTSRB" / "Train"
    if destination.exists() and args.force:
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    copied = 0
    for annotation in csv_files:
        with annotation.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, delimiter=";")
            for row in reader:
                filename = row.get("Filename")
                class_id = row.get("ClassId")
                if not filename or class_id is None:
                    continue
                source = annotation.parent / filename
                if not source.is_file():
                    continue
                class_dir = destination / str(int(class_id))
                class_dir.mkdir(parents=True, exist_ok=True)
                target = class_dir / f"{annotation.parent.name}_{source.name}"
                if not target.exists():
                    shutil.copy2(source, target)
                    copied += 1

    classes = sorted(p.name for p in destination.iterdir() if p.is_dir())
    images = sum(1 for p in destination.rglob("*") if p.is_file())
    print(f"Prepared {images} images across {len(classes)} classes in: {destination}")
    if len(classes) != 43 or images == 0:
        raise SystemExit("Dataset preparation looks incomplete; check the extracted archive layout.")
    print("Dataset is ready. Run train.py with --data data/GTSRB/Train")


if __name__ == "__main__":
    main()
