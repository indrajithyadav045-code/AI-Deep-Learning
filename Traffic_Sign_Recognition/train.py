"""Train CNN or ResNet50 on class-folder-organized GTSRB images."""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models import build_model


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "resnet50"], default="cnn")
    parser.add_argument("--data", default="data/GTSRB/Train", help="ImageFolder class directory")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="For ResNet50, train only the replacement classifier")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not 0 < args.val_size < 1:
        parser.error("--val-size must be between 0 and 1")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = 224

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    root = Path(args.data)
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}")

    indexed_dataset = datasets.ImageFolder(root, transform=None)
    if len(indexed_dataset) == 0:
        raise SystemExit("No images found. Check the ImageFolder class-directory structure.")

    targets = np.array(indexed_dataset.targets)
    indices = np.arange(len(targets))
    train_indices, val_indices = train_test_split(
        indices, test_size=args.val_size, random_state=args.seed, stratify=targets
    )

    train_dataset = datasets.ImageFolder(root, transform=train_transform)
    val_dataset = datasets.ImageFolder(root, transform=eval_transform)
    train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=args.batch_size,
                              shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=args.batch_size,
                            shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    class_names = indexed_dataset.classes
    model = build_model(args.model, len(class_names), pretrained=(args.model == "resnet50"))

    if args.model == "resnet50" and args.freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)

    output_dir = Path("checkpoints") / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = 0.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    print(f"Device: {device} | Classes: {len(class_names)} | Train: {len(train_indices)} | Val: {len(val_indices)}")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, optimizer, device, False)
        scheduler.step(val_accuracy)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_accuracy, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_accuracy, 5),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f}, acc {val_accuracy:.2%}"
        )

        if val_accuracy >= best_accuracy:
            best_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())
            torch.save({
                "model_name": args.model,
                "num_classes": len(class_names),
                "class_names": class_names,
                "image_size": image_size,
                "state_dict": best_state,
                "best_val_accuracy": best_accuracy,
            }, output_dir / "best.pt")

    with (output_dir / "class_names.json").open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    print(f"Best validation accuracy: {best_accuracy:.2%}")
    print(f"Best checkpoint saved to: {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
