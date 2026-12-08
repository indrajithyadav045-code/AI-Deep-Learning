"""Predict the traffic-sign class for a single image."""
import argparse

import torch
from PIL import Image
from torchvision import transforms

from models import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "resnet50"], required=True)
    parser.add_argument("--weights", required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--image", required=True, help="Path to input traffic-sign image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_model(args.model, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    image_transform = transforms.Compose([
        transforms.Resize((checkpoint.get("image_size", 224), checkpoint.get("image_size", 224))),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image = Image.open(args.image).convert("RGB")
    tensor = image_transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        confidence, predicted_index = probabilities.max(dim=0)

    print(f"Predicted class: {class_names[predicted_index.item()]}")
    print(f"Confidence: {confidence.item():.2%}")


if __name__ == "__main__":
    main()
