import torch
from torchvision import transforms
from PIL import Image
import argparse

CLASSES = ["complex", "healthy", "mildew", "rust", "scab", "spot"]


def predict(image_path, model_path="apple_model_full.pt"):
    device = torch.device("cpu")

    # load full model (exact object)
    model = torch.load(model_path, map_location=device, weights_only=False)

    model.to(device)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    img = Image.open(image_path).convert("RGB")
    img = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img)
        pred_idx = out.argmax(1).item()

    print("Predicted class:", CLASSES[pred_idx])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="apple_model_full.pt")
    args = parser.parse_args()

    predict(args.image, args.model)
