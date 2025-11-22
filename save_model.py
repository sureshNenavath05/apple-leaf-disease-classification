import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 6  # complex, healthy, mildew, rust, scab, spot


def create_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(1280, NUM_CLASSES)
    return model


state = torch.load("apple_mobilenet_cpu.pth", map_location="cpu")
model = create_model()
model.load_state_dict(state)

torch.save(model, "apple_model_full.pt")
print("✔ apple_model_full.pt saved")
