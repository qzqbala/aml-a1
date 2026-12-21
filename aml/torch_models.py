"""PyTorch model for B3 (shared by training and analysis scripts)."""
import torch
import torch.nn as nn

GTSRB_CLASSES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80", "Speed limit 100",
    "Speed limit 120", "No passing", "No passing >3.5t", "Right-of-way at intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles >3.5t prohibited",
    "No entry", "General caution", "Dangerous curve left", "Dangerous curve right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all limits", "Turn right ahead", "Turn left ahead", "Ahead only",
    "Go straight or right", "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing", "End of no passing >3.5t",
]


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class Net(nn.Module):
    """3 VGG-style blocks (w, 2w, 4w channels) -> FC256 -> 43."""

    def __init__(self, w=32, p=0.3):
        super().__init__()
        self.features = nn.Sequential(block(3, w), block(w, 2 * w), block(2 * w, 4 * w))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(4 * w * 16, 256),
                                  nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(p),
                                  nn.Linear(256, 43))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def predict_logits(model, X, dev, bs=1024):
    model.eval()
    return torch.cat([model(X[i:i + bs].to(dev)).cpu() for i in range(0, len(X), bs)])
