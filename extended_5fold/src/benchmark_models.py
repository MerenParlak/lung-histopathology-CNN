"""Shared CNN architectures, feature extractors, Grad-CAM target layer helpers,
and vectorized GPU tensor augmentation utilities for the 5-fold LC25000 benchmark.
"""

import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PAPER_DIR = PROJECT_ROOT / "extended_5fold"
PAPER_RESULTS_DIR = PAPER_DIR / "results"
PAPER_FIGURES_DIR = PAPER_DIR / "figures"

IMG_SIZE = 224
CLASSES = {"lung_n": 0, "lung_aca": 1, "lung_scc": 2}
CLASS_SHORT = ["Normal", "Adeno", "Squamous"]
CLASS_FULL = [
    "Normal Lung (lung_n)",
    "Adenocarcinoma (lung_aca)",
    "Squamous Cell Carcinoma (lung_scc)",
]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42, benchmark_cudnn: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = not benchmark_cudnn
        torch.backends.cudnn.benchmark = benchmark_cudnn


class CustomHistologyCNN(nn.Module):
    """Lightweight 4-block CNN trained from scratch (0.39M parameters)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(arch: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    if arch == "Custom_CNN":
        return CustomHistologyCNN(num_classes)
    if arch == "DenseNet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if arch == "ResNet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def extract_penultimate_features(model: nn.Module, arch: str, x: torch.Tensor) -> torch.Tensor:
    """Returns pooled penultimate feature embeddings (256-D, 1024-D, or 2048-D)."""
    if arch == "Custom_CNN":
        return torch.flatten(model.features(x), 1)
    if arch == "DenseNet121":
        fmap = model.features(x)
        pooled = F.adaptive_avg_pool2d(F.relu(fmap, inplace=False), (1, 1))
        return torch.flatten(pooled, 1)
    if arch == "ResNet50":
        h = model.conv1(x)
        h = model.bn1(h)
        h = model.relu(h)
        h = model.maxpool(h)
        h = model.layer1(h)
        h = model.layer2(h)
        h = model.layer3(h)
        h = model.layer4(h)
        h = model.avgpool(h)
        return torch.flatten(h, 1)
    raise ValueError(f"Unsupported architecture: {arch}")


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch == "Custom_CNN":
        relus = [m for m in model.features.modules() if isinstance(m, nn.ReLU)]
        relus[-1].inplace = False
        return relus[-1]
    if arch == "DenseNet121":
        return model.features.norm5
    if arch == "ResNet50":
        return model.layer4[-1]
    raise ValueError(f"Unsupported architecture: {arch}")


class GPUBatchTransform:
    """Per-sample independent dihedral augmentation (flips + 90-deg rotations) and ImageNet normalization on GPU."""

    def __init__(self, device: torch.device):
        self.device = device
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def __call__(self, batch_uint8: torch.Tensor, train: bool = False) -> torch.Tensor:
        x = batch_uint8.to(self.device, non_blocking=True).float().div_(255.0)
        if train:
            b = x.shape[0]
            h_mask = torch.rand(b, device=self.device) < 0.5
            if h_mask.any():
                x[h_mask] = torch.flip(x[h_mask], dims=[3])

            v_mask = torch.rand(b, device=self.device) < 0.5
            if v_mask.any():
                x[v_mask] = torch.flip(x[v_mask], dims=[2])

            rot_k = torch.randint(0, 4, (b,), device=self.device)
            for k in (1, 2, 3):
                r_mask = rot_k == k
                if r_mask.any():
                    x[r_mask] = torch.rot90(x[r_mask], k=k, dims=(2, 3))

        return x.sub_(self.mean).div_(self.std)
