import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

from models import (
    CLASS_FULL,
    CLASS_SHORT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    RESULTS_DIR,
    build_model,
    resolve_project_path,
)


class GradCAM:
    """Architecture-agnostic Grad-CAM using forward and tensor-level backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
        ]

    def _save_activation(self, _module, _inp, output: torch.Tensor):
        # Store an unaliased post-ReLU copy so downstream in-place ops (e.g. DenseNet F.relu) cannot mutate hooks
        self.activations = torch.relu(output.detach()).clone()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor):
        self.gradients = grad.detach().clone()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __call__(self, img_tensor: torch.Tensor, target_class: int | None = None):
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(probs.argmax(dim=1).item())
        conf = float(probs[0, pred_idx].item()) * 100.0

        cls_to_explain = pred_idx if target_class is None else target_class
        logits[0, cls_to_explain].backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients[0].mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * self.activations[0]).sum(dim=0)).cpu().numpy()
        if cam.max() > 0:
            cam /= cam.max()

        cam_img = Image.fromarray(np.uint8(cam * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return np.asarray(cam_img, dtype=np.float32) / 255.0, pred_idx, conf


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Selects the final post-normalization spatial feature layer without fragile index slicing."""
    if arch == "Custom_CNN":
        relu_layers = [m for m in model.features.modules() if isinstance(m, nn.ReLU)]
        target_relu = relu_layers[-1]
        target_relu.inplace = False
        return target_relu
    if arch == "DenseNet121":
        return model.features.norm5
    raise ValueError(f"Unsupported architecture: {arch}")


def load_leakfree_model(arch: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    model = build_model(arch, num_classes=3, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return model


def plot_class_comparison(
    test_df: pd.DataFrame,
    custom_cam: GradCAM,
    dense_cam: GradCAM,
    tf: transforms.Compose,
    device: torch.device,
    sample_idx: int,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 12))
    for cls_idx in range(3):
        cls_rows = test_df[test_df["label"] == cls_idx]
        idx = min(sample_idx, len(cls_rows) - 1)
        sample_path = resolve_project_path(cls_rows.iloc[idx]["filepath"])
        orig_img = Image.open(sample_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        inp = tf(orig_img).unsqueeze(0).to(device)

        axes[cls_idx, 0].imshow(orig_img)
        axes[cls_idx, 0].set_title(f"Ground Truth:\n{CLASS_FULL[cls_idx]}", fontsize=10, fontweight="bold")
        axes[cls_idx, 0].axis("off")

        for col_idx, (arch_label, cam_fn) in enumerate([
            ("Custom CNN", custom_cam),
            ("DenseNet121", dense_cam),
        ], start=1):
            cam, pred_idx, conf = cam_fn(inp)
            axes[cls_idx, col_idx].imshow(orig_img)
            axes[cls_idx, col_idx].imshow(cam, cmap="jet", alpha=0.45)
            axes[cls_idx, col_idx].set_title(
                f"{arch_label} (Leak-Free)\nPred: {CLASS_SHORT[pred_idx]} ({conf:.1f}%)",
                fontsize=10,
            )
            axes[cls_idx, col_idx].axis("off")

    plt.suptitle("Grad-CAM Saliency Comparison Across Leak-Free Models (Test Set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved Grad-CAM comparison figure to {out_path}")


def select_diverse_mistakes(
    all_mistakes: list[tuple[str, str, int, int]],
    max_cases: int,
) -> list[tuple[str, str, int, int]]:
    """Selects misclassified samples from distinct slide groups while covering diverse error pairs."""
    selected: list[tuple[str, str, int, int]] = []
    seen_groups: set[str] = set()
    seen_pairs: set[tuple[int, int]] = set()
    seen_paths: set[str] = set()

    # Pass 1: prioritize distinct (true_class, pred_class) pairs from unique slide groups
    for item in all_mistakes:
        path_str, group_id, true_idx, pred_idx = item
        if group_id not in seen_groups and (true_idx, pred_idx) not in seen_pairs:
            selected.append(item)
            seen_groups.add(group_id)
            seen_pairs.add((true_idx, pred_idx))
            seen_paths.add(path_str)
            if len(selected) >= max_cases:
                return selected

    # Pass 2: fill remaining slots from any other unique slide groups
    for item in all_mistakes:
        path_str, group_id, _, _ = item
        if group_id not in seen_groups and path_str not in seen_paths:
            selected.append(item)
            seen_groups.add(group_id)
            seen_paths.add(path_str)
            if len(selected) >= max_cases:
                return selected

    # Pass 3: fallback if total unique misclassified slide groups < max_cases
    for item in all_mistakes:
        path_str = item[0]
        if path_str not in seen_paths:
            selected.append(item)
            seen_paths.add(path_str)
            if len(selected) >= max_cases:
                return selected

    return selected


def plot_misclassified_cases(
    test_df: pd.DataFrame,
    dense_model: nn.Module,
    dense_cam: GradCAM,
    tf: transforms.Compose,
    device: torch.device,
    out_path: Path,
    max_cases: int = 3,
    batch_size: int = 64,
) -> None:
    """Visualizes DenseNet121 misclassifications across distinct slide groups and error modes."""
    all_mistakes: list[tuple[str, str, int, int]] = []
    records = test_df.to_dict("records")

    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch_rows = records[start : start + batch_size]
            batch_tensors = [
                tf(Image.open(resolve_project_path(r["filepath"])).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
                for r in batch_rows
            ]
            inp_batch = torch.stack(batch_tensors).to(device)
            preds = dense_model(inp_batch).argmax(dim=1).cpu().tolist()

            for row, pred_idx in zip(batch_rows, preds):
                true_idx = int(row["label"])
                if pred_idx != true_idx:
                    group_id = str(row.get("slide_group_id", row["filepath"]))
                    all_mistakes.append((row["filepath"], group_id, true_idx, int(pred_idx)))

    mistakes = select_diverse_mistakes(all_mistakes, max_cases=max_cases)
    if not mistakes:
        print("No DenseNet121 misclassifications found on test set; skipping error Grad-CAM plot.")
        return

    fig, axes = plt.subplots(len(mistakes), 3, figsize=(12.6, 4.0 * len(mistakes)))
    if len(mistakes) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (path_str, group_id, true_idx, pred_idx) in enumerate(mistakes):
        orig_img = Image.open(resolve_project_path(path_str)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        inp = tf(orig_img).unsqueeze(0).to(device)

        cam_pred, _, conf = dense_cam(inp, target_class=pred_idx)
        cam_true, _, _ = dense_cam(inp, target_class=true_idx)

        axes[row_idx, 0].imshow(orig_img)
        axes[row_idx, 0].set_title(
            f"Misclassified Sample ({group_id})\nTrue: {CLASS_SHORT[true_idx]} | Pred: {CLASS_SHORT[pred_idx]} ({conf:.1f}%)",
            fontsize=10,
            fontweight="bold",
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(orig_img)
        axes[row_idx, 1].imshow(cam_pred, cmap="jet", alpha=0.45)
        axes[row_idx, 1].set_title(f"Grad-CAM for Predicted:\n{CLASS_SHORT[pred_idx]}", fontsize=10)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(orig_img)
        axes[row_idx, 2].imshow(cam_true, cmap="jet", alpha=0.45)
        axes[row_idx, 2].set_title(f"Grad-CAM for True Class:\n{CLASS_SHORT[true_idx]}", fontsize=10)
        axes[row_idx, 2].axis("off")

    plt.suptitle("DenseNet121 Misclassification Saliency Analysis (Test Set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved misclassification Grad-CAM figure to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM saliency maps for leak-free models.")
    parser.add_argument("--csv", type=Path, default=RESULTS_DIR / "data_splits.csv", help="Path to split CSV.")
    parser.add_argument("--sample-idx", type=int, default=10, help="Per-class test sample index.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="Directory for output figures.")
    parser.add_argument("--skip-errors", action="store_true", help="Skip generating misclassification figure.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.csv)
    test_df = df[df["leakfree_split"] == "test"]

    custom_model = load_leakfree_model("Custom_CNN", RESULTS_DIR / "custom_cnn_leakfree_best.pth", device)
    dense_model = load_leakfree_model("DenseNet121", RESULTS_DIR / "densenet121_leakfree_best.pth", device)

    custom_cam = GradCAM(custom_model, get_target_layer(custom_model, "Custom_CNN"))
    dense_cam = GradCAM(dense_model, get_target_layer(dense_model, "DenseNet121"))

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    try:
        plot_class_comparison(
            test_df=test_df,
            custom_cam=custom_cam,
            dense_cam=dense_cam,
            tf=tf,
            device=device,
            sample_idx=args.sample_idx,
            out_path=args.output_dir / "gradcam_comparison_en.png",
        )
        if not args.skip_errors:
            plot_misclassified_cases(
                test_df=test_df,
                dense_model=dense_model,
                dense_cam=dense_cam,
                tf=tf,
                device=device,
                out_path=args.output_dir / "gradcam_errors_en.png",
            )
    finally:
        custom_cam.remove()
        dense_cam.remove()


if __name__ == "__main__":
    main()
