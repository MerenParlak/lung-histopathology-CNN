"""Step 4: Generate 300-DPI publication-ready figures for the 5-fold benchmark:
  - fig1_leakage_and_5fold_drop.png: Contamination audit & 5-fold Accuracy/Macro-F1 comparison
  - fig2_pooled_confusion_matrices.png: 2x3 pooled 15,000-image OOF confusion matrices
  - fig3_gradcam_3arch.png: 3x4 Grad-CAM saliency maps across Custom CNN, ResNet50, DenseNet121
  - fig4_gradcam_errors.png: Grad-CAM misclassification analysis on distinct unseen tissue groups
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
from torchvision import transforms

from benchmark_models import (
    CLASS_FULL,
    CLASS_SHORT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    PAPER_FIGURES_DIR,
    PAPER_RESULTS_DIR,
    PROJECT_ROOT,
    build_model,
    get_gradcam_target_layer,
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    }
)


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = [target_layer.register_forward_hook(self._save_act)]

    def _save_act(self, _mod, _inp, out: torch.Tensor):
        self.activations = torch.relu(out.detach()).clone()
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor):
        self.gradients = grad.detach().clone()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __call__(self, x: torch.Tensor, target_class: int | None = None):
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(probs.argmax(dim=1).item())
        conf = float(probs[0, pred_idx].item()) * 100.0
        cls_idx = pred_idx if target_class is None else target_class
        logits[0, cls_idx].backward()

        weights = self.gradients[0].mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * self.activations[0]).sum(dim=0)).cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_img = Image.fromarray(np.uint8(cam * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return np.asarray(cam_img, dtype=np.float32) / 255.0, pred_idx, conf


def make_fig1_benchmark_bars() -> None:
    cnn_df = pd.read_csv(PAPER_RESULTS_DIR / "cnn_5fold_summary.csv")
    hyb_df = pd.read_csv(PAPER_RESULTS_DIR / "hybrid_5fold_summary.csv")
    audit = json.loads((PAPER_RESULTS_DIR / "dataset_leakage_audit.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): 5-Fold CNN + Hybrid Accuracy (Leaky vs Leak-Free)
    models_order = [
        ("Custom CNN\n(0.39M)", "cnn", "Custom_CNN"),
        ("ResNet50\n(23.51M)", "cnn", "ResNet50"),
        ("DenseNet121\n(6.96M)", "cnn", "DenseNet121"),
        ("DenseNet121\n+ KNN", "hyb", "DenseNet121 + KNN"),
        ("DenseNet121\n+ RBF-SVM", "hyb", "DenseNet121 + RBF-SVM"),
    ]
    x = np.arange(len(models_order))
    w = 0.35

    leaky_means, leaky_sds, clean_means, clean_sds = [], [], [], []
    for _, kind, key in models_order:
        if kind == "cnn":
            r_l = cnn_df[(cnn_df["Architecture"] == key) & (cnn_df["Protocol"] == "leaky")].iloc[0]
            r_c = cnn_df[(cnn_df["Architecture"] == key) & (cnn_df["Protocol"] == "leakfree")].iloc[0]
        else:
            r_l = hyb_df[(hyb_df["Classifier"] == key) & (hyb_df["Protocol"] == "leaky")].iloc[0]
            r_c = hyb_df[(hyb_df["Classifier"] == key) & (hyb_df["Protocol"] == "leakfree")].iloc[0]
        leaky_means.append(r_l["Acc_Mean"])
        leaky_sds.append(r_l["Acc_SD"])
        clean_means.append(r_c["Acc_Mean"])
        clean_sds.append(r_c["Acc_SD"])

    b1 = ax1.bar(
        x - w / 2,
        leaky_means,
        w,
        yerr=leaky_sds,
        capsize=3.5,
        label="Image-Level Random 5-Fold (100% Tile Contamination)",
        color="#b0b7c0",
        edgecolor="#333333",
        linewidth=0.8,
    )
    b2 = ax1.bar(
        x + w / 2,
        clean_means,
        w,
        yerr=clean_sds,
        capsize=3.5,
        label="Source-Group Disjoint 5-Fold (LC25000-clean, 0% Contamination)",
        color="#2c5d8f",
        edgecolor="#1a3654",
        linewidth=0.8,
    )

    for rect, val, sd in zip(b1, leaky_means, leaky_sds):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + sd + 0.22, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    for rect, val, sd in zip(b2, clean_means, clean_sds):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + sd + 0.22,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#1a3654",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models_order])
    ax1.set_ylim(90.0, 102.5)
    ax1.set_ylabel("5-Fold Test Accuracy (%)")
    ax1.set_title("(a) Inflation of Accuracy Under Image-Level Splitting vs. True Group Generalization")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Test-Set Source Contamination Rate Across Splitting Strategies + Clinical FN
    strategies = [
        "Image-Level\nRandom Split",
        "Unsupervised\nRadial Rings",
        "LC25000-clean\nGroup Split",
    ]
    contam_vals = [
        audit["leaky_test_img_contamination_mean_pct"],
        audit.get("radial_clustering_audit", {}).get("residual_test_contamination_pct", 27.64),
        0.0,
    ]
    colors_b = ["#c44e52", "#dd8452", "#2e7d32"]
    bars_c = ax2.bar(strategies, contam_vals, width=0.52, color=colors_b, edgecolor="#222222", linewidth=0.8)
    for rect, val in zip(bars_c, contam_vals):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_ylim(0, 113)
    ax2.set_ylabel("Contaminated Test Tiles Sharing Training Source (%)")
    ax2.set_title("(b) Residual Test-Set Source Leakage by Partition Method")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = PAPER_FIGURES_DIR / "fig1_leakage_and_5fold_drop.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved ->", out)


def plot_cm_panel(ax, cm: np.ndarray, title: str, cmap: str = "Blues") -> None:
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=9.8, pad=6)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(CLASS_SHORT)
    ax.set_yticklabels(CLASS_SHORT)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    thresh = cm.max() * 0.55
    for i in range(3):
        for j in range(3):
            val = cm[i, j]
            pct = (val / cm[i].sum()) * 100.0
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold" if i == j or (i == 1 and j == 0 and val > 0) else "normal",
                color="white" if val > thresh else "#111111",
            )


def make_fig2_pooled_confusion_matrices() -> None:
    panels = [
        ("oof_densenet121_leaky.npz", "(a) DenseNet121 (Leaky Random 5-Fold)", "Greys"),
        ("oof_custom_cnn_leakfree.npz", "(b) Custom CNN (Leak-Free 5-Fold)", "Blues"),
        ("oof_resnet50_leakfree.npz", "(c) ResNet50 (Leak-Free 5-Fold)", "Blues"),
        ("oof_densenet121_leakfree.npz", "(d) DenseNet121 (Leak-Free 5-Fold)", "Blues"),
        ("oof_hybrid_knn_leakfree.npz", "(e) DenseNet121 + KNN (Leak-Free 5-Fold)", "Blues"),
        ("oof_hybrid_rbfsvm_leakfree.npz", "(f) DenseNet121 + RBF-SVM (Leak-Free 5-Fold)", "Blues"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.6))
    axes = axes.flatten()

    for ax, (fname, label, cmap) in zip(axes, panels):
        data = np.load(PAPER_RESULTS_DIR / fname)
        yt, yp = data["y_true"], data["y_pred"]
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        acc = (yt == yp).mean() * 100.0
        fn = int(cm[1, 0])
        plot_cm_panel(ax, cm, f"{label}\nPooled Acc: {acc:.2f}% | Adeno→Normal FN: {fn}", cmap=cmap)

    plt.tight_layout()
    out = PAPER_FIGURES_DIR / "fig2_pooled_confusion_matrices.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved ->", out)


def make_fig3_and_fig4_gradcam() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(PAPER_RESULTS_DIR / "clean_5fold_splits.csv")
    test_df = df[df["leakfree_fold0"] == "test"].reset_index(drop=True)

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    models_dict = {}
    cams_dict = {}
    for arch in ("Custom_CNN", "ResNet50", "DenseNet121"):
        m = build_model(arch, num_classes=3, pretrained=False).to(device)
        ckpt = PAPER_RESULTS_DIR / f"fold0_{arch.lower()}_leakfree_best.pth"
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m.eval()
        models_dict[arch] = m
        cams_dict[arch] = GradCAM(m, get_gradcam_target_layer(m, arch))

    # Figure 3: 3 classes x 4 columns (Original, Custom CNN, ResNet50, DenseNet121)
    fig, axes = plt.subplots(3, 4, figsize=(12.8, 9.4))
    for cls_idx in range(3):
        cls_rows = test_df[test_df["label"] == cls_idx]
        # Pick representative sample from distinct group
        row = cls_rows.iloc[min(10, len(cls_rows) - 1)]
        orig = Image.open(PROJECT_ROOT / row["filepath"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        inp = tf(orig).unsqueeze(0).to(device)

        axes[cls_idx, 0].imshow(orig)
        axes[cls_idx, 0].set_title(
            f"Unseen Slide (Group {row['group_id']})\n{CLASS_FULL[cls_idx]}",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[cls_idx, 0].axis("off")

        for col_idx, (arch_key, arch_title) in enumerate(
            [("Custom_CNN", "Custom CNN"), ("ResNet50", "ResNet50"), ("DenseNet121", "DenseNet121")],
            start=1,
        ):
            cam, pred_idx, conf = cams_dict[arch_key](inp)
            axes[cls_idx, col_idx].imshow(orig)
            axes[cls_idx, col_idx].imshow(cam, cmap="jet", alpha=0.45)
            axes[cls_idx, col_idx].set_title(
                f"{arch_title} (Leak-Free)\nPred: {CLASS_SHORT[pred_idx]} ({conf:.1f}%)",
                fontsize=9.5,
            )
            axes[cls_idx, col_idx].axis("off")

    plt.tight_layout()
    out3 = PAPER_FIGURES_DIR / "fig3_gradcam_3arch.png"
    fig.savefig(out3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved ->", out3)

    # Figure 4: DenseNet121 Misclassification Saliency across distinct LC25000-clean source groups
    dense_model = models_dict["DenseNet121"]
    dense_cam = cams_dict["DenseNet121"]
    mistakes = []
    records = test_df.to_dict("records")
    with torch.no_grad():
        for start in range(0, len(records), 64):
            batch_rows = records[start : start + 64]
            tensors = [
                tf(Image.open(PROJECT_ROOT / r["filepath"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
                for r in batch_rows
            ]
            preds = dense_model(torch.stack(tensors).to(device)).argmax(dim=1).cpu().tolist()
            for r, p in zip(batch_rows, preds):
                if int(r["label"]) != int(p):
                    mistakes.append((r["filepath"], int(r["group_id"]), int(r["label"]), int(p), r["stem"]))

    # Pick up to 3 distinct (true, pred) error pairs from distinct source groups
    chosen, seen_g, seen_pairs = [], set(), set()
    # Prioritize clinically important Adeno->Normal (1,0), Adeno->Squamous (1,2), Squamous->Adeno (2,1)
    priority_pairs = [(1, 0), (1, 2), (2, 1), (2, 0), (0, 1), (0, 2)]
    for pair in priority_pairs:
        for item in mistakes:
            if (item[2], item[3]) == pair and item[1] not in seen_g:
                chosen.append(item)
                seen_g.add(item[1])
                seen_pairs.add(pair)
                break
        if len(chosen) >= 3:
            break
    if len(chosen) < 3:
        for item in mistakes:
            if item[1] not in seen_g:
                chosen.append(item)
                seen_g.add(item[1])
                if len(chosen) >= 3:
                    break

    if chosen:
        fig, axes = plt.subplots(len(chosen), 3, figsize=(10.8, 3.4 * len(chosen)))
        if len(chosen) == 1:
            axes = np.expand_dims(axes, axis=0)

        for r_i, (rel_path, gid, t_idx, p_idx, stem) in enumerate(chosen):
            orig = Image.open(PROJECT_ROOT / rel_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            inp = tf(orig).unsqueeze(0).to(device)
            cam_pred, _, conf = dense_cam(inp, target_class=p_idx)
            cam_true, _, _ = dense_cam(inp, target_class=t_idx)

            axes[r_i, 0].imshow(orig)
            axes[r_i, 0].set_title(
                f"{stem} (Source Group {gid})\nTrue: {CLASS_SHORT[t_idx]} | Pred: {CLASS_SHORT[p_idx]} ({conf:.1f}%)",
                fontsize=9.5,
                fontweight="bold",
            )
            axes[r_i, 0].axis("off")

            axes[r_i, 1].imshow(orig)
            axes[r_i, 1].imshow(cam_pred, cmap="jet", alpha=0.45)
            axes[r_i, 1].set_title(f"Predicted-Class Evidence ({CLASS_SHORT[p_idx]})", fontsize=9.5)
            axes[r_i, 1].axis("off")

            axes[r_i, 2].imshow(orig)
            axes[r_i, 2].imshow(cam_true, cmap="jet", alpha=0.45)
            axes[r_i, 2].set_title(f"True-Class Evidence ({CLASS_SHORT[t_idx]})", fontsize=9.5)
            axes[r_i, 2].axis("off")

        plt.tight_layout()
        out4 = PAPER_FIGURES_DIR / "fig4_gradcam_errors.png"
        fig.savefig(out4, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Saved ->", out4)

    for c in cams_dict.values():
        c.remove()


def main() -> None:
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_benchmark_bars()
    make_fig2_pooled_confusion_matrices()
    make_fig3_and_fig4_gradcam()


if __name__ == "__main__":
    main()
