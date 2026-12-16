import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    RESULTS_DIR,
    build_model,
    resolve_project_path,
    set_seed,
)


class LungHistologyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_cache: dict[str, Image.Image], transform=None):
        self.paths = df["filepath"].values
        self.labels = df["label"].values
        self.img_cache = img_cache
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = self.img_cache[self.paths[idx]]
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool):
    """Runs inference on a DataLoader and returns ground-truth and predicted labels."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=use_amp)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs).argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())
    return np.asarray(y_true), np.asarray(y_pred)


def prepare_split_frames(df: pd.DataFrame, split_col: str, seed: int):
    """Extracts train, val, and test DataFrames; carves out val safely if an older 2-way CSV is given."""
    train_df = df[df[split_col] == "train"].copy()
    val_df = df[df[split_col] == "val"].copy()
    test_df = df[df[split_col] == "test"].copy()

    if len(val_df) == 0:
        print(f"  [Warning] No 'val' rows found in '{split_col}'. Carving validation split from 'train'.")
        if split_col == "leakfree_split" and "slide_group_id" in train_df.columns:
            sgkf = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
            tr_idx, va_idx = next(sgkf.split(train_df, train_df["label"], groups=train_df["slide_group_id"]))
            val_df = train_df.iloc[va_idx].copy()
            train_df = train_df.iloc[tr_idx].copy()
        else:
            tr_idx, va_idx = train_test_split(
                train_df.index, test_size=0.125, stratify=train_df["label"], random_state=seed
            )
            val_df = train_df.loc[va_idx].copy()
            train_df = train_df.loc[tr_idx].copy()

    return train_df, val_df, test_df


def run_experiment(
    df: pd.DataFrame,
    img_cache: dict[str, Image.Image],
    arch: str,
    split_col: str,
    epochs: int,
    lr: float,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
):
    split_tag = "leaky" if split_col == "leaky_split" else "leakfree"
    exp_name = f"{arch}_{split_tag}"
    print(f"\n{'='*60}\nRUNNING EXPERIMENT: {exp_name} ({epochs} Epochs)\n{'='*60}")

    set_seed(seed)
    train_df, val_df, test_df = prepare_split_frames(df, split_col, seed)
    print(f"Split sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([
            transforms.RandomRotation((deg, deg)) for deg in (0, 90, 180, 270)
        ]),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    use_amp = device.type == "cuda"
    train_loader = DataLoader(
        LungHistologyDataset(train_df, img_cache, transform=train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        LungHistologyDataset(val_df, img_cache, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
    )
    test_loader = DataLoader(
        LungHistologyDataset(test_df, img_cache, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
    )

    model = build_model(arch).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_ckpt = RESULTS_DIR / f"{arch.lower()}_{split_tag}_best.pth"
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        scheduler.step()

        # Select checkpoint strictly on the validation set to prevent test leakage
        y_val_true, y_val_pred = evaluate(model, val_loader, device, use_amp)
        val_acc = accuracy_score(y_val_true, y_val_pred) * 100
        _, _, val_f1, _ = precision_recall_fscore_support(
            y_val_true, y_val_pred, average="macro", zero_division=0
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | Train Loss: {running_loss / len(train_loader):.4f} "
            f"| Val Acc: {val_acc:.2f}% | Val Macro-F1: {val_f1:.4f}"
        )

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_ckpt)

    duration_min = (time.time() - start_time) / 60.0

    # Single final evaluation on the held-out test set
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    y_true, y_pred = evaluate(model, test_loader, device, use_amp)

    acc = accuracy_score(y_true, y_pred) * 100
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    adeno_as_normal = int(cm[1, 0]) if cm.shape == (3, 3) else -1

    summary = {
        "Experiment": exp_name,
        "Architecture": arch,
        "Split_Strategy": "Leaky (Random Split)" if split_tag == "leaky" else "Leak-Free (Group Split)",
        "Params_M": round(param_count / 1e6, 2),
        "Val_F1 (%)": round(best_val_f1 * 100, 2),
        "Accuracy (%)": round(acc, 2),
        "Precision (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "F1_Score (%)": round(f1 * 100, 2),
        "Adeno_as_Normal": adeno_as_normal,
        "Duration_Min": round(duration_min, 2),
    }
    return summary, cm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Custom CNN and DenseNet121 on leaky vs. leak-free splits.")
    parser.add_argument("--csv", type=Path, default=RESULTS_DIR / "data_splits.csv", help="Path to split CSV.")
    parser.add_argument("--epochs-custom", type=int, default=12, help="Epochs for Custom CNN.")
    parser.add_argument("--epochs-densenet", type=int, default=8, help="Epochs for DenseNet121.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Device: {device}")

    df = pd.read_csv(args.csv)
    print("Caching resized images in RAM for fast training...")
    img_cache = {
        path_str: Image.open(resolve_project_path(path_str)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        for path_str in df["filepath"].unique()
    }

    plan = [
        ("Custom_CNN", "leaky_split", args.epochs_custom, 1e-3),
        ("Custom_CNN", "leakfree_split", args.epochs_custom, 1e-3),
        ("DenseNet121", "leaky_split", args.epochs_densenet, 1e-4),
        ("DenseNet121", "leakfree_split", args.epochs_densenet, 1e-4),
    ]

    results = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.6))
    axes = axes.flatten()

    for idx, (arch, split_col, epochs, lr) in enumerate(plan):
        summary, cm = run_experiment(
            df=df,
            img_cache=img_cache,
            arch=arch,
            split_col=split_col,
            epochs=epochs,
            lr=lr,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            device=device,
        )
        results.append(summary)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
        disp.plot(ax=axes[idx], cmap="Blues", colorbar=False)
        axes[idx].set_title(
            f"{arch.replace('_', ' ')} | {summary['Split_Strategy']}\n"
            f"Acc: {summary['Accuracy (%)']}% | Macro-F1: {summary['F1_Score (%)']}%"
        )

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrices_en.png", dpi=200)
    plt.close(fig)

    res_df = pd.DataFrame(results)
    res_df.to_csv(RESULTS_DIR / "results_summary.csv", index=False)
    print("\nALL EXPERIMENTS COMPLETED:\n", res_df.to_string(index=False))


if __name__ == "__main__":
    main()
