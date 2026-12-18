"""Step 2: 5-Fold Cross-Validation Benchmark across 3 CNN architectures
(Custom_CNN, ResNet50, DenseNet121) and 2 evaluation protocols:
  - leaky: Image-level Stratified 5-Fold CV (100% test-image source contamination)
  - leakfree: Source-tile-disjoint StratifiedGroup 5-Fold CV via LC25000-clean (0% contamination)

Saves per-fold metrics, pooled 15,000-sample out-of-fold (OOF) predictions and probabilities,
Fold-0 leak-free checkpoints for 3-architecture Grad-CAM analysis, and per-fold DenseNet121
1024-D embeddings for downstream hybrid classifier & KNN vulnerability experiments.
"""

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
import torch.nn as nn
import torch.optim as optim

from benchmark_models import (
    GPUBatchTransform,
    IMG_SIZE,
    PAPER_RESULTS_DIR,
    PROJECT_ROOT,
    build_model,
    extract_penultimate_features,
    set_seed,
)


def load_or_build_image_tensor(df: pd.DataFrame, cache_npy: Path) -> torch.Tensor:
    """Loads all 15,000 resized (3, 224, 224) uint8 images into a contiguous RAM tensor."""
    if cache_npy.is_file():
        arr = np.load(cache_npy)
        if arr.shape == (len(df), 3, IMG_SIZE, IMG_SIZE):
            print(f"Loaded cached uint8 image tensor from {cache_npy} ({arr.nbytes / 1e9:.2f} GB)")
            return torch.from_numpy(arr)

    print(f"Caching {len(df)} resized {IMG_SIZE}x{IMG_SIZE} RGB images into contiguous tensor...")
    t0 = time.time()
    arr = np.empty((len(df), 3, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    for i, rel_path in enumerate(df["filepath"].values):
        img = Image.open(PROJECT_ROOT / rel_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        arr[i] = np.transpose(np.asarray(img, dtype=np.uint8), (2, 0, 1))
    cache_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_npy, arr)
    print(f"Built and cached uint8 tensor in {time.time() - t0:.1f}s -> {cache_npy}")
    return torch.from_numpy(arr)


def evaluate_indices(
    model: nn.Module,
    all_imgs: torch.Tensor,
    all_labels: np.ndarray,
    indices: np.ndarray,
    gpu_tf: GPUBatchTransform,
    batch_size: int,
    use_amp: bool,
):
    model.eval()
    probs_list = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            x = gpu_tf(all_imgs[batch_idx], train=False)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            probs_list.append(probs)
    probs_all = np.vstack(probs_list)
    preds_all = probs_all.argmax(axis=1)
    y_true = all_labels[indices]
    return y_true, preds_all, probs_all


def extract_fold_embeddings(
    model: nn.Module,
    arch: str,
    all_imgs: torch.Tensor,
    indices: np.ndarray,
    gpu_tf: GPUBatchTransform,
    batch_size: int,
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    feats_list = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            x = gpu_tf(all_imgs[batch_idx], train=False)
            with torch.amp.autocast("cuda", enabled=use_amp):
                feats = extract_penultimate_features(model, arch, x).float().cpu().numpy()
            feats_list.append(feats)
    return np.vstack(feats_list)


def train_single_fold(
    arch: str,
    protocol: str,
    fold: int,
    df: pd.DataFrame,
    all_imgs: torch.Tensor,
    all_labels: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    gpu_tf: GPUBatchTransform,
):
    col = f"{protocol}_fold{fold}"
    tr_idx = np.flatnonzero((df[col] == "train").values)
    va_idx = np.flatnonzero((df[col] == "val").values)
    te_idx = np.flatnonzero((df[col] == "test").values)

    set_seed(seed + fold * 17, benchmark_cudnn=True)
    use_amp = device.type == "cuda"

    model = build_model(arch, num_classes=3, pretrained=True).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_state = None
    rng = np.random.default_rng(seed + fold * 101)
    y_all_gpu = torch.from_numpy(all_labels).to(device, dtype=torch.long)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        running_loss = 0.0
        n_batches = 0

        for start in range(0, len(perm), batch_size):
            b_idx = perm[start : start + batch_size]
            x = gpu_tf(all_imgs[b_idx], train=True)
            y = y_all_gpu[b_idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        y_va, p_va, _ = evaluate_indices(
            model, all_imgs, all_labels, va_idx, gpu_tf, batch_size * 2, use_amp
        )
        _, _, val_f1, _ = precision_recall_fscore_support(
            y_va, p_va, average="macro", zero_division=0
        )
        if val_f1 >= best_val_f1:
            best_val_f1 = float(val_f1)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    duration_sec = time.time() - t0
    assert best_state is not None
    model.load_state_dict(best_state)

    # Save Fold-0 leak-free checkpoint for 3-architecture Grad-CAM comparison
    if protocol == "leakfree" and fold == 0:
        ckpt_path = PAPER_RESULTS_DIR / f"fold0_{arch.lower()}_leakfree_best.pth"
        torch.save(best_state, ckpt_path)

    # Save DenseNet121 penultimate embeddings for 5-fold hybrid ML & KNN leakage experiments
    if arch == "DenseNet121":
        emb_path = PAPER_RESULTS_DIR / f"embeddings_densenet121_{protocol}_fold{fold}.npz"
        X_tr = extract_fold_embeddings(model, arch, all_imgs, tr_idx, gpu_tf, batch_size * 2, use_amp)
        X_te = extract_fold_embeddings(model, arch, all_imgs, te_idx, gpu_tf, batch_size * 2, use_amp)
        np.savez_compressed(
            emb_path,
            X_train=X_tr,
            y_train=all_labels[tr_idx],
            groups_train=df.iloc[tr_idx]["group_id"].values,
            X_test=X_te,
            y_test=all_labels[te_idx],
            groups_test=df.iloc[te_idx]["group_id"].values,
            test_indices=te_idx,
        )

    y_te, p_te, prob_te = evaluate_indices(
        model, all_imgs, all_labels, te_idx, gpu_tf, batch_size * 2, use_amp
    )
    acc = accuracy_score(y_te, p_te) * 100.0
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_te, p_te, average="macro", zero_division=0
    )
    auc = roc_auc_score(y_te, prob_te, multi_class="ovr", average="macro") * 100.0
    cm = confusion_matrix(y_te, p_te, labels=[0, 1, 2])
    adeno_to_normal = int(cm[1, 0])

    print(
        f"[{arch} | {protocol} | Fold {fold}] "
        f"Val F1: {best_val_f1*100:.2f}% | Test Acc: {acc:.2f}% | "
        f"Test F1: {f1*100:.2f}% | AUC: {auc:.2f}% | Adeno->Norm: {adeno_to_normal} | "
        f"Time: {duration_sec:.1f}s",
        flush=True,
    )

    row = {
        "Architecture": arch,
        "Protocol": protocol,
        "Fold": fold,
        "Params_M": round(param_count / 1e6, 2),
        "Train_Size": len(tr_idx),
        "Val_Size": len(va_idx),
        "Test_Size": len(te_idx),
        "Val_MacroF1": round(best_val_f1 * 100.0, 4),
        "Accuracy": round(acc, 4),
        "Precision": round(float(prec) * 100.0, 4),
        "Recall": round(float(rec) * 100.0, 4),
        "Macro_F1": round(float(f1) * 100.0, 4),
        "ROC_AUC": round(float(auc), 4),
        "Adeno_to_Normal": adeno_to_normal,
        "Total_Errors": int((y_te != p_te).sum()),
        "Duration_Sec": round(duration_sec, 2),
    }
    return row, te_idx, p_te, prob_te


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-csv", type=Path, default=PAPER_RESULTS_DIR / "clean_5fold_splits.csv")
    parser.add_argument("--epochs-custom", type=int, default=12)
    parser.add_argument("--epochs-pretrained", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Skip already completed (arch, protocol) pairs.")
    args = parser.parse_args()

    PAPER_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 5-Fold CNN Benchmark on device: {device}", flush=True)

    df = pd.read_csv(args.splits_csv)
    all_labels = df["label"].values.astype(np.int64)
    all_imgs = load_or_build_image_tensor(df, PAPER_RESULTS_DIR / "images_224_uint8.npy")
    gpu_tf = GPUBatchTransform(device)

    specs = [
        ("Custom_CNN", "leaky", args.epochs_custom, 1e-3),
        ("Custom_CNN", "leakfree", args.epochs_custom, 1e-3),
        ("ResNet50", "leaky", args.epochs_pretrained, 1e-4),
        ("ResNet50", "leakfree", args.epochs_pretrained, 1e-4),
        ("DenseNet121", "leaky", args.epochs_pretrained, 1e-4),
        ("DenseNet121", "leakfree", args.epochs_pretrained, 1e-4),
    ]

    per_fold_csv = PAPER_RESULTS_DIR / "cnn_5fold_per_fold.csv"
    existing_rows = []
    completed_pairs = set()
    if args.resume and per_fold_csv.is_file():
        prev_df = pd.read_csv(per_fold_csv)
        for (a, p), grp in prev_df.groupby(["Architecture", "Protocol"]):
            oof_file = PAPER_RESULTS_DIR / f"oof_{a.lower()}_{p}.npz"
            if len(grp) == 5 and oof_file.is_file():
                completed_pairs.add((a, p))
                existing_rows.extend(grp.to_dict("records"))

    all_rows = list(existing_rows)

    for arch, protocol, epochs, lr in specs:
        if (arch, protocol) in completed_pairs:
            print(f"Skipping completed pair: {arch} ({protocol})", flush=True)
            continue

        print(f"\n{'='*70}\nSTARTING 5-FOLD CV: {arch} | Protocol: {protocol.upper()} ({epochs} epochs)\n{'='*70}", flush=True)
        oof_preds = np.full(len(df), -1, dtype=np.int64)
        oof_probs = np.zeros((len(df), 3), dtype=np.float32)

        for fold in range(5):
            row, te_idx, p_te, prob_te = train_single_fold(
                arch=arch,
                protocol=protocol,
                fold=fold,
                df=df,
                all_imgs=all_imgs,
                all_labels=all_labels,
                epochs=epochs,
                lr=lr,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
                gpu_tf=gpu_tf,
            )
            all_rows.append(row)
            oof_preds[te_idx] = p_te
            oof_probs[te_idx] = prob_te

            # Flush progress after every fold
            pd.DataFrame(all_rows).to_csv(per_fold_csv, index=False)

        assert (oof_preds >= 0).all(), "Incomplete OOF predictions!"
        oof_path = PAPER_RESULTS_DIR / f"oof_{arch.lower()}_{protocol}.npz"
        np.savez_compressed(
            oof_path,
            y_true=all_labels,
            y_pred=oof_preds,
            y_prob=oof_probs,
            group_id=df["group_id"].values,
        )
        pooled_acc = accuracy_score(all_labels, oof_preds) * 100.0
        print(f"--> Finished {arch} ({protocol}) | Pooled 15,000-image OOF Acc: {pooled_acc:.2f}%", flush=True)

    print("\nAll 30 CNN training runs finished successfully!", flush=True)


if __name__ == "__main__":
    main()
