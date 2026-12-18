"""Step 5: Quantitative Grad-CAM Memorization, Shortcut-Learning, and Causal Faithfulness Audit.

1. Trains Fold-0 leaky control checkpoints (Custom_CNN, ResNet50, DenseNet121) if not cached,
   matching the existing Fold-0 leak-free checkpoints.
2. Segments every H&E test tile via Ruifrok-Johnston (2001) optical-density stain deconvolution
   into three mutually exclusive physical compartments:
     - Hematoxylin-rich Nuclear Chromatin (OD >= 0.18 and H_conc >= 0.37)
     - Eosin-rich Cytoplasm / Stroma / Septa (OD >= 0.18 and H_conc < 0.37)
     - Empty Alveolar Lumen / Glass Slide Background (OD < 0.18)
   plus a 12% Peripheral Border Frame mask (outer 27 px margin on 224x224).
3. Computes five quantitative metrics per image using verified batch Grad-CAM:
     (a) Tissue Foreground Attention Share (%) and Empty-Background Spillover (%)
     (b) Nuclear Chromatin Attention Share (%) and Nuclear Enrichment Ratio (NER)
     (c) Peripheral Border-Ring Attention Share (%)
     (d) 90-Degree Rotation Spatial Equivariance (Pearson r and Top-20% IoU of un-rotated CAM)
     (e) Causal Deletion Faithfulness: Conf_Drop(Top-15% CAM masked) - Conf_Drop(Random-15% masked)
4. Evaluates:
     - All 3 Leak-Free architectures across the full Fold-0 unseen test set (n ~ 3,000 tiles)
     - All 6 models (3 architectures x {Leaky, Leak-Free}) on the exact same n = 575 strictly
       held-out intersection tiles T_both = (leaky_fold0 == 'test') & (leakfree_fold0 == 'test')
   and runs paired two-sided Wilcoxon signed-rank tests.
"""

import json
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from benchmark_models import (
    GPUBatchTransform,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    PAPER_FIGURES_DIR,
    PAPER_RESULTS_DIR,
    build_model,
    get_gradcam_target_layer,
    set_seed,
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
    }
)

OD_BG_THRESH = 0.18
HE_NUC_THRESH = 0.3688
BORDER_PX = 27  # ~12% outer frame on 224x224


class BatchGradCAM:
    """Exact vectorized batch Grad-CAM for models in eval() mode."""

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

    def __call__(self, x: torch.Tensor, target_classes: torch.Tensor | None = None):
        """Returns (cams [B, H, W] in [0,1], pred_classes [B], pred_confs [B], probs [B, 3])."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x_req = x.detach().requires_grad_(True)
        logits = self.model(x_req)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        confs = probs.gather(1, preds.unsqueeze(1)).squeeze(1)

        targets = preds if target_classes is None else target_classes
        selected_logits = logits.gather(1, targets.unsqueeze(1)).sum()
        selected_logits.backward()

        # weights: [B, C, 1, 1], activations: [B, C, h, w]
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        raw_cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        up_cam = F.interpolate(raw_cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False).squeeze(1)

        flat_max = up_cam.amax(dim=(1, 2), keepdim=True)
        norm_cam = torch.where(flat_max > 0, up_cam / (flat_max + 1e-12), up_cam)
        return (
            norm_cam.detach().cpu().numpy(),
            preds.detach().cpu().numpy(),
            confs.detach().cpu().numpy(),
            probs.detach().cpu().numpy(),
        )


def verify_batch_gradcam_equivalence(model: nn.Module, arch: str, sample_x: torch.Tensor) -> None:
    cam_engine = BatchGradCAM(model, get_gradcam_target_layer(model, arch))
    cams_batch, preds_b, _, _ = cam_engine(sample_x[:4])
    for i in range(4):
        cam_single, pred_s, _, _ = cam_engine(sample_x[i : i + 1])
        diff = float(np.max(np.abs(cams_batch[i] - cam_single[0])))
        assert preds_b[i] == pred_s[0] and diff < 1e-5, f"Batch Grad-CAM mismatch on {arch}: {diff}"
    cam_engine.remove()


def ensure_fold0_leaky_checkpoints(
    df: pd.DataFrame,
    all_imgs: torch.Tensor,
    all_labels: np.ndarray,
    device: torch.device,
    seed: int = 42,
) -> None:
    gpu_tf = GPUBatchTransform(device)
    col = "leaky_fold0"
    tr_idx = np.flatnonzero((df[col] == "train").values)
    va_idx = np.flatnonzero((df[col] == "val").values)
    y_all_gpu = torch.from_numpy(all_labels).to(device, dtype=torch.long)
    use_amp = device.type == "cuda"

    specs = [
        ("Custom_CNN", 12, 1e-3),
        ("ResNet50", 8, 1e-4),
        ("DenseNet121", 8, 1e-4),
    ]

    for arch, epochs, lr in specs:
        ckpt_path = PAPER_RESULTS_DIR / f"fold0_{arch.lower()}_leaky_best.pth"
        if ckpt_path.is_file():
            print(f"Found cached Fold-0 leaky checkpoint: {ckpt_path.name}", flush=True)
            continue

        print(f"Training Fold-0 leaky control checkpoint for {arch} ({epochs} epochs)...", flush=True)
        set_seed(seed, benchmark_cudnn=True)
        model = build_model(arch, num_classes=3, pretrained=True).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rng = np.random.default_rng(seed)

        best_val_f1 = -1.0
        best_state = None
        t0 = time.time()

        for _epoch in range(1, epochs + 1):
            model.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            for start in range(0, len(perm), 32):
                b_idx = perm[start : start + 32]
                x = gpu_tf(all_imgs[b_idx], train=True)
                y = y_all_gpu[b_idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            model.eval()
            va_preds = []
            with torch.no_grad():
                for start in range(0, len(va_idx), 64):
                    b_idx = va_idx[start : start + 64]
                    x = gpu_tf(all_imgs[b_idx], train=False)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        va_preds.append(model(x).argmax(dim=1).cpu().numpy())
            p_va = np.concatenate(va_preds)
            _, _, val_f1, _ = precision_recall_fscore_support(
                all_labels[va_idx], p_va, average="macro", zero_division=0
            )
            if val_f1 >= best_val_f1:
                best_val_f1 = float(val_f1)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.save(best_state, ckpt_path)
        print(
            f"  Saved {ckpt_path.name} | Best Val F1: {best_val_f1*100:.2f}% ({time.time() - t0:.1f}s)",
            flush=True,
        )


def compute_he_compartment_masks(imgs_uint8: np.ndarray):
    """Computes Ruifrok-Johnston H&E masks for [N, 3, H, W] uint8 array."""
    he_mat = np.array(
        [
            [0.650, 0.704, 0.286],
            [0.072, 0.990, 0.105],
            [0.268, 0.570, 0.776],
        ],
        dtype=np.float32,
    )
    he_mat = he_mat / np.linalg.norm(he_mat, axis=1, keepdims=True)
    he_inv = np.linalg.inv(he_mat)

    rgb = np.transpose(imgs_uint8, (0, 2, 3, 1)).astype(np.float32) / 255.0
    od = -np.log10(np.clip(rgb, 1e-4, 1.0))
    od_mag = np.linalg.norm(od, axis=-1)
    stains = od @ he_inv
    h_conc = stains[..., 0]

    bg_mask = od_mag < OD_BG_THRESH
    nuc_mask = (~bg_mask) & (h_conc >= HE_NUC_THRESH)
    stroma_mask = (~bg_mask) & (~nuc_mask)

    border_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    border_mask[:BORDER_PX, :] = True
    border_mask[-BORDER_PX:, :] = True
    border_mask[:, :BORDER_PX] = True
    border_mask[:, -BORDER_PX:] = True

    return nuc_mask, stroma_mask, bg_mask, border_mask


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (confs >= bins[i]) & (confs <= bins[i + 1])
        else:
            m = (confs >= bins[i]) & (confs < bins[i + 1])
        if m.any():
            ece += m.mean() * abs(accs[m].mean() - confs[m].mean())
    return float(ece * 100.0)


def audit_model_on_subset(
    arch: str,
    protocol: str,
    ckpt_path: Path,
    sub_imgs: torch.Tensor,
    sub_labels: np.ndarray,
    nuc_mask: np.ndarray,
    stroma_mask: np.ndarray,
    bg_mask: np.ndarray,
    border_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    model = build_model(arch, num_classes=3, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    gpu_tf = GPUBatchTransform(device)
    verify_batch_gradcam_equivalence(model, arch, gpu_tf(sub_imgs[:4], train=False))

    cam_engine = BatchGradCAM(model, get_gradcam_target_layer(model, arch))
    n = len(sub_labels)

    cams_orig = np.empty((n, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    cams_rot_back = np.empty((n, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    preds_all = np.empty(n, dtype=np.int64)
    confs_all = np.empty(n, dtype=np.float32)
    probs_all = np.empty((n, 3), dtype=np.float32)
    drop_top15 = np.empty(n, dtype=np.float32)
    drop_rand15 = np.empty(n, dtype=np.float32)

    rng = np.random.default_rng(42)
    grid_g = 14  # 14x14 grid of 16x16-pixel patches (196 patches total)
    patch_sz = IMG_SIZE // grid_g
    n_patches = grid_g * grid_g
    k_patches = 30  # 30 / 196 = 15.3% of image area

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = gpu_tf(sub_imgs[start:end], train=False)
        cams, preds, confs, probs = cam_engine(x)
        cams_orig[start:end] = cams
        preds_all[start:end] = preds
        confs_all[start:end] = confs
        probs_all[start:end] = probs

        # 90-deg rotation spatial equivariance wrt same target class
        t_cls = torch.from_numpy(preds).to(device, dtype=torch.long)
        x_rot = torch.rot90(x, k=1, dims=(2, 3))
        cams_r, _, _, _ = cam_engine(x_rot, target_classes=t_cls)
        cams_rot_back[start:end] = np.rot90(cams_r, k=-1, axes=(1, 2))

        # Causal superpixel deletion (16x16 patches replaced with tile-specific per-channel mean color)
        bsz = end - start
        cam_t = torch.from_numpy(cams).to(device).unsqueeze(1)  # [B, 1, 224, 224]
        patch_scores = F.avg_pool2d(cam_t, kernel_size=patch_sz, stride=patch_sz).view(bsz, n_patches)
        top_p = torch.topk(patch_scores, k=k_patches, dim=1).indices  # [B, k_patches]

        top_grid = torch.zeros((bsz, n_patches), dtype=torch.float32, device=device)
        top_grid.scatter_(1, top_p, 1.0)
        top_mask = F.interpolate(
            top_grid.view(bsz, 1, grid_g, grid_g), size=(IMG_SIZE, IMG_SIZE), mode="nearest"
        )

        tile_mean = x.mean(dim=(2, 3), keepdim=True)
        x_top_masked = x * (1.0 - top_mask) + tile_mean * top_mask

        # Average random-patch drop across 3 independent draws of identical 16x16 patch count
        c_rnd_acc = np.zeros(bsz, dtype=np.float32)
        with torch.no_grad():
            p_top = torch.softmax(model(x_top_masked), dim=1)
            c_top = p_top.gather(1, t_cls.unsqueeze(1)).squeeze(1).cpu().numpy()

            for _draw in range(3):
                rnd_grid = torch.zeros((bsz, n_patches), dtype=torch.float32, device=device)
                for bi in range(bsz):
                    r_p = torch.from_numpy(rng.choice(n_patches, size=k_patches, replace=False)).to(
                        device, dtype=torch.long
                    )
                    rnd_grid[bi, r_p] = 1.0
                rnd_mask = F.interpolate(
                    rnd_grid.view(bsz, 1, grid_g, grid_g), size=(IMG_SIZE, IMG_SIZE), mode="nearest"
                )
                x_rnd_masked = x * (1.0 - rnd_mask) + tile_mean * rnd_mask
                p_rnd = torch.softmax(model(x_rnd_masked), dim=1)
                c_rnd_acc += p_rnd.gather(1, t_cls.unsqueeze(1)).squeeze(1).cpu().numpy() / 3.0

        drop_top15[start:end] = (confs - c_top) * 100.0
        drop_rand15[start:end] = (confs - c_rnd_acc) * 100.0

    cam_engine.remove()

    # Per-image energy shares
    cam_sum = cams_orig.sum(axis=(1, 2)) + 1e-12
    nuc_share = (cams_orig * nuc_mask).sum(axis=(1, 2)) / cam_sum * 100.0
    stroma_share = (cams_orig * stroma_mask).sum(axis=(1, 2)) / cam_sum * 100.0
    tissue_share = nuc_share + stroma_share
    bg_share = (cams_orig * bg_mask).sum(axis=(1, 2)) / cam_sum * 100.0
    border_share = (cams_orig * border_mask[None, :, :]).sum(axis=(1, 2)) / cam_sum * 100.0

    # Nuclear Enrichment Ratio on tiles with >= 2% nuclear area
    nuc_area_pct = nuc_mask.mean(axis=(1, 2)) * 100.0
    valid_nuc = nuc_area_pct >= 2.0
    ner = np.where(valid_nuc, nuc_share / np.maximum(nuc_area_pct, 1e-6), np.nan)

    # Background Spillover specifically on tiles containing >= 5% empty lumen/airspace
    bg_area_pct = bg_mask.mean(axis=(1, 2)) * 100.0
    valid_bg = bg_area_pct >= 5.0

    # Rotation equivariance (Pearson r and Top-20% IoU)
    equiv_r = np.empty(n, dtype=np.float32)
    equiv_iou = np.empty(n, dtype=np.float32)
    for i in range(n):
        a = cams_orig[i].ravel()
        b = cams_rot_back[i].ravel()
        sa, sb = a.std(), b.std()
        if sa > 1e-7 and sb > 1e-7:
            equiv_r[i] = float(np.corrcoef(a, b)[0, 1])
        else:
            equiv_r[i] = 0.0
        ta = a >= np.percentile(a, 80)
        tb = b >= np.percentile(b, 80)
        union = np.sum(ta | tb)
        equiv_iou[i] = float(np.sum(ta & tb) / max(union, 1)) * 100.0

    faith_gap = drop_top15 - drop_rand15
    acc = accuracy_score(sub_labels, preds_all) * 100.0
    ece = expected_calibration_error(sub_labels, probs_all)

    return {
        "summary": {
            "Architecture": arch,
            "Train_Protocol": protocol,
            "N_Eval": n,
            "Acc_Pct": round(float(acc), 2),
            "Mean_Conf_Pct": round(float(confs_all.mean() * 100.0), 2),
            "ECE_Pct": round(ece, 2),
            "Tissue_Attn_Pct": round(float(tissue_share.mean()), 2),
            "Nuclear_Attn_Pct": round(float(nuc_share.mean()), 2),
            "Nuclear_Enrichment_x": round(float(np.nanmean(ner)), 3),
            "Bg_Spillover_All_Pct": round(float(bg_share.mean()), 2),
            "Bg_Spillover_LumenTiles_Pct": round(float(bg_share[valid_bg].mean()), 2),
            "Border_Ring_Attn_Pct": round(float(border_share.mean()), 2),
            "Rot90_Equiv_PearsonR": round(float(equiv_r.mean()), 3),
            "Rot90_Equiv_IoU20_Pct": round(float(equiv_iou.mean()), 2),
            "Del_Top15_Drop_Pct": round(float(drop_top15.mean()), 2),
            "Del_Rand15_Drop_Pct": round(float(drop_rand15.mean()), 2),
            "Faithfulness_Selectivity_Pct": round(float(faith_gap.mean()), 2),
        },
        "arrays": {
            "tissue_share": tissue_share,
            "nuc_share": nuc_share,
            "bg_share": bg_share,
            "bg_share_lumen": bg_share[valid_bg],
            "border_share": border_share,
            "equiv_r": equiv_r,
            "equiv_iou": equiv_iou,
            "faith_gap": faith_gap,
            "confs": confs_all * 100.0,
        },
    }


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, alternative="two-sided").pvalue)
    return {
        "n": int(len(a)),
        "mean_a": round(float(np.mean(a)), 3),
        "mean_b": round(float(np.mean(b)), 3),
        "median_diff_a_minus_b": round(float(np.median(diff)), 3),
        "mean_diff_a_minus_b": round(float(np.mean(diff)), 3),
        "p_wilcoxon": p,
    }


def make_fig5_quant_gradcam(unseen_df: pd.DataFrame, matched_df: pd.DataFrame, sample_img_uint8: np.ndarray) -> None:
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # Panel (a): H&E Compartment Attention Breakdown across Unseen Fold-0 Slides (n=2,998)
    ax = axes[0]
    archs = ["Custom_CNN", "ResNet50", "DenseNet121"]
    labels_a = ["Custom CNN\n(0.39M)", "ResNet50\n(23.51M)", "DenseNet121\n(6.96M)"]
    nuc_vals = [unseen_df.loc[unseen_df["Architecture"] == a, "Nuclear_Attn_Pct"].iloc[0] for a in archs]
    bg_lumen_vals = [unseen_df.loc[unseen_df["Architecture"] == a, "Bg_Spillover_LumenTiles_Pct"].iloc[0] for a in archs]
    border_vals = [unseen_df.loc[unseen_df["Architecture"] == a, "Border_Ring_Attn_Pct"].iloc[0] for a in archs]

    x = np.arange(len(archs))
    w = 0.25
    b1 = ax.bar(x - w, nuc_vals, w, label="Nuclear Chromatin (%)", color="#2c5d8f", edgecolor="#1a3654")
    b2 = ax.bar(x, bg_lumen_vals, w, label="Empty Lumen Spillover (%)", color="#c44e52", edgecolor="#6e2225")
    b3 = ax.bar(x + w, border_vals, w, label="Outer Crop-Border (%)", color="#dd8452", edgecolor="#7a4322")

    for bars in (b1, b2, b3):
        for r in bars:
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(0, max(max(nuc_vals), max(bg_lumen_vals), max(border_vals)) + 12)
    ax.set_ylabel("Grad-CAM Saliency Share (%)")
    ax.set_title("(a) Histological vs. Shortcut Focus (n = 2,998)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    # Panel (b): 90-Degree Rotation Spatial Equivariance & Superpixel Deletion Faithfulness (n=2,998)
    ax = axes[1]
    iou_vals = [unseen_df.loc[unseen_df["Architecture"] == a, "Rot90_Equiv_IoU20_Pct"].iloc[0] for a in archs]
    top_del_vals = [unseen_df.loc[unseen_df["Architecture"] == a, "Del_Top15_Drop_Pct"].iloc[0] for a in archs]
    rnd_del_vals = [unseen_df.loc[unseen_df["Architecture"] == a, "Del_Rand15_Drop_Pct"].iloc[0] for a in archs]

    b_iou = ax.bar(x - w, iou_vals, w, label="90° Rot. CAM IoU (%)", color="#3b7a57", edgecolor="#1f442f")
    b_top = ax.bar(x, top_del_vals, w, label="Top-15% Patch Drop (%)", color="#6a51a3", edgecolor="#3b2c5e")
    b_rnd = ax.bar(x + w, rnd_del_vals, w, label="Rand-15% Patch Drop (%)", color="#b8b0cc", edgecolor="#4a3f6b")

    for bars in (b_iou, b_top, b_rnd):
        for r in bars:
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(0, max(max(iou_vals), max(top_del_vals), max(rnd_del_vals)) + 14)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Spatial Equivariance & Causal Patch Deletion")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    # Panel (c): Matched Held-Out Tiles T_both (n=575): Memorization Redundancy (Top-15% Deletion Drop: Leaky vs Leak-Free)
    ax = axes[2]
    lk_top = [
        matched_df.loc[(matched_df["Architecture"] == a) & (matched_df["Train_Protocol"] == "leaky"), "Del_Top15_Drop_Pct"].iloc[0]
        for a in archs
    ]
    cf_top = [
        matched_df.loc[(matched_df["Architecture"] == a) & (matched_df["Train_Protocol"] == "leakfree"), "Del_Top15_Drop_Pct"].iloc[0]
        for a in archs
    ]
    lk_nuc = [
        matched_df.loc[(matched_df["Architecture"] == a) & (matched_df["Train_Protocol"] == "leaky"), "Nuclear_Attn_Pct"].iloc[0]
        for a in archs
    ]
    cf_nuc = [
        matched_df.loc[(matched_df["Architecture"] == a) & (matched_df["Train_Protocol"] == "leakfree"), "Nuclear_Attn_Pct"].iloc[0]
        for a in archs
    ]

    w2 = 0.32
    b_l = ax.bar(x - w2 / 2, lk_top, w2, label="Leaky (Memorized Slide)", color="#b0b7c0", edgecolor="#333333")
    b_c = ax.bar(x + w2 / 2, cf_top, w2, label="Leak-Free (Unseen Slide)", color="#2c5d8f", edgecolor="#1a3654")

    for bars in (b_l, b_c):
        for r in bars:
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(0, max(max(lk_top), max(cf_top), 10.0) + 8)
    ax.set_ylabel("Top-15% Patch Deletion Conf. Drop (%)")
    ax.set_title("(c) Memorization Redundancy on Matched Tiles (n = 575)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    fig.subplots_adjust(left=0.055, right=0.99, top=0.89, bottom=0.14, wspace=0.23)
    out = PAPER_FIGURES_DIR / "fig5_quant_gradcam_audit.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved ->", out, flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Quantitative Grad-CAM Memorization & Shortcut Audit on {device}...", flush=True)

    df = pd.read_csv(PAPER_RESULTS_DIR / "clean_5fold_splits.csv")
    all_labels = df["label"].values.astype(np.int64)
    imgs_np = np.load(PAPER_RESULTS_DIR / "images_224_uint8.npy")
    all_imgs = torch.from_numpy(imgs_np)

    # 1. Ensure Fold-0 leaky control checkpoints exist
    ensure_fold0_leaky_checkpoints(df, all_imgs, all_labels, device=device, seed=42)

    # 2. Evaluate all 3 Leak-Free architectures on the full Fold-0 unseen test set (n ~ 3,000)
    unseen_idx = np.flatnonzero((df["leakfree_fold0"] == "test").values)
    print(f"\nSegmenting {len(unseen_idx)} unseen Fold-0 test tiles via Ruifrok-Johnston H&E deconvolution...", flush=True)
    nuc_u, str_u, bg_u, brd_u = compute_he_compartment_masks(imgs_np[unseen_idx])

    unseen_results = {}
    unseen_rows = []
    for arch in ("Custom_CNN", "ResNet50", "DenseNet121"):
        ckpt = PAPER_RESULTS_DIR / f"fold0_{arch.lower()}_leakfree_best.pth"
        res = audit_model_on_subset(
            arch, "leakfree", ckpt, all_imgs[unseen_idx], all_labels[unseen_idx], nuc_u, str_u, bg_u, brd_u, device
        )
        unseen_results[arch] = res
        unseen_rows.append(res["summary"])
        print("  [Unseen 3k]", res["summary"], flush=True)

    unseen_df = pd.DataFrame(unseen_rows)
    unseen_df.to_csv(PAPER_RESULTS_DIR / "quant_gradcam_unseen3k.csv", index=False)

    # 3. Evaluate all 6 models (3 archs x {leaky, leakfree}) on the exact same n=575 held-out intersection T_both
    both_idx = np.flatnonzero(((df["leakfree_fold0"] == "test") & (df["leaky_fold0"] == "test")).values)
    print(f"\nAuditing Leaky vs. Leak-Free on {len(both_idx)} identical held-out intersection tiles (T_both)...", flush=True)
    nuc_b, str_b, bg_b, brd_b = compute_he_compartment_masks(imgs_np[both_idx])

    matched_results = {}
    matched_rows = []
    for arch in ("Custom_CNN", "ResNet50", "DenseNet121"):
        for proto in ("leaky", "leakfree"):
            ckpt = PAPER_RESULTS_DIR / f"fold0_{arch.lower()}_{proto}_best.pth"
            res = audit_model_on_subset(
                arch, proto, ckpt, all_imgs[both_idx], all_labels[both_idx], nuc_b, str_b, bg_b, brd_b, device
            )
            matched_results[(arch, proto)] = res
            matched_rows.append(res["summary"])
            print(f"  [Matched 575 | {proto}]", res["summary"], flush=True)

    matched_df = pd.DataFrame(matched_rows)
    matched_df.to_csv(PAPER_RESULTS_DIR / "quant_gradcam_matched575.csv", index=False)

    # 4. Paired Wilcoxon signed-rank tests
    wilcoxon_report = {
        "unseen_3k_arch_comparisons": {
            "Nuclear_Attn_DenseNet121_vs_CustomCNN": paired_wilcoxon(
                unseen_results["DenseNet121"]["arrays"]["nuc_share"],
                unseen_results["Custom_CNN"]["arrays"]["nuc_share"],
            ),
            "Bg_Spillover_Lumen_DenseNet121_vs_CustomCNN": paired_wilcoxon(
                unseen_results["DenseNet121"]["arrays"]["bg_share_lumen"],
                unseen_results["Custom_CNN"]["arrays"]["bg_share_lumen"],
            ),
            "Border_Attn_DenseNet121_vs_CustomCNN": paired_wilcoxon(
                unseen_results["DenseNet121"]["arrays"]["border_share"],
                unseen_results["Custom_CNN"]["arrays"]["border_share"],
            ),
            "Rot90_IoU_DenseNet121_vs_CustomCNN": paired_wilcoxon(
                unseen_results["DenseNet121"]["arrays"]["equiv_iou"],
                unseen_results["Custom_CNN"]["arrays"]["equiv_iou"],
            ),
            "Rot90_IoU_DenseNet121_vs_ResNet50": paired_wilcoxon(
                unseen_results["DenseNet121"]["arrays"]["equiv_iou"],
                unseen_results["ResNet50"]["arrays"]["equiv_iou"],
            ),
            "Faithfulness_DenseNet121_vs_CustomCNN": paired_wilcoxon(
                unseen_results["DenseNet121"]["arrays"]["faith_gap"],
                unseen_results["Custom_CNN"]["arrays"]["faith_gap"],
            ),
        },
        "matched_575_leaky_vs_leakfree": {
            arch: {
                "Nuclear_Attn_LeakFree_vs_Leaky": paired_wilcoxon(
                    matched_results[(arch, "leakfree")]["arrays"]["nuc_share"],
                    matched_results[(arch, "leaky")]["arrays"]["nuc_share"],
                ),
                "Bg_Spillover_Lumen_LeakFree_vs_Leaky": paired_wilcoxon(
                    matched_results[(arch, "leakfree")]["arrays"]["bg_share_lumen"],
                    matched_results[(arch, "leaky")]["arrays"]["bg_share_lumen"],
                ),
                "Border_Attn_LeakFree_vs_Leaky": paired_wilcoxon(
                    matched_results[(arch, "leakfree")]["arrays"]["border_share"],
                    matched_results[(arch, "leaky")]["arrays"]["border_share"],
                ),
                "Rot90_IoU_LeakFree_vs_Leaky": paired_wilcoxon(
                    matched_results[(arch, "leakfree")]["arrays"]["equiv_iou"],
                    matched_results[(arch, "leaky")]["arrays"]["equiv_iou"],
                ),
                "Faithfulness_LeakFree_vs_Leaky": paired_wilcoxon(
                    matched_results[(arch, "leakfree")]["arrays"]["faith_gap"],
                    matched_results[(arch, "leaky")]["arrays"]["faith_gap"],
                ),
                "Confidence_LeakFree_vs_Leaky": paired_wilcoxon(
                    matched_results[(arch, "leakfree")]["arrays"]["confs"],
                    matched_results[(arch, "leaky")]["arrays"]["confs"],
                ),
            }
            for arch in ("Custom_CNN", "ResNet50", "DenseNet121")
        },
    }

    out_json = PAPER_RESULTS_DIR / "quant_gradcam_wilcoxon.json"
    out_json.write_text(json.dumps(wilcoxon_report, indent=2), encoding="utf-8")
    print("\nSaved Wilcoxon statistical tests ->", out_json, flush=True)

    make_fig5_quant_gradcam(unseen_df, matched_df, imgs_np[unseen_idx[0]])


if __name__ == "__main__":
    main()
