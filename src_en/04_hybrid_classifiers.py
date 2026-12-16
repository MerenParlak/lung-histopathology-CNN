import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
import torch.nn.functional as F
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


class InferenceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["filepath"].values
        self.labels = df["label"].values
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(resolve_project_path(self.paths[idx])).convert("RGB")
        return self.transform(img), int(self.labels[idx])


def extract_embeddings(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool):
    """Extracts 1024-dimensional pooled feature vectors prior to the linear classifier."""
    model.eval()
    all_feats, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=use_amp)
            with torch.amp.autocast("cuda", enabled=use_amp):
                feat_maps = model.features(imgs)
                pooled = F.adaptive_avg_pool2d(F.relu(feat_maps, inplace=True), (1, 1))
                embeddings = torch.flatten(pooled, 1).float().cpu().numpy()

            all_feats.append(embeddings)
            all_labels.extend(labels.numpy())

    return np.vstack(all_feats), np.asarray(all_labels)


def load_or_extract_embeddings(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ckpt_path: Path,
    cache_path: Path,
    use_cache: bool,
    batch_size: int,
    device: torch.device,
):
    if use_cache and cache_path.is_file():
        print(f"Loading cached embeddings from {cache_path}")
        data = np.load(cache_path)
        return data["X_train"], data["y_train"], data["X_test"], data["y_test"]

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    use_amp = device.type == "cuda"
    train_loader = DataLoader(
        InferenceDataset(train_df, tf), batch_size=batch_size, shuffle=False, pin_memory=use_amp
    )
    test_loader = DataLoader(
        InferenceDataset(test_df, tf), batch_size=batch_size, shuffle=False, pin_memory=use_amp
    )

    model = build_model("DenseNet121", num_classes=3, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    t0 = time.time()
    X_train, y_train = extract_embeddings(model, train_loader, device, use_amp)
    X_test, y_test = extract_embeddings(model, test_loader, device, use_amp)
    print(
        f"Extracted {X_train.shape[1]}-dim embeddings in {time.time() - t0:.1f}s "
        f"(Train: {X_train.shape[0]}, Test: {X_test.shape[0]})"
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    print(f"Cached embeddings to {cache_path}")
    return X_train, y_train, X_test, y_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark tuned hybrid classifiers on DenseNet121 embeddings.")
    parser.add_argument("--csv", type=Path, default=RESULTS_DIR / "data_splits.csv", help="Path to split CSV.")
    parser.add_argument(
        "--ckpt", type=Path, default=RESULTS_DIR / "densenet121_leakfree_best.pth", help="DenseNet121 checkpoint."
    )
    parser.add_argument(
        "--cache-file", type=Path, default=RESULTS_DIR / "densenet121_embeddings.npz", help="Embedding cache file."
    )
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached embeddings if available.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="Directory for CSV and plot outputs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting DenseNet121 embeddings on: {device}")

    df = pd.read_csv(args.csv)
    # Fit and tune strictly on 'train' (never 'val' or 'test') since checkpoint early-stopping used 'val'
    train_df = df[df["leakfree_split"] == "train"]
    test_df = df[df["leakfree_split"] == "test"]
    train_groups = train_df["slide_group_id"].values

    X_train, y_train, X_test, y_test = load_or_extract_embeddings(
        train_df=train_df,
        test_df=test_df,
        ckpt_path=args.ckpt,
        cache_path=args.cache_file,
        use_cache=args.use_cache,
        batch_size=args.batch_size,
        device=device,
    )

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    search_specs = [
        (
            "DenseNet121 + RBF-SVM",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", random_state=args.seed)),
            ]),
            {"clf__C": [1.0, 10.0, 30.0], "clf__gamma": ["scale", 0.001]},
        ),
        (
            "DenseNet121 + HistGradientBoosting",
            Pipeline([
                ("clf", HistGradientBoostingClassifier(random_state=args.seed)),
            ]),
            {"clf__max_iter": [150, 300], "clf__learning_rate": [0.05, 0.1]},
        ),
        (
            "DenseNet121 + RandomForest",
            Pipeline([
                ("clf", RandomForestClassifier(random_state=args.seed, n_jobs=-1)),
            ]),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 20]},
        ),
    ]

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    for idx, (name, pipeline, param_grid) in enumerate(search_specs):
        start = time.time()
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=train_groups)

        best_model = search.best_estimator_
        preds = best_model.predict(X_test)
        if hasattr(best_model, "predict_proba"):
            probs = best_model.predict_proba(X_test)
        else:
            calibrator = CalibratedClassifierCV(best_model, cv=3, ensemble=False)
            calibrator.fit(X_train, y_train)
            probs = calibrator.predict_proba(X_test)

        acc = accuracy_score(y_test, preds) * 100
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
        roc_auc = roc_auc_score(y_test, probs, multi_class="ovr", average="macro") * 100
        cm = confusion_matrix(y_test, preds)
        errors = int((preds != y_test).sum())
        adeno_as_normal = int(cm[1, 0]) if cm.shape == (3, 3) else -1

        rows.append({
            "Hybrid_Model": name,
            "CV_Macro_F1 (%)": round(search.best_score_ * 100, 2),
            "Accuracy (%)": round(acc, 2),
            "Precision (%)": round(prec * 100, 2),
            "Recall (%)": round(rec * 100, 2),
            "Macro_F1 (%)": round(f1 * 100, 2),
            "ROC_AUC (%)": round(roc_auc, 2),
            "Test_Errors": errors,
            "Adeno_as_Normal": adeno_as_normal,
            "Best_Params": str(search.best_params_),
            "Fit_Time_Sec": round(time.time() - start, 2),
        })

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
        disp.plot(ax=axes[idx], cmap="Blues", colorbar=False)
        axes[idx].set_title(f"{name}\nAcc: {acc:.2f}% | Macro-F1: {f1*100:.2f}%")

    plt.tight_layout()
    cm_out = args.output_dir / "hybrid_confusion_matrices_en.png"
    fig.savefig(cm_out, dpi=200)
    plt.close(fig)

    res_df = pd.DataFrame(rows)
    csv_out = args.output_dir / "hybrid_results.csv"
    res_df.to_csv(csv_out, index=False)

    print("\nHYBRID CLASSIFIER RESULTS (LEAK-FREE SPLIT):\n")
    print(res_df.to_string(index=False))
    print(f"\nSaved hybrid confusion matrices to {cm_out}")


if __name__ == "__main__":
    main()
