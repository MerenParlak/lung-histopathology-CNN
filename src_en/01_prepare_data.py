import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from models import CLASSES, DATA_DIR, PROJECT_ROOT, RESULTS_DIR, set_seed

PROTOTYPES_PER_CLASS = 250  # LC25000 has 250 unique slides augmented 20x per class


def extract_rotation_invariant_features(image_path: Path, size: int = 128) -> np.ndarray:
    """Extracts concentric radial intensity profiles and RGB statistics invariant to rotation/flipping."""
    img = Image.open(image_path).convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    rgb_mean = arr.mean(axis=(0, 1))
    rgb_std = arr.std(axis=(0, 1))

    y, x = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    dist = np.sqrt((x - center) ** 2 + (y - center) ** 2)
    max_r = size / 2.0

    ring_feats = []
    num_rings = 16
    for i in range(num_rings):
        r_min = (i / num_rings) * max_r
        r_max = ((i + 1) / num_rings) * max_r
        mask = (dist >= r_min) & (dist < r_max)
        if np.any(mask):
            ring_feats.extend(arr[mask].mean(axis=0))
            ring_feats.extend(arr[mask].std(axis=0))
        else:
            ring_feats.extend([0.0] * 6)

    feat = np.concatenate([rgb_mean, rgb_std, np.array(ring_feats, dtype=np.float32)])
    norm = np.linalg.norm(feat)
    return feat / (norm + 1e-8)


def discover_class_images(data_dir: Path, cls_name: str) -> list[tuple[Path, str]]:
    """Finds class images under either data/{train,val,test}/{cls} or data/lung_image_sets/{cls}."""
    discovered: list[tuple[Path, str]] = []

    for split_name in ("train", "val", "test"):
        split_cls_dir = data_dir / split_name / cls_name
        if split_cls_dir.is_dir():
            for path in sorted(split_cls_dir.glob("*.jpeg")):
                discovered.append((path, split_name))

    if discovered:
        return discovered

    flat_cls_dir = data_dir / "lung_image_sets" / cls_name
    if flat_cls_dir.is_dir():
        for path in sorted(flat_cls_dir.glob("*.jpeg")):
            discovered.append((path, "all"))

    if not discovered:
        raise FileNotFoundError(
            f"No .jpeg images found for class '{cls_name}' under '{data_dir}/{{train,val,test}}/{cls_name}' "
            f"or '{data_dir}/lung_image_sets/{cls_name}'."
        )
    return discovered


def make_stratified_group_3way_split(df: pd.DataFrame, seed: int) -> pd.Series:
    """Assigns train/val/test (~70/10/20) with zero slide-group overlap and preserved class ratios."""
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf_test.split(df, df["label"], groups=df["slide_group_id"]))

    trainval_df = df.iloc[trainval_idx]
    sgkf_val = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    rel_train_idx, rel_val_idx = next(
        sgkf_val.split(trainval_df, trainval_df["label"], groups=trainval_df["slide_group_id"])
    )

    split_col = pd.Series("train", index=df.index, dtype="object")
    split_col.iloc[trainval_idx[rel_val_idx]] = "val"
    split_col.iloc[test_idx] = "test"

    # Guard against any accidental slide group leakage across partitions
    groups_by_split = {
        part: set(df.loc[split_col == part, "slide_group_id"])
        for part in ("train", "val", "test")
    }
    assert groups_by_split["train"].isdisjoint(groups_by_split["val"])
    assert groups_by_split["train"].isdisjoint(groups_by_split["test"])
    assert groups_by_split["val"].isdisjoint(groups_by_split["test"])
    return split_col


def make_leaky_3way_split(df: pd.DataFrame, seed: int) -> pd.Series:
    """Assigns stratified image-level train/val/test (~70/10/20) ignoring slide groups."""
    trainval_idx, test_idx = train_test_split(
        df.index, test_size=0.20, stratify=df["label"], random_state=seed
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.125, stratify=df.loc[trainval_idx, "label"], random_state=seed
    )
    split_col = pd.Series("train", index=df.index, dtype="object")
    split_col.loc[val_idx] = "val"
    split_col.loc[test_idx] = "test"
    return split_col


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cluster LC25000 slides and build leaky vs. leak-free splits.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root data directory.")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "data_splits.csv", help="Output CSV path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--dry-run", action="store_true", help="Run clustering and print stats without writing CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    records = []

    for cls_name, label in CLASSES.items():
        items = discover_class_images(args.data_dir, cls_name)
        print(f"Extracting rotation-invariant fingerprints for {cls_name} ({len(items)} images)...")
        features = np.vstack([extract_rotation_invariant_features(path) for path, _ in items])

        # Ward linkage on L2-normalized vectors avoids chaining and balances cluster sizes
        n_clusters = min(PROTOTYPES_PER_CLASS, len(items))
        clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        cluster_ids = clustering.fit_predict(features)

        sizes = np.bincount(cluster_ids)
        print(
            f"  -> {cls_name} cluster sizes | min={sizes.min()}, median={np.median(sizes):.1f}, "
            f"max={sizes.max()}, exact_20={(sizes == 20).sum()}/{n_clusters}"
        )

        for (path, zenodo_split), cid in zip(items, cluster_ids):
            try:
                rel_path = path.resolve().relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                rel_path = path.as_posix()

            records.append({
                "filepath": rel_path,
                "label_name": cls_name,
                "label": label,
                "zenodo_split": zenodo_split,
                "slide_group_id": f"{cls_name}_{cid:03d}",
            })

    df = pd.DataFrame(records)
    df["leaky_split"] = make_leaky_3way_split(df, args.seed)
    df["leakfree_split"] = make_stratified_group_3way_split(df, args.seed)

    print("\nLeak-free split distribution:")
    print(pd.crosstab(df["leakfree_split"], df["label_name"], margins=True))

    if args.dry_run:
        print("\nDry run enabled; skipping CSV write.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nSaved split assignments to {args.output} (Total images: {len(df)})")


if __name__ == "__main__":
    main()
