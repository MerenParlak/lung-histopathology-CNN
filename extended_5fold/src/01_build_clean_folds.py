"""Step 1: Map local LC25000 lung images to official LC25000-clean source-tile groups
(Batchkala et al., MICCAI 2024 DEMI Workshop) and generate deterministic 5-fold
leaky (image-level) and leak-free (group-disjoint) cross-validation splits, each with
an inner validation partition (~70% train / 10% val / 20% test). Also audits the
unsupervised radial-ring clustering from the initial prototype against ground-truth groups.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OLD_SPLITS_CSV = PROJECT_ROOT / "results" / "data_splits.csv"
PAPER_DIR = PROJECT_ROOT / "extended_5fold"
CLEAN_GROUPS_CSV = PAPER_DIR / "data" / "lc25000_image_groups.csv"
PAPER_RESULTS_DIR = PAPER_DIR / "results"

CLASSES = {"lung_n": 0, "lung_aca": 1, "lung_scc": 2}
N_FOLDS = 5
SEED = 42


def discover_lung_images(data_dir: Path) -> pd.DataFrame:
    rows = []
    for cls_name, label in CLASSES.items():
        found = []
        for split_name in ("train", "val", "test"):
            d = data_dir / split_name / cls_name
            if d.is_dir():
                found.extend(sorted(d.glob("*.jpeg")))
        if not found:
            d = data_dir / "lung_image_sets" / cls_name
            if d.is_dir():
                found.extend(sorted(d.glob("*.jpeg")))
        if not found:
            raise FileNotFoundError(f"No images found for {cls_name} in {data_dir}")

        for p in found:
            rel_path = p.resolve().relative_to(PROJECT_ROOT).as_posix()
            rows.append(
                {
                    "filepath": rel_path,
                    "filename": p.name,
                    "stem": p.stem,
                    "label_name": cls_name,
                    "label": label,
                }
            )
    return pd.DataFrame(rows).sort_values(["label", "stem"]).reset_index(drop=True)


def build_5fold_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    df = df.copy()

    # 1. Leak-free 5-fold outer split using official LC25000-clean group_id
    sgkf_outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    df["leakfree_test_fold"] = -1
    for fold, (trainval_idx, test_idx) in enumerate(
        sgkf_outer.split(df, df["label"], groups=df["group_id"])
    ):
        df.loc[df.index[test_idx], "leakfree_test_fold"] = fold

        # Inner validation split (~1/8 of 80% = 10% total) strictly group-disjoint
        tv_df = df.iloc[trainval_idx]
        sgkf_inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed + fold)
        tr_rel, val_rel = next(sgkf_inner.split(tv_df, tv_df["label"], groups=tv_df["group_id"]))

        col = f"leakfree_fold{fold}"
        df[col] = "test"
        df.iloc[trainval_idx[tr_rel], df.columns.get_loc(col)] = "train"
        df.iloc[trainval_idx[val_rel], df.columns.get_loc(col)] = "val"

        # Verify zero source-group overlap across train, val, test
        g_tr = set(df.loc[df[col] == "train", "group_id"])
        g_va = set(df.loc[df[col] == "val", "group_id"])
        g_te = set(df.loc[df[col] == "test", "group_id"])
        assert g_tr.isdisjoint(g_va) and g_tr.isdisjoint(g_te) and g_va.isdisjoint(g_te)

    # 2. Leaky (image-level random) 5-fold outer split ignoring group_id
    skf_outer = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    df["leaky_test_fold"] = -1
    for fold, (trainval_idx, test_idx) in enumerate(skf_outer.split(df, df["label"])):
        df.loc[df.index[test_idx], "leaky_test_fold"] = fold

        tv_df = df.iloc[trainval_idx]
        skf_inner = StratifiedKFold(n_splits=8, shuffle=True, random_state=seed + fold)
        tr_rel, val_rel = next(skf_inner.split(tv_df, tv_df["label"]))

        col = f"leaky_fold{fold}"
        df[col] = "test"
        df.iloc[trainval_idx[tr_rel], df.columns.get_loc(col)] = "train"
        df.iloc[trainval_idx[val_rel], df.columns.get_loc(col)] = "val"

    return df


def compute_dataset_and_leakage_audit(df: pd.DataFrame) -> dict:
    audit = {}
    grp_sizes = df.groupby("group_id").size()
    audit["total_images"] = int(len(df))
    audit["total_clean_groups"] = int(df["group_id"].nunique())
    audit["groups_per_class"] = {
        cls: int(df.loc[df["label_name"] == cls, "group_id"].nunique())
        for cls in CLASSES
    }
    audit["group_size_min"] = int(grp_sizes.min())
    audit["group_size_median"] = float(grp_sizes.median())
    audit["group_size_mean"] = round(float(grp_sizes.mean()), 2)
    audit["group_size_max"] = int(grp_sizes.max())

    # Quantify exact contamination rate in image-level random 5-fold splits
    leaky_contaminated_test_imgs = []
    leaky_contaminated_groups = []
    for fold in range(N_FOLDS):
        col = f"leaky_fold{fold}"
        tr_groups = set(df.loc[df[col] == "train", "group_id"])
        te_df = df[df[col] == "test"]
        te_groups = set(te_df["group_id"])
        shared_groups = te_groups & tr_groups
        contaminated_imgs = te_df["group_id"].isin(tr_groups).mean() * 100.0
        contaminated_grps = (len(shared_groups) / len(te_groups)) * 100.0
        leaky_contaminated_test_imgs.append(contaminated_imgs)
        leaky_contaminated_groups.append(contaminated_grps)

    audit["leaky_test_img_contamination_mean_pct"] = round(float(np.mean(leaky_contaminated_test_imgs)), 2)
    audit["leaky_test_img_contamination_sd_pct"] = round(float(np.std(leaky_contaminated_test_imgs)), 2)
    audit["leaky_test_group_contamination_mean_pct"] = round(float(np.mean(leaky_contaminated_groups)), 2)
    audit["leakfree_test_img_contamination_pct"] = 0.0

    # Audit unsupervised radial-ring clustering from old data_splits.csv if present
    if OLD_SPLITS_CSV.is_file():
        old_df = pd.read_csv(OLD_SPLITS_CSV)
        old_df["stem"] = old_df["filepath"].apply(lambda p: Path(p).stem)
        merged = df.merge(
            old_df[["stem", "slide_group_id", "leakfree_split"]], on="stem", how="inner"
        )
        per_class_metrics = {}
        for cls in CLASSES:
            sub = merged[merged["label_name"] == cls]
            ari = adjusted_rand_score(sub["group_id"], sub["slide_group_id"])
            nmi = normalized_mutual_info_score(sub["group_id"], sub["slide_group_id"])
            fmi = fowlkes_mallows_score(sub["group_id"], sub["slide_group_id"])
            per_class_metrics[cls] = {
                "ARI": round(float(ari), 4),
                "NMI": round(float(nmi), 4),
                "FMI": round(float(fmi), 4),
            }
        old_tr_grps = set(merged.loc[merged["leakfree_split"] == "train", "group_id"])
        old_te_df = merged[merged["leakfree_split"] == "test"]
        residual_leak_pct = float(old_te_df["group_id"].isin(old_tr_grps).mean() * 100.0)
        audit["radial_clustering_audit"] = {
            "per_class": per_class_metrics,
            "mean_ARI": round(float(np.mean([m["ARI"] for m in per_class_metrics.values()])), 4),
            "mean_NMI": round(float(np.mean([m["NMI"] for m in per_class_metrics.values()])), 4),
            "mean_FMI": round(float(np.mean([m["FMI"] for m in per_class_metrics.values()])), 4),
            "residual_test_contamination_pct": round(residual_leak_pct, 2),
        }

    return audit


def main() -> None:
    PAPER_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_imgs = discover_lung_images(DATA_DIR)
    print(f"Discovered {len(df_imgs)} local lung images.")

    clean_df = pd.read_csv(CLEAN_GROUPS_CSV)
    clean_lung = clean_df[clean_df["tissue"] == "lung"][
        ["stem", "label", "local_cluster_label", "group_id"]
    ].rename(columns={"label": "clean_label"})

    merged = df_imgs.merge(clean_lung, on="stem", how="left")
    missing = int(merged["group_id"].isna().sum())
    if missing > 0:
        raise RuntimeError(f"Failed to match {missing} images against lc25000_image_groups.csv!")
    assert (merged["label_name"] == merged["clean_label"]).all(), "Class label mismatch!"
    merged = merged.drop(columns=["clean_label"])
    merged["group_id"] = merged["group_id"].astype(int)

    splits_df = build_5fold_splits(merged, seed=SEED)
    out_csv = PAPER_RESULTS_DIR / "clean_5fold_splits.csv"
    splits_df.to_csv(out_csv, index=False)

    audit = compute_dataset_and_leakage_audit(splits_df)
    out_json = PAPER_RESULTS_DIR / "dataset_leakage_audit.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Saved 5-fold split manifest -> {out_csv}")
    print("Audit Summary:\n", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
