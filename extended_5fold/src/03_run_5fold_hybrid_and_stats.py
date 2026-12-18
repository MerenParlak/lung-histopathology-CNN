"""Step 3: 5-Fold Hybrid Embedding Classifiers (RBF-SVM, HistGradientBoosting,
RandomForest, KNN), Group-Cluster Bootstrap 95% Confidence Intervals, and Exact
McNemar Hypothesis Tests across all 15,000 pooled out-of-fold predictions.
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark_models import PAPER_RESULTS_DIR

SEED = 42


def exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Two-sided exact binomial McNemar test + continuity-corrected chi2 on pooled OOF predictions."""
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    # b: A correct, B wrong; c: A wrong, B correct
    b = int(np.sum(corr_a & (~corr_b)))
    c = int(np.sum((~corr_a) & corr_b))
    n_disc = b + c
    if n_disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        p_exact = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float(((abs(b - c) - 1.0) ** 2) / n_disc) if abs(b - c) > 0 else 0.0
    return {
        "n_samples": int(len(y_true)),
        "a_only_correct": b,
        "b_only_correct": c,
        "discordant_total": n_disc,
        "acc_a_pct": round(float(corr_a.mean() * 100.0), 4),
        "acc_b_pct": round(float(corr_b.mean() * 100.0), 4),
        "diff_a_minus_b_pct": round(float((corr_a.mean() - corr_b.mean()) * 100.0), 4),
        "chi2_cc": round(chi2_cc, 4),
        "p_exact": p_exact,
    }


def group_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    """Cluster-level bootstrap (resampling source tissue groups with replacement) for 95% CIs."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
    group_to_idx = [np.flatnonzero(group_ids == g) for g in unique_groups]
    n_g = len(unique_groups)

    accs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([group_to_idx[g] for g in sampled])
        yt = y_true[idx]
        yp = y_pred[idx]
        accs[i] = accuracy_score(yt, yp) * 100.0
        _, _, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        f1s[i] = f1 * 100.0

    return {
        "acc_ci95_low": round(float(np.percentile(accs, 2.5)), 2),
        "acc_ci95_high": round(float(np.percentile(accs, 97.5)), 2),
        "f1_ci95_low": round(float(np.percentile(f1s, 2.5)), 2),
        "f1_ci95_high": round(float(np.percentile(f1s, 97.5)), 2),
    }


def summarize_cnn_5fold() -> tuple[pd.DataFrame, dict]:
    per_fold = pd.read_csv(PAPER_RESULTS_DIR / "cnn_5fold_per_fold.csv")
    oof_store = {}
    summary_rows = []

    for arch in ("Custom_CNN", "ResNet50", "DenseNet121"):
        for protocol in ("leaky", "leakfree"):
            sub = per_fold[(per_fold["Architecture"] == arch) & (per_fold["Protocol"] == protocol)].sort_values("Fold")
            oof = np.load(PAPER_RESULTS_DIR / f"oof_{arch.lower()}_{protocol}.npz")
            yt, yp, yprob, gid = oof["y_true"], oof["y_pred"], oof["y_prob"], oof["group_id"]
            oof_store[(arch, protocol)] = (yt, yp, yprob, gid)

            ci = group_bootstrap_ci(yt, yp, gid)
            cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
            pooled_acc = accuracy_score(yt, yp) * 100.0
            p_prec, p_rec, p_f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
            p_auc = roc_auc_score(yt, yprob, multi_class="ovr", average="macro") * 100.0

            summary_rows.append(
                {
                    "Architecture": arch,
                    "Protocol": protocol,
                    "Params_M": float(sub["Params_M"].iloc[0]),
                    "Acc_Mean": round(float(sub["Accuracy"].mean()), 2),
                    "Acc_SD": round(float(sub["Accuracy"].std(ddof=1)), 2),
                    "Prec_Mean": round(float(sub["Precision"].mean()), 2),
                    "Prec_SD": round(float(sub["Precision"].std(ddof=1)), 2),
                    "Rec_Mean": round(float(sub["Recall"].mean()), 2),
                    "Rec_SD": round(float(sub["Recall"].std(ddof=1)), 2),
                    "F1_Mean": round(float(sub["Macro_F1"].mean()), 2),
                    "F1_SD": round(float(sub["Macro_F1"].std(ddof=1)), 2),
                    "AUC_Mean": round(float(sub["ROC_AUC"].mean()), 2),
                    "AUC_SD": round(float(sub["ROC_AUC"].std(ddof=1)), 2),
                    "Pooled_Acc": round(float(pooled_acc), 2),
                    "Pooled_F1": round(float(p_f1 * 100.0), 2),
                    "Pooled_AUC": round(float(p_auc), 2),
                    "Acc_CI95": f"[{ci['acc_ci95_low']:.2f}, {ci['acc_ci95_high']:.2f}]",
                    "F1_CI95": f"[{ci['f1_ci95_low']:.2f}, {ci['f1_ci95_high']:.2f}]",
                    "Adeno_to_Normal_Total": int(cm[1, 0]),
                    "Adeno_to_Normal_Mean": round(float(sub["Adeno_to_Normal"].mean()), 2),
                    "Total_Errors_15k": int((yt != yp).sum()),
                    "Mean_Fold_Sec": round(float(sub["Duration_Sec"].mean()), 1),
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(PAPER_RESULTS_DIR / "cnn_5fold_summary.csv", index=False)
    return sum_df, oof_store


def run_hybrid_5fold(splits_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n_total = len(splits_df)
    all_labels = splits_df["label"].values.astype(np.int64)
    all_groups = splits_df["group_id"].values.astype(np.int64)

    clf_specs = [
        (
            "RBF-SVM",
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
            {"clf__C": [1.0, 10.0, 30.0], "clf__gamma": ["scale", 0.001]},
            ["leakfree", "leaky"],
        ),
        (
            "HistGradientBoosting",
            Pipeline([("clf", HistGradientBoostingClassifier(random_state=SEED))]),
            {"clf__max_iter": [150, 250], "clf__learning_rate": [0.05, 0.1]},
            ["leakfree"],
        ),
        (
            "RandomForest",
            Pipeline([("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))]),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 20]},
            ["leakfree"],
        ),
        (
            "KNN",
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_jobs=-1))]),
            {"clf__n_neighbors": [3, 5, 11], "clf__weights": ["uniform", "distance"]},
            ["leakfree", "leaky"],
        ),
    ]

    per_fold_rows = []
    summary_rows = []
    hybrid_oof = {}

    for clf_name, pipe, grid, protocols in clf_specs:
        for protocol in protocols:
            print(f"\nRunning 5-Fold Hybrid Evaluation: DenseNet121 + {clf_name} ({protocol})...", flush=True)
            oof_preds = np.full(n_total, -1, dtype=np.int64)
            oof_probs = np.zeros((n_total, 3), dtype=np.float32)
            fold_accs, fold_precs, fold_recs, fold_f1s, fold_aucs, fold_fn = [], [], [], [], [], []

            for fold in range(5):
                emb = np.load(PAPER_RESULTS_DIR / f"embeddings_densenet121_{protocol}_fold{fold}.npz")
                X_tr, y_tr, g_tr = emb["X_train"], emb["y_train"], emb["groups_train"]
                X_te, y_te, te_idx = emb["X_test"], emb["y_test"], emb["test_indices"]

                t0 = time.time()
                if protocol == "leakfree":
                    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + fold)
                    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=inner_cv, n_jobs=-1, refit=True)
                    search.fit(X_tr, y_tr, groups=g_tr)
                else:
                    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + fold)
                    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=inner_cv, n_jobs=-1, refit=True)
                    search.fit(X_tr, y_tr)

                best_est = search.best_estimator_
                preds = best_est.predict(X_te)
                probs = best_est.predict_proba(X_te)
                dt = time.time() - t0

                oof_preds[te_idx] = preds
                oof_probs[te_idx] = probs

                acc = accuracy_score(y_te, preds) * 100.0
                prec, rec, f1, _ = precision_recall_fscore_support(y_te, preds, average="macro", zero_division=0)
                auc = roc_auc_score(y_te, probs, multi_class="ovr", average="macro") * 100.0
                cm = confusion_matrix(y_te, preds, labels=[0, 1, 2])
                fn_an = int(cm[1, 0])

                fold_accs.append(acc)
                fold_precs.append(float(prec) * 100.0)
                fold_recs.append(float(rec) * 100.0)
                fold_f1s.append(float(f1) * 100.0)
                fold_aucs.append(float(auc))
                fold_fn.append(fn_an)

                per_fold_rows.append(
                    {
                        "Classifier": f"DenseNet121 + {clf_name}",
                        "Protocol": protocol,
                        "Fold": fold,
                        "Best_Params": json.dumps(search.best_params_),
                        "Accuracy": round(acc, 4),
                        "Precision": round(float(prec) * 100.0, 4),
                        "Recall": round(float(rec) * 100.0, 4),
                        "Macro_F1": round(float(f1) * 100.0, 4),
                        "ROC_AUC": round(float(auc), 4),
                        "Adeno_to_Normal": fn_an,
                        "Fit_Sec": round(dt, 2),
                    }
                )
                print(f"  Fold {fold} | Acc: {acc:.2f}% | F1: {f1*100:.2f}% | Adeno->Norm: {fn_an} ({dt:.1f}s)", flush=True)

            assert (oof_preds >= 0).all()
            hybrid_oof[(clf_name, protocol)] = (all_labels, oof_preds, oof_probs, all_groups)
            np.savez_compressed(
                PAPER_RESULTS_DIR / f"oof_hybrid_{clf_name.lower().replace('-', '')}_{protocol}.npz",
                y_true=all_labels,
                y_pred=oof_preds,
                y_prob=oof_probs,
                group_id=all_groups,
            )

            ci = group_bootstrap_ci(all_labels, oof_preds, all_groups)
            cm_pool = confusion_matrix(all_labels, oof_preds, labels=[0, 1, 2])
            p_acc = accuracy_score(all_labels, oof_preds) * 100.0
            _, _, p_f1, _ = precision_recall_fscore_support(all_labels, oof_preds, average="macro", zero_division=0)
            p_auc = roc_auc_score(all_labels, oof_probs, multi_class="ovr", average="macro") * 100.0

            summary_rows.append(
                {
                    "Classifier": f"DenseNet121 + {clf_name}",
                    "Protocol": protocol,
                    "Acc_Mean": round(float(np.mean(fold_accs)), 2),
                    "Acc_SD": round(float(np.std(fold_accs, ddof=1)), 2),
                    "Prec_Mean": round(float(np.mean(fold_precs)), 2),
                    "Prec_SD": round(float(np.std(fold_precs, ddof=1)), 2),
                    "Rec_Mean": round(float(np.mean(fold_recs)), 2),
                    "Rec_SD": round(float(np.std(fold_recs, ddof=1)), 2),
                    "F1_Mean": round(float(np.mean(fold_f1s)), 2),
                    "F1_SD": round(float(np.std(fold_f1s, ddof=1)), 2),
                    "AUC_Mean": round(float(np.mean(fold_aucs)), 2),
                    "AUC_SD": round(float(np.std(fold_aucs, ddof=1)), 2),
                    "Pooled_Acc": round(float(p_acc), 2),
                    "Pooled_F1": round(float(p_f1 * 100.0), 2),
                    "Pooled_AUC": round(float(p_auc), 2),
                    "Acc_CI95": f"[{ci['acc_ci95_low']:.2f}, {ci['acc_ci95_high']:.2f}]",
                    "F1_CI95": f"[{ci['f1_ci95_low']:.2f}, {ci['f1_ci95_high']:.2f}]",
                    "Adeno_to_Normal_Total": int(cm_pool[1, 0]),
                    "Total_Errors_15k": int((all_labels != oof_preds).sum()),
                }
            )

    pd.DataFrame(per_fold_rows).to_csv(PAPER_RESULTS_DIR / "hybrid_5fold_per_fold.csv", index=False)
    hyb_sum_df = pd.DataFrame(summary_rows)
    hyb_sum_df.to_csv(PAPER_RESULTS_DIR / "hybrid_5fold_summary.csv", index=False)
    return hyb_sum_df, hybrid_oof


def main() -> None:
    splits_df = pd.read_csv(PAPER_RESULTS_DIR / "clean_5fold_splits.csv")
    cnn_sum, cnn_oof = summarize_cnn_5fold()
    hyb_sum, hyb_oof = run_hybrid_5fold(splits_df)

    yt = cnn_oof[("DenseNet121", "leakfree")][0]
    p_custom = cnn_oof[("Custom_CNN", "leakfree")][1]
    p_resnet = cnn_oof[("ResNet50", "leakfree")][1]
    p_dense = cnn_oof[("DenseNet121", "leakfree")][1]
    p_svm = hyb_oof[("RBF-SVM", "leakfree")][1]
    p_knn = hyb_oof[("KNN", "leakfree")][1]

    # Exact McNemar comparisons across all 15,000 out-of-fold predictions
    stats_report = {
        "mcnemar_overall_15k": {
            "DenseNet121_vs_CustomCNN_leakfree": exact_mcnemar(yt, p_dense, p_custom),
            "ResNet50_vs_CustomCNN_leakfree": exact_mcnemar(yt, p_resnet, p_custom),
            "DenseNet121_vs_ResNet50_leakfree": exact_mcnemar(yt, p_dense, p_resnet),
            "DenseNet121_RBFSVM_vs_DenseNet121_Linear_leakfree": exact_mcnemar(yt, p_svm, p_dense),
            "DenseNet121_RBFSVM_vs_DenseNet121_KNN_leakfree": exact_mcnemar(yt, p_svm, p_knn),
        },
        "leakage_optimism_gaps_acc_pct": {
            arch: round(
                float(
                    cnn_sum.loc[(cnn_sum["Architecture"] == arch) & (cnn_sum["Protocol"] == "leaky"), "Acc_Mean"].iloc[0]
                    - cnn_sum.loc[(cnn_sum["Architecture"] == arch) & (cnn_sum["Protocol"] == "leakfree"), "Acc_Mean"].iloc[0]
                ),
                2,
            )
            for arch in ("Custom_CNN", "ResNet50", "DenseNet121")
        },
        "hybrid_knn_vs_svm_leakage_gap_acc_pct": {
            "KNN_gap": round(
                float(
                    hyb_sum.loc[(hyb_sum["Classifier"] == "DenseNet121 + KNN") & (hyb_sum["Protocol"] == "leaky"), "Acc_Mean"].iloc[0]
                    - hyb_sum.loc[(hyb_sum["Classifier"] == "DenseNet121 + KNN") & (hyb_sum["Protocol"] == "leakfree"), "Acc_Mean"].iloc[0]
                ),
                2,
            ),
            "RBF_SVM_gap": round(
                float(
                    hyb_sum.loc[(hyb_sum["Classifier"] == "DenseNet121 + RBF-SVM") & (hyb_sum["Protocol"] == "leaky"), "Acc_Mean"].iloc[0]
                    - hyb_sum.loc[(hyb_sum["Classifier"] == "DenseNet121 + RBF-SVM") & (hyb_sum["Protocol"] == "leakfree"), "Acc_Mean"].iloc[0]
                ),
                2,
            ),
        },
    }

    # Malignant-vs-Benign false negative check on the 5,000 Adenocarcinoma images
    aca_mask = yt == 1
    yt_bin = np.ones(int(aca_mask.sum()), dtype=np.int64)  # 1 = correctly NOT predicted as Normal (0)
    stats_report["adeno_not_normal_mcnemar_5k"] = {
        "DenseNet121_vs_CustomCNN": exact_mcnemar(
            yt_bin, (p_dense[aca_mask] != 0).astype(int), (p_custom[aca_mask] != 0).astype(int)
        ),
        "ResNet50_vs_CustomCNN": exact_mcnemar(
            yt_bin, (p_resnet[aca_mask] != 0).astype(int), (p_custom[aca_mask] != 0).astype(int)
        ),
        "DenseNet121_RBFSVM_vs_DenseNet121_Linear": exact_mcnemar(
            yt_bin, (p_svm[aca_mask] != 0).astype(int), (p_dense[aca_mask] != 0).astype(int)
        ),
    }

    out_stats = PAPER_RESULTS_DIR / "statistical_tests.json"
    out_stats.write_text(json.dumps(stats_report, indent=2), encoding="utf-8")

    print("\n=== CNN 5-FOLD SUMMARY ===")
    print(cnn_sum.to_string(index=False))
    print("\n=== HYBRID 5-FOLD SUMMARY ===")
    print(hyb_sum.to_string(index=False))
    print("\nSaved statistical report ->", out_stats)


if __name__ == "__main__":
    main()
