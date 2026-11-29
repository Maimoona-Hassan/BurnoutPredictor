import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==========================================
# 1. CONFIGURATION (Anchored to burnoutguide/)
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "RawData" / "studentMentalHealth.csv"
TARGET_COL = "Do you have Depression?"
ARTIFACT_OUT = PROJECT_ROOT / "models" / "burnout_artifact.joblib"
REPORT_DIR = PROJECT_ROOT / "reports"


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ]
    )


def infer_positive_label(y: pd.Series):
    vals = list(y.dropna().unique())
    for candidate in [1, True, "Yes", "High", "yes", "high", "1", "true"]:
        if candidate in vals:
            return candidate
    sorted_vals = sorted(vals, key=str)
    return sorted_vals[-1]


def find_best_threshold(y_true_bin: np.ndarray, probs: np.ndarray, min_recall: float = 0.60) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true_bin, probs)
    if len(thresholds) == 0:
        return 0.5

    p_trim = precisions[:-1]
    r_trim = recalls[:-1]
    f1_scores = (2 * p_trim * r_trim) / np.maximum(p_trim + r_trim, 1e-12)

    valid_idx = np.where(r_trim >= min_recall)[0]
    if len(valid_idx) > 0:
        best_i = valid_idx[np.argmax(f1_scores[valid_idx])]
    else:
        best_i = int(np.argmax(f1_scores))

    return float(np.clip(thresholds[best_i], 0.15, 0.85))


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Check your CSV filename inside data/RawData/.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).drop_duplicates().dropna(subset=[TARGET_COL]).copy()
    # Drop Timestamp if present so the form doesn't ask for a raw timestamp
    if "Timestamp" in df.columns:
        df = df.drop(columns=["Timestamp"])

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    pos_label = infer_positive_label(y)

    # Split BEFORE any imputation or scaling to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    y_train_bin = (y_train == pos_label).astype(int).to_numpy()
    y_test_bin = (y_test == pos_label).astype(int).to_numpy()

    preprocessor = build_preprocessor(X_train)

    models = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "LogReg_Balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForest_Balanced": RandomForestClassifier(
            n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "GradBoost": GradientBoostingClassifier(random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "roc_auc": "roc_auc",
    }

    summary_rows = []
    fitted = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        cv_res = cross_validate(pipe, X_train, y_train_bin, cv=cv, scoring=scoring, n_jobs=-1)
        pipe.fit(X_train, y_train_bin)
        fitted[name] = pipe

        summary_rows.append(
            {
                "model": name,
                "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
                "cv_recall_mean": round(float(np.mean(cv_res["test_recall"])), 4),
                "cv_precision_mean": round(float(np.mean(cv_res["test_precision"])), 4),
                "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            }
        )

    cv_table = pd.DataFrame(summary_rows)
    print("=== 5-Fold Stratified CV Comparison ===")
    print(cv_table.to_string(index=False))
    cv_table.to_csv(REPORT_DIR / "cv_comparison.csv", index=False)

    candidates = cv_table[cv_table["model"] != "Dummy"].copy()
    candidates["score"] = 0.5 * candidates["cv_f1_mean"] + 0.5 * candidates["cv_roc_auc_mean"]
    best_name = candidates.sort_values("score", ascending=False).iloc[0]["model"]
    best_pipe = fitted[best_name]

    oof_probs = cross_val_predict(
        best_pipe, X_train, y_train_bin, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    best_threshold = find_best_threshold(y_train_bin, oof_probs, min_recall=0.60)

    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    preds_default = (test_probs >= 0.50).astype(int)
    preds_tuned = (test_probs >= best_threshold).astype(int)

    print(f"\nBest Model: {best_name} | Positive Label: {pos_label}")
    print(f"Tuned Threshold (from train OOF): {best_threshold:.3f}")

    print("\n--- Test Set @ Threshold 0.50 ---")
    print(
        f"Recall: {recall_score(y_test_bin, preds_default, zero_division=0):.4f} | "
        f"Precision: {precision_score(y_test_bin, preds_default, zero_division=0):.4f} | "
        f"F1: {f1_score(y_test_bin, preds_default, zero_division=0):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_test_bin, test_probs):.4f}"
    )

    print(f"\n--- Test Set @ Tuned Threshold {best_threshold:.3f} ---")
    print(
        f"Recall: {recall_score(y_test_bin, preds_tuned, zero_division=0):.4f} | "
        f"Precision: {precision_score(y_test_bin, preds_tuned, zero_division=0):.4f} | "
        f"F1: {f1_score(y_test_bin, preds_tuned, zero_division=0):.4f} | "
        f"Accuracy: {accuracy_score(y_test_bin, preds_tuned):.4f}"
    )
    print("\nConfusion Matrix (Tuned):\n", confusion_matrix(y_test_bin, preds_tuned))
    print("\nClassification Report (Tuned):\n", classification_report(y_test_bin, preds_tuned, zero_division=0))

    # Plot 1: Confusion Matrix at tuned threshold
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test_bin, preds_tuned, display_labels=[f"Not {pos_label}", str(pos_label)], ax=ax
    )
    ax.set_title(f"{best_name} Confusion Matrix (thr={best_threshold:.2f})")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix_tuned.png", dpi=150)
    plt.close()

    # Plot 2: ROC Curve
    fpr, tpr, _ = roc_curve(y_test_bin, test_probs)
    auc_val = roc_auc_score(y_test_bin, test_probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(f"ROC Curve - {best_name}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "roc_curve.png", dpi=150)
    plt.close()

    # Permutation importance + plot
    feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
    perm = permutation_importance(
        best_pipe, X_test, y_test_bin, n_repeats=15, random_state=42, n_jobs=-1
    )
    imp_df = pd.DataFrame(
        {
            "feature": feat_names,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    imp_df.head(10).to_csv(REPORT_DIR / "top_features.csv", index=False)

    top10 = imp_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top10["feature"], top10["importance_mean"], xerr=top10["importance_std"])
    ax.set_xlabel("Mean Importance Decrease (Accuracy)")
    ax.set_title(f"Top 10 Features - {best_name}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "feature_importance.png", dpi=150)
    plt.close()

    # Save error cases
    errors_df = X_test.copy()
    errors_df["actual"] = y_test_bin
    errors_df["pred_prob"] = np.round(test_probs, 4)
    errors_df["pred_tuned"] = preds_tuned
    errors_df["error_type"] = np.where(
        (errors_df["actual"] == 1) & (errors_df["pred_tuned"] == 0),
        "False Negative (Missed At-Risk)",
        np.where(
            (errors_df["actual"] == 0) & (errors_df["pred_tuned"] == 1),
            "False Positive (False Alarm)",
            "Correct",
        ),
    )
    misclassified = errors_df[errors_df["error_type"] != "Correct"]
    misclassified.to_csv(REPORT_DIR / "test_errors.csv", index=False)
    print(f"\nSaved {len(misclassified)} misclassified test rows to {REPORT_DIR / 'test_errors.csv'}")

    metrics_payload = {
        "best_model": best_name,
        "positive_label": str(pos_label),
        "threshold": round(best_threshold, 4),
        "test_roc_auc": round(float(auc_val), 4),
        "test_recall_tuned": round(float(recall_score(y_test_bin, preds_tuned, zero_division=0)), 4),
        "test_precision_tuned": round(float(precision_score(y_test_bin, preds_tuned, zero_division=0)), 4),
        "test_f1_tuned": round(float(f1_score(y_test_bin, preds_tuned, zero_division=0)), 4),
        "misclassified_count": int(len(misclassified)),
    }
    (REPORT_DIR / "metrics_80pct.json").write_text(json.dumps(metrics_payload, indent=2))

    joblib.dump(
        {
            "pipeline": best_pipe,
            "threshold": best_threshold,
            "pos_label": pos_label,
            "best_model": best_name,
        },
        ARTIFACT_OUT,
    )
    print(f"Saved artifact to {ARTIFACT_OUT} and reports to {REPORT_DIR}/")


if __name__ == "__main__":
    main()