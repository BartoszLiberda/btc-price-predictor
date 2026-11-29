# Name: Bartosz Liberda
# Student Number: C00295791

from pathlib import Path
from typing import Dict, Optional, Sequence
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_model(
    model_or_y_true,
    x_test_or_y_pred,
    y_test_or_y_prob=None,
    model_name: Optional[str] = None,
    **kwargs,
) -> Dict[str, float]:
    # Evaluate either a fitted model on (X_test, y_test) or precomputed (y_true, y_pred).
    if hasattr(model_or_y_true, "predict"):
        model = model_or_y_true
        X_test = x_test_or_y_pred
        y_true = y_test_or_y_prob
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    else:
        y_true = model_or_y_true
        y_pred = x_test_or_y_pred
        y_prob = y_test_or_y_prob

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_prob is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")

    if model_name is not None:
        metrics["model"] = model_name
        label = model_name
        auc_str = f"{metrics['roc_auc']:.3f}" if pd.notna(metrics["roc_auc"]) else "N/A"
        print(
            f"{label:32s} | Acc: {metrics['accuracy']*100:.2f}% | "
            f"Prec: {metrics['precision']*100:.2f}% | Rec: {metrics['recall']*100:.2f}% | "
            f"F1: {metrics['f1']*100:.2f}% | ROC-AUC: {auc_str}"
        )

    return metrics


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    model_name: str = "Model",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    # Plot and optionally save a confusion matrix.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Down (0)", "Up (1)"],
        yticklabels=["Down (0)", "Up (1)"],
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title=f"{model_name} - Confusion Matrix",
    )

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    fig.tight_layout()

    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def plot_model_comparison(
    model_results: Dict[str, tuple[Sequence[int], Sequence[float]]] | list[dict],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    # Plot model comparison from either CV summary rows or (y_true, y_prob) pairs.
    if isinstance(model_results, list):
        df = pd.DataFrame(model_results)
        fig, ax = plt.subplots(figsize=(6, 4))

        if not df.empty and {"model", "cv_accuracy"}.issubset(df.columns):
            yerr = df["std"].tolist() if "std" in df.columns else None
            ax.barh(df["model"], df["cv_accuracy"], xerr=yerr, capsize=4)
            ax.set(
                xlabel="Mean CV Accuracy",
                ylabel="Model",
                title="BTC/USD Direction - 5-Fold TimeSeries CV Comparison",
            )
            ax.set_xlim(0, 1.0)
            ax.axvline(0.5, linestyle="--", color="grey", label="Baseline (0.50)")
            ax.legend(loc="lower right")

        fig.tight_layout()
        if save_path is not None:
            output_path = Path(save_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
        return fig

    fig, ax = plt.subplots(figsize=(6, 5))

    for label, (y_true, y_prob) in model_results.items():
        try:
            auc_val = roc_auc_score(y_true, y_prob)
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            ax.plot(fpr, tpr, label=f"{label} (AUC = {auc_val:.3f})")
        except ValueError:
            continue

    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Baseline (0.500)")
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="BTC/USD Direction - Model ROC Comparison",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig


def summarize_fold_results(fold_rows: list[dict]) -> pd.DataFrame:
    # Convert per-fold metric dictionaries into a summary DataFrame.ß
    if not fold_rows:
        return pd.DataFrame()
    return pd.DataFrame(fold_rows)