"""Stage 5: metrics, confusion matrices, ROC curves and feature importance plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
)

from config import FIGURES_DIR


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
    }


def plot_confusion_matrices(y_true, predictions: dict):
    fig, axes = plt.subplots(1, len(predictions), figsize=(4.5 * len(predictions), 4))
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["No Disease", "Disease"], yticklabels=["No Disease", "Disease"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=120)
    plt.close(fig)


def plot_roc_curves(y_true, probabilities: dict):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, proba in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_true, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=120)
    plt.close(fig)


def plot_metric_comparison(results: pd.DataFrame):
    ax = results.plot(kind="bar", figsize=(11, 5), rot=0, ylim=(0.5, 1.0))
    ax.set_title("Model Performance Comparison (test set)")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right", ncol=5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=120)
    plt.close()


def feature_importance_table(model, feature_names) -> pd.DataFrame:
    imp = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    imp.index = imp.index + 1
    imp.index.name = "rank"
    return imp


def plot_feature_importance(imp: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=imp, x="importance", y="feature", color="#4C72B0", ax=ax)
    ax.set_title("Random Forest Feature Importance (Gini)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)
