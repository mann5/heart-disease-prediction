"""Stage 2: Exploratory Data Analysis — saves plots to reports/figures/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import FIGURES_DIR, NUMERICAL_FEATURES, TARGET
from data import load_data, describe_data

sns.set_theme(style="whitegrid")
COLORS = ["#4C72B0", "#DD8452"]


def plot_target_distribution(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["No Disease (0)", "Disease (1)"], counts.values, color=COLORS)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 2, f"{v} ({100 * v / len(df):.1f}%)", ha="center")
    ax.set_title("Target Variable Distribution")
    ax.set_ylabel("Patients")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distribution.png", dpi=120)
    plt.close(fig)


def plot_numerical_distributions(df):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.ravel(), NUMERICAL_FEATURES):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax, palette=COLORS, element="step")
        ax.set_title(col)
    fig.suptitle("Numerical Feature Distributions by Target")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "numerical_distributions.png", dpi=120)
    plt.close(fig)


def plot_categorical_by_target(df):
    cats = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), cats):
        sns.countplot(data=df, x=col, hue=TARGET, ax=ax, palette=COLORS)
        ax.set_title(col)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Categorical Features by Target")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "categorical_by_target.png", dpi=120)
    plt.close(fig)


def plot_correlation_matrix(df):
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_matrix.png", dpi=120)
    plt.close(fig)


def target_correlations(df):
    """Correlation of every feature with the target, strongest first."""
    corr = df.corr()[TARGET].drop(TARGET)
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def run_eda(df=None):
    df = load_data() if df is None else df
    info = describe_data(df)
    print("Dataset summary:", info)
    print("\nMean age by target:\n", df.groupby(TARGET)["age"].mean().round(1))
    print(f"\nMale share of patients: {100 * df['sex'].mean():.1f}%")
    print("\nCorrelation with target:\n", target_correlations(df).round(2))

    plot_target_distribution(df)
    plot_numerical_distributions(df)
    plot_categorical_by_target(df)
    plot_correlation_matrix(df)
    print(f"\nEDA figures saved to {FIGURES_DIR}")
    return info


if __name__ == "__main__":
    run_eda()
