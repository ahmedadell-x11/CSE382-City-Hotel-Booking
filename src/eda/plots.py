import matplotlib.pyplot as plt

from src.data.loader import NUMERIC_COLUMNS


# Plot the distribution of numeric columns
def plot_distributions(df, output_path):
    df[NUMERIC_COLUMNS].hist(
        bins=25,
        figsize=(16, 12),
        grid=False
    )

    fig = plt.gcf()
    fig.suptitle("Training Data Distributions")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)

    plt.close(fig)
 # Plot possible outliers in selected numeric columns
def plot_outliers(df, output_path):
    columns = ["LeadTime", "ADR", "StaysInWeekNights", "Adults"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    for ax, column in zip(axes, columns):
        ax.boxplot(df[column].dropna())
        ax.set_title(column)

    fig.suptitle("Training Data Outliers")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)

    plt.close(fig)
    # Plot correlations between numeric columns
def plot_correlations(df, output_path):
    corr = df[NUMERIC_COLUMNS].corr()

    fig, ax = plt.subplots(figsize=(13, 11))

    heatmap = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))

    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)

    fig.colorbar(heatmap, ax=ax)
    ax.set_title("Training Data Correlations")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)

    plt.close(fig)   