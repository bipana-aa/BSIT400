
import os
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


# Get the project folder and outputs folder
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def create_correlation_heatmap(df, show_plot=True, save_plot=True, return_fig=False):
    """
    Create a heatmap showing correlations between
    advertising budgets and sales.
    """

    columns = [
        "TV Ad Budget ($)",
        "Radio Ad Budget ($)",
        "Newspaper Ad Budget ($)",
        "Sales ($)"
    ]

    # Select only the required numerical columns
    data = df[columns]

    # Calculate the correlation matrix
    correlation = data.corr()

    # Draw the heatmap
    fig = plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        vmin=-1,
        vmax=1,
        linewidths=0.5
    )

    plt.title("Correlation Heatmap: Advertising Budget and Sales")
    plt.tight_layout()

    if save_plot:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)

    if show_plot:
        plt.show()

    if return_fig:
        return fig

    plt.close(fig)

    print("\nCORRELATION MATRIX")
    print("------------------")
    print(correlation)


def create_advertising_scatterplots(df, show_plot=True, save_plot=True, return_fig=False):
    """
    Create scatter plots showing the relationship
    between each advertising channel and sales.
    """

    channels = [
        "TV Ad Budget ($)",
        "Radio Ad Budget ($)",
        "Newspaper Ad Budget ($)"
    ]

    if save_plot:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    figs = {}

    for channel in channels:

        fig = plt.figure(figsize=(8, 5))

        # Plot data points and a linear trend line
        sns.regplot(
            data=df,
            x=channel,
            y="Sales ($)",
            ci=None,
            scatter_kws={"alpha": 0.7},
            line_kws={"color": "red"}
        )

        plt.title(f"{channel} vs Sales")
        plt.xlabel(channel)
        plt.ylabel("Sales ($)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Create a filename for each graph
        filename = channel.split()[0].lower() + "_vs_sales.png"

        if save_plot:
            plt.savefig(OUTPUT_DIR / filename, dpi=300)
            print(f"Saved: {filename}")

        if show_plot:
            plt.show()

        if return_fig:
            figs[channel] = fig
        else:
            plt.close(fig)

    if return_fig:
        return figs
