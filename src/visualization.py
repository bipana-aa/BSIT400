
import os
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


# Get the project folder and outputs folder
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def create_correlation_heatmap(df):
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

    # Create outputs folder if it does not exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Draw the heatmap
    plt.figure(figsize=(9, 7))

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

    # Save the graph
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)

    plt.show()
    plt.close()

    print("\nCORRELATION MATRIX")
    print("------------------")
    print(correlation)


def create_advertising_scatterplots(df):
    """
    Create scatter plots showing the relationship
    between each advertising channel and sales.
    """

    channels = [
        "TV Ad Budget ($)",
        "Radio Ad Budget ($)",
        "Newspaper Ad Budget ($)"
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for channel in channels:

        plt.figure(figsize=(8, 5))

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

        plt.savefig(OUTPUT_DIR / filename, dpi=300)

        plt.show()
        plt.close()

        print(f"Saved: {filename}")
