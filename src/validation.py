"""
Validation and Error Analysis Module
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def calculate_mae(Y, predictions):

    Y = np.asarray(Y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    return np.mean(np.abs(Y - predictions))


def calculate_mse(Y, predictions):

    Y = np.asarray(Y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    return np.mean((Y - predictions) ** 2)


def calculate_rmse(Y, predictions):

    return np.sqrt(calculate_mse(Y, predictions))


def calculate_max_error(Y, predictions):

    Y = np.asarray(Y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    return np.max(np.abs(Y - predictions))


def calculate_r_squared(Y, predictions):

    Y = np.asarray(Y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    residual_sum = np.sum((Y - predictions) ** 2)

    total_sum = np.sum((Y - np.mean(Y)) ** 2)

    if np.isclose(total_sum, 0):
        raise ValueError("Total variation in sales is zero.")

    return 1 - residual_sum / total_sum


def create_po_plot(Y, predictions, save_plot=True, return_fig=False):

    Y = np.asarray(Y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    minimum = min(Y.min(), predictions.min())
    maximum = max(Y.max(), predictions.max())

    fig = plt.figure(figsize=(8, 6))

    plt.scatter(Y, predictions, alpha=0.7)

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Observed Sales ($)")
    plt.ylabel("Predicted Sales ($)")
    plt.title("Predicted-Observed (PO) Plot")

    plt.grid(True)

    plt.tight_layout()

    file_path = PROJECT_DIR / "outputs" / "predicted_vs_observed.png"

    if save_plot:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(file_path, dpi=300)

    if return_fig:
        return fig

    plt.close(fig)

    return str(file_path)


def validation_summary(Y, predictions):

    MAE = calculate_mae(Y, predictions)
    MSE = calculate_mse(Y, predictions)
    RMSE = calculate_rmse(Y, predictions)
    MAX_ERROR = calculate_max_error(Y, predictions)
    R2 = calculate_r_squared(Y, predictions)

    return {
        "MAE": MAE,
        "MSE": MSE,
        "RMSE": RMSE,
        "Maximum Error": MAX_ERROR,
        "R2": R2
    }