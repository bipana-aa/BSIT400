"""
Error Propagation Module
Calculates how input budget uncertainties affect predicted sales.
"""

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent


def propagate_regression_error(beta, uncertainties):
    """
    Propagate input uncertainties through the linear model:
        Sales = beta_0 + beta_1*TV + beta_2*Radio + beta_3*Newspaper

    Returns (max_error, rms_error, channel_contributions).
    """
    beta = np.asarray(beta, dtype=float)
    deltas = np.asarray(uncertainties, dtype=float)

    if len(beta) < 2:
        raise ValueError("beta must include an intercept and at least one coefficient.")

    if len(deltas) != len(beta) - 1:
        raise ValueError("uncertainties length must match the number of input features.")

    if np.any(deltas < 0):
        raise ValueError("Uncertainties cannot be negative.")

    # partial derivatives of the linear model are just the coefficients beta[1:]
    contributions = np.abs(beta[1:]) * deltas

    # worst-case bound sums all absolute errors; RMS assumes independent errors
    max_error = float(np.sum(contributions))
    rms_error = float(np.sqrt(np.sum(contributions ** 2)))

    return max_error, rms_error, contributions


def relative_error_percent(predicted_value, error_value):
    """Convert an absolute error into a percentage of the predicted value."""
    if abs(predicted_value) < 1e-12:
        raise ValueError("Cannot compute relative error when predicted value is zero.")

    return float(abs(error_value) / abs(predicted_value) * 100.0)


def numerical_propagate_1d(func, x, delta_x, h=1e-5):
    """
    Estimate propagated error for a 1-variable function using central differences:
        df/dx ~= (f(x + h) - f(x - h)) / (2h)
        delta_y ~= |df/dx| * delta_x
    """
    if delta_x < 0:
        raise ValueError("delta_x cannot be negative.")

    if h <= 0:
        raise ValueError("Step size h must be positive.")

    derivative = (func(x + h) - func(x - h)) / (2.0 * h)
    propagated_error = abs(derivative) * delta_x

    return float(propagated_error), float(derivative)


def plot_error_propagation(
    beta,
    avg_radio,
    avg_newspaper,
    channel_errors,
    rms_error,
    max_error,
    uncertainty_pct=0.05,
    output_path=None,
    show_plot=True,
    save_plot=True,
    return_fig=False
):
    """Plot per-channel error contributions and the sales uncertainty band."""
    if output_path is None:
        output_path = PROJECT_DIR / "outputs" / "error_propagation.png"
    else:
        output_path = Path(output_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # left chart: error breakdown at the test point
    labels = ["TV", "Radio", "Newspaper", "RMS Total", "Worst-Case"]
    values = [
        channel_errors[0],
        channel_errors[1],
        channel_errors[2],
        rms_error,
        max_error
    ]
    colors = ["steelblue", "teal", "gray", "darkorange", "crimson"]

    top = max(values) * 1.18 if max(values) > 0 else 1.0

    bars = ax1.bar(labels, values, color=colors, alpha=0.85)
    for bar, val in zip(bars, values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + top * 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax1.set_ylabel("Sales Uncertainty (± $)")
    ax1.set_title(f"Error Breakdown ({int(uncertainty_pct * 100)}% Input Uncertainty)")
    ax1.set_ylim(0, top)
    ax1.grid(True, axis="y", alpha=0.3)

    # right chart: how uncertainty band grows across TV budgets
    tv_range = np.linspace(0, 300, 100)
    pred_sales = (
        beta[0]
        + beta[1] * tv_range
        + beta[2] * avg_radio
        + beta[3] * avg_newspaper
    )

    rms_band = []
    worst_band = []
    d_radio = uncertainty_pct * avg_radio
    d_news = uncertainty_pct * avg_newspaper
    for tv in tv_range:
        w_err, r_err, _ = propagate_regression_error(
            beta,
            [uncertainty_pct * tv, d_radio, d_news]
        )
        worst_band.append(w_err)
        rms_band.append(r_err)

    rms_band = np.array(rms_band)
    worst_band = np.array(worst_band)

    ax2.fill_between(
        tv_range,
        pred_sales - worst_band,
        pred_sales + worst_band,
        color="crimson",
        alpha=0.15,
        label="Worst-Case Bound"
    )
    ax2.fill_between(
        tv_range,
        pred_sales - rms_band,
        pred_sales + rms_band,
        color="darkorange",
        alpha=0.28,
        label="RMS Uncertainty"
    )
    ax2.plot(tv_range, pred_sales, color="navy", linewidth=2, label="Predicted Sales")

    ax2.set_xlabel("TV Ad Budget ($)")
    ax2.set_ylabel("Predicted Sales ($)")
    ax2.set_title("Sales Prediction with Propagated Uncertainty")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()

    if save_plot:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300)

    if show_plot:
        plt.show()

    if return_fig:
        return fig

    plt.close(fig)

    return str(output_path)


if __name__ == "__main__":
    # quick check on f(x) = x^2 at x = 3 with delta_x = 0.1 (df/dx = 6 -> error = 0.6)
    err, slope = numerical_propagate_1d(lambda x: x ** 2, 3.0, 0.1)
    print(f"Slope: {slope:.6f}, Propagated error: {err:.6f}")
