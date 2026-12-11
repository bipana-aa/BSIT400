"""
Lagrange Interpolation Module
Estimates sales from a small set of sample (budget, sales) points.
"""

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent


def lagrange_interpolation(x_points, y_points, x_target):
    """Evaluate the Lagrange interpolating polynomial at x_target."""
    x_pts = np.asarray(x_points, dtype=float)
    y_pts = np.asarray(y_points, dtype=float)

    if len(x_pts) != len(y_pts):
        raise ValueError("x_points and y_points must have the same length.")

    if len(x_pts) < 2:
        raise ValueError("Need at least 2 points for interpolation.")

    n = len(x_pts)
    result = 0.0

    for i in range(n):
        # build the Lagrange basis term L_i(x_target)
        basis = 1.0
        for j in range(n):
            if i != j:
                denom = x_pts[i] - x_pts[j]
                if abs(denom) < 1e-12:
                    raise ValueError("x_points cannot contain duplicate values.")
                basis *= (x_target - x_pts[j]) / denom

        result += y_pts[i] * basis

    return float(result)


def get_sample_points(data, x_column="TV Ad Budget ($)", y_column="Sales ($)", num_points=4):
    """Pick evenly spaced points from the dataset for interpolation."""
    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    # average duplicate x values so we don't divide by zero in Lagrange formula
    grouped = (
        data.groupby(x_column, as_index=False)[y_column]
        .mean()
        .sort_values(x_column)
    )

    if len(grouped) < num_points:
        raise ValueError("Not enough unique data points to sample from.")

    indices = np.linspace(0, len(grouped) - 1, num_points, dtype=int)
    sampled = grouped.iloc[indices]

    return sampled[x_column].to_numpy(), sampled[y_column].to_numpy()


def plot_lagrange_interpolation(
    x_points,
    y_points,
    x_target,
    y_target,
    all_x=None,
    all_y=None,
    output_path=None,
    show_plot=True,
    save_plot=True,
    return_fig=False
):
    """Plot the Lagrange polynomial curve, sample nodes, and estimated point."""
    if output_path is None:
        output_path = PROJECT_DIR / "outputs" / "lagrange_interpolation.png"
    else:
        output_path = Path(output_path)

    x_pts = np.asarray(x_points, dtype=float)
    y_pts = np.asarray(y_points, dtype=float)

    # evaluate the curve across the range of our sampled points
    x_curve = np.linspace(x_pts.min(), x_pts.max(), 200)
    y_curve = [lagrange_interpolation(x_pts, y_pts, val) for val in x_curve]

    fig = plt.figure(figsize=(8, 5))

    if all_x is not None and all_y is not None:
        plt.scatter(all_x, all_y, alpha=0.35, s=20, label="Actual Data")

    plt.plot(x_curve, y_curve, color="darkorange", linewidth=2, label="Lagrange Polynomial")
    plt.scatter(x_pts, y_pts, color="navy", s=65, zorder=5, label="Sample Nodes")
    plt.scatter(
        [x_target],
        [y_target],
        color="crimson",
        marker="*",
        s=150,
        zorder=6,
        label=f"Estimate (TV=\\${x_target:.0f}, Sales=\\${y_target:.2f})"
    )

    plt.xlabel("TV Ad Budget ($)")
    plt.ylabel("Sales ($)")
    plt.title("Lagrange Interpolation: TV Ad Budget vs Sales")
    plt.grid(True, alpha=0.3)
    plt.legend()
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
    # quick check using known points from y = x^2
    xs = [1, 2, 4, 5]
    ys = [1, 4, 16, 25]
    print("Test at x = 3 (expected 9.0):", lagrange_interpolation(xs, ys, 3))
