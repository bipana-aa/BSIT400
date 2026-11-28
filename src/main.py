"""
BSIT 400 - Numerical Methods
Advertising Sales Prediction
Final Integration Module
"""

import os
import sys
import numpy as np

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from data_preparation import (
    load_dataset,
    validate_dataset,
    display_statistics,
    prepare_regression_data,
    calculate_normal_equations,
    save_matrices
)

from matrix_solver import solve_normal_equations

from regression import (
    predict_sales,
    calculate_residuals,
    calculate_sse,
    calculate_r_squared
)

from validation import (
    calculate_mae,
    calculate_mse,
    calculate_rmse,
    calculate_max_error,
    create_po_plot
)

from root_finder import find_tv_budget_for_target


def main():

    print("=" * 50)
    print("ADVERTISING SALES PREDICTION")
    print("BSIT 400 - NUMERICAL METHODS")
    print("=" * 50)

    # --------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------

    data = load_dataset()

    # --------------------------------------------------
    # 2. VALIDATE DATA
    # --------------------------------------------------

    validate_dataset(data)

    # --------------------------------------------------
    # 3. DISPLAY STATISTICS
    # --------------------------------------------------

    display_statistics(data)

    # --------------------------------------------------
    # 4. PREPARE REGRESSION DATA
    # --------------------------------------------------

    X, Y = prepare_regression_data(data)

    # --------------------------------------------------
    # 5. FORM NORMAL EQUATIONS
    # --------------------------------------------------

    A, B = calculate_normal_equations(X, Y)

    # --------------------------------------------------
    # 6. SAVE MATRICES
    # --------------------------------------------------

    save_matrices(X, Y, A, B)

    # --------------------------------------------------
    # 7. MATRIX SOLVER
    # --------------------------------------------------

    beta = solve_normal_equations(A, B)

    print("\nMATRIX SOLVER RESULTS")
    print("-" * 30)

    print(f"Intercept (Beta 0): {beta[0]:.6f}")
    print(f"TV Coefficient (Beta 1): {beta[1]:.6f}")
    print(f"Radio Coefficient (Beta 2): {beta[2]:.6f}")
    print(f"Newspaper Coefficient (Beta 3): {beta[3]:.6f}")

    # --------------------------------------------------
    # 8. REGRESSION MODEL
    # --------------------------------------------------

    predictions = predict_sales(X, beta)

    residuals = calculate_residuals(
        Y,
        predictions
    )

    SSE = calculate_sse(residuals)

    R2 = calculate_r_squared(
        Y,
        predictions
    )

    print("\nREGRESSION MODEL")
    print("-" * 30)

    print(
        f"Sales = {beta[0]:.6f}"
        f" + ({beta[1]:.6f})TV"
        f" + ({beta[2]:.6f})Radio"
        f" + ({beta[3]:.6f})Newspaper"
    )

    print(
        f"\nSum of Squared Errors (SSE): {SSE:.6f}"
    )

    print(
        f"R-squared: {R2:.6f}"
    )

    # --------------------------------------------------
    # 9. ERROR ANALYSIS
    # --------------------------------------------------

    MAE = calculate_mae(
        Y,
        predictions
    )

    MSE = calculate_mse(
        Y,
        predictions
    )

    RMSE = calculate_rmse(
        Y,
        predictions
    )

    MAX_ERROR = calculate_max_error(
        Y,
        predictions
    )

    print("\nERROR ANALYSIS")
    print("-" * 30)

    print(f"MAE: {MAE:.6f}")
    print(f"MSE: {MSE:.6f}")
    print(f"RMSE: {RMSE:.6f}")
    print(f"Maximum Error: {MAX_ERROR:.6f}")

    # --------------------------------------------------
    # 10. PREDICTED-OBSERVED PLOT
    # --------------------------------------------------

    plot_path = create_po_plot(
        Y,
        predictions
    )

    print("\nPO PLOT")
    print("-" * 30)

    print(
        f"Plot saved to: {plot_path}"
    )

    # --------------------------------------------------
    # 11. ROOT FINDER
    # --------------------------------------------------

    target_sales = 20.0

    average_radio = data[
        "Radio Ad Budget ($)"
    ].mean()

    average_newspaper = data[
        "Newspaper Ad Budget ($)"
    ].mean()

    tv_budget, iterations = find_tv_budget_for_target(
        beta,
        target_sales,
        average_radio,
        average_newspaper
    )

    print("\nROOT FINDER")
    print("-" * 30)

    print(
        f"Target sales: ${target_sales:.2f}"
    )

    print(
        f"Average Radio budget: "
        f"${average_radio:.2f}"
    )

    print(
        f"Average Newspaper budget: "
        f"${average_newspaper:.2f}"
    )

    print(
        f"Required TV budget: "
        f"${tv_budget:.6f}"
    )

    print(
        f"Bisection iterations: "
        f"{iterations}"
    )

    print("\n" + "=" * 50)
    print("PROJECT EXECUTION COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()