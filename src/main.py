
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

from interpolation import (
    get_sample_points,
    lagrange_interpolation,
    plot_lagrange_interpolation
)

from error_propagation import (
    propagate_regression_error,
    relative_error_percent,
    numerical_propagate_1d,
    plot_error_propagation
)

# Import visualization functions
from visualization import (
    create_correlation_heatmap,
    create_advertising_scatterplots
)


def main():

    print("=" * 50)
    print("ADVERTISING SALES PREDICTION")
    print("BSIT 400 - NUMERICAL METHODS")
    print("=" * 50)

    # 1. LOAD DATA
    data = load_dataset()

    # 2. VALIDATE DATA
    validate_dataset(data)

    # 3. CREATE VISUALIZATIONS
    print("\nCREATING VISUALIZATIONS")
    print("-" * 30)

    create_correlation_heatmap(data)
    create_advertising_scatterplots(data)

    # 4. DISPLAY STATISTICS
    display_statistics(data)

    # 5. PREPARE REGRESSION DATA
    X, Y = prepare_regression_data(data)

    # 6. FORM NORMAL EQUATIONS
    A, B = calculate_normal_equations(X, Y)

    # 7. SAVE MATRICES
    save_matrices(X, Y, A, B)

    # 8. MATRIX SOLVER
    beta = solve_normal_equations(A, B)

    print("\nMATRIX SOLVER RESULTS")
    print("-" * 30)

    print(f"Intercept (Beta 0): {beta[0]:.6f}")
    print(f"TV Coefficient (Beta 1): {beta[1]:.6f}")
    print(f"Radio Coefficient (Beta 2): {beta[2]:.6f}")
    print(f"Newspaper Coefficient (Beta 3): {beta[3]:.6f}")

    # 9. REGRESSION MODEL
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

    print(f"\nSum of Squared Errors (SSE): {SSE:.6f}")
    print(f"R-squared: {R2:.6f}")

    # 10. ERROR ANALYSIS
    MAE = calculate_mae(Y, predictions)
    MSE = calculate_mse(Y, predictions)
    RMSE = calculate_rmse(Y, predictions)
    MAX_ERROR = calculate_max_error(Y, predictions)

    print("\nERROR ANALYSIS")
    print("-" * 30)

    print(f"MAE: {MAE:.6f}")
    print(f"MSE: {MSE:.6f}")
    print(f"RMSE: {RMSE:.6f}")
    print(f"Maximum Error: {MAX_ERROR:.6f}")

    # 11. PREDICTED VS OBSERVED PLOT
    plot_path = create_po_plot(Y, predictions)

    print("\nPREDICTED VS OBSERVED PLOT")
    print("-" * 30)
    print(f"Plot saved to: {plot_path}")

    # 12. ROOT FINDER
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

    print(f"Target sales: ${target_sales:.2f}")
    print(f"Average Radio budget: ${average_radio:.2f}")
    print(f"Average Newspaper budget: ${average_newspaper:.2f}")
    print(f"Required TV budget: ${tv_budget:.6f}")
    print(f"Bisection iterations: {iterations}")

    # 13. LAGRANGE INTERPOLATION
    sample_tv, sample_sales = get_sample_points(data, num_points=4)
    test_tv = 150.0
    interpolated_sales = lagrange_interpolation(sample_tv, sample_sales, test_tv)

    reg_sales_at_test = (
        beta[0]
        + beta[1] * test_tv
        + beta[2] * average_radio
        + beta[3] * average_newspaper
    )

    print("\nLAGRANGE INTERPOLATION")
    print("-" * 30)
    print("Sample TV budgets ($):", np.round(sample_tv, 2))
    print("Sample Sales ($):     ", np.round(sample_sales, 2))
    print(f"Estimated Sales at TV=${test_tv:.2f} (Lagrange):   ${interpolated_sales:.6f}")
    print(f"Estimated Sales at TV=${test_tv:.2f} (Regression): ${reg_sales_at_test:.6f}")

    interp_plot_path = plot_lagrange_interpolation(
        sample_tv,
        sample_sales,
        test_tv,
        interpolated_sales,
        all_x=data["TV Ad Budget ($)"],
        all_y=data["Sales ($)"]
    )
    print(f"Plot saved to: {interp_plot_path}")

    # 14. ERROR PROPAGATION
    # assume 5% uncertainty in each advertising budget
    delta_tv = 0.05 * test_tv
    delta_radio = 0.05 * average_radio
    delta_newspaper = 0.05 * average_newspaper

    max_prop_err, rms_prop_err, channel_errs = propagate_regression_error(
        beta,
        [delta_tv, delta_radio, delta_newspaper]
    )
    rel_err_pct = relative_error_percent(reg_sales_at_test, rms_prop_err)

    lagrange_err, lagrange_slope = numerical_propagate_1d(
        lambda tv: lagrange_interpolation(sample_tv, sample_sales, tv),
        test_tv,
        delta_tv
    )

    print("\nERROR PROPAGATION (5% Budget Uncertainty)")
    print("-" * 30)
    print(f"Input uncertainties -> TV: ±${delta_tv:.2f}, Radio: ±${delta_radio:.2f}, Newspaper: ±${delta_newspaper:.2f}")
    print(f"Regression channel contributions -> TV: ±${channel_errs[0]:.6f}, Radio: ±${channel_errs[1]:.6f}, Newspaper: ±${channel_errs[2]:.6f}")
    print(f"Regression worst-case error bound: ±${max_prop_err:.6f}")
    print(f"Regression RMS propagated error:   ±${rms_prop_err:.6f} ({rel_err_pct:.2f}%)")
    print(f"Lagrange propagated error (TV ±${delta_tv:.2f}): ±${lagrange_err:.6f} (slope: {lagrange_slope:.6f})")

    err_plot_path = plot_error_propagation(
        beta,
        average_radio,
        average_newspaper,
        channel_errs,
        rms_prop_err,
        max_prop_err,
        uncertainty_pct=0.05
    )
    print(f"Plot saved to: {err_plot_path}")

    print("\n" + "=" * 50)
    print("PROJECT EXECUTION COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()
