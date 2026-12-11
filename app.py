"""
BSIT 400 - Numerical Methods
Streamlit Web App for Advertising Sales Prediction
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# allow importing modules from src/ regardless of where streamlit is launched
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_preparation import (
    load_dataset,
    validate_dataset,
    prepare_regression_data,
    calculate_normal_equations,
)
from matrix_solver import solve_normal_equations
from regression import predict_sales, calculate_residuals, calculate_sse
from validation import validation_summary, create_po_plot
from visualization import (
    create_correlation_heatmap,
    create_advertising_scatterplots,
)
from root_finder import find_tv_budget_for_target
from interpolation import (
    get_sample_points,
    lagrange_interpolation,
    plot_lagrange_interpolation,
)
from error_propagation import (
    propagate_regression_error,
    relative_error_percent,
    numerical_propagate_1d,
    plot_error_propagation,
)


st.set_page_config(
    page_title="Advertising Sales Prediction - BSIT 400",
    layout="wide",
)


def show_matplotlib_fig(fig):
    """Display a matplotlib figure in Streamlit and always close it afterward."""
    try:
        st.pyplot(fig)
    finally:
        plt.close(fig)


@st.cache_data
def load_and_fit_model():
    """Load dataset, validate it, and solve normal equations once."""
    data = load_dataset()
    validate_dataset(data)

    X, Y = prepare_regression_data(data)
    A, B = calculate_normal_equations(X, Y)
    beta = solve_normal_equations(A, B)

    predictions = predict_sales(X, beta)
    residuals = calculate_residuals(Y, predictions)
    sse = calculate_sse(residuals)
    metrics = validation_summary(Y, predictions)

    return {
        "data": data,
        "X": X,
        "Y": Y,
        "A": A,
        "B": B,
        "beta": beta,
        "predictions": predictions,
        "sse": sse,
        "metrics": metrics,
        "cond_num": float(np.linalg.cond(A)),
    }


def main():
    st.title("Advertising Sales Prediction")
    st.caption("BSIT 400 - Numerical Methods Project")

    try:
        model = load_and_fit_model()
    except FileNotFoundError as exc:
        st.error(f"Dataset file is missing: {exc}")
        st.stop()
    except (ValueError, np.linalg.LinAlgError) as exc:
        st.error(f"Data or matrix solver error: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected error while loading project: {exc}")
        st.stop()

    data = model["data"]
    Y = model["Y"]
    beta = model["beta"]
    predictions = model["predictions"]
    metrics = model["metrics"]

    avg_radio = float(data["Radio Ad Budget ($)"].mean())
    avg_newspaper = float(data["Newspaper Ad Budget ($)"].mean())
    min_tv = float(data["TV Ad Budget ($)"].min())
    max_tv = float(data["TV Ad Budget ($)"].max())

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Data & Visuals",
        "Regression & Validation",
        "Root Finder",
        "Lagrange Interpolation",
        "Error Propagation",
    ])

    # 1. Data & Visuals
    with tab1:
        st.subheader("Dataset Overview")
        st.write(f"Rows: {len(data)} | Columns: {len(data.columns)}")
        st.dataframe(data.head(10), use_container_width=True)

        st.subheader("Descriptive Statistics")
        cols = [
            "TV Ad Budget ($)",
            "Radio Ad Budget ($)",
            "Newspaper Ad Budget ($)",
            "Sales ($)",
        ]
        st.dataframe(data[cols].describe(), use_container_width=True)

        st.subheader("Correlation Heatmap")
        heatmap_fig = create_correlation_heatmap(
            data, show_plot=False, save_plot=False, return_fig=True
        )
        show_matplotlib_fig(heatmap_fig)

        st.subheader("Channel Scatter Plots")
        scatter_figs = create_advertising_scatterplots(
            data, show_plot=False, save_plot=False, return_fig=True
        )
        col1, col2, col3 = st.columns(3)
        for col_ui, fig in zip((col1, col2, col3), scatter_figs.values()):
            with col_ui:
                show_matplotlib_fig(fig)

    # 2. Regression & Validation
    with tab2:
        st.subheader("Multiple Linear Regression Model (Gauss-Jordan)")
        st.code(
            f"Sales = {beta[0]:.6f} + ({beta[1]:.6f})*TV "
            f"+ ({beta[2]:.6f})*Radio + ({beta[3]:.6f})*Newspaper"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Intercept (Beta 0)", f"{beta[0]:.4f}")
        c2.metric("TV (Beta 1)", f"{beta[1]:.4f}")
        c3.metric("Radio (Beta 2)", f"{beta[2]:.4f}")
        c4.metric("Newspaper (Beta 3)", f"{beta[3]:.4f}")

        st.subheader("Error Metrics")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("R-squared", f"{metrics['R2']:.4f}")
        m2.metric("MAE", f"{metrics['MAE']:.4f}")
        m3.metric("MSE", f"{metrics['MSE']:.4f}")
        m4.metric("RMSE", f"{metrics['RMSE']:.4f}")
        m5.metric("Max Error", f"{metrics['Maximum Error']:.4f}")
        st.caption(
            f"SSE: {model['sse']:.4f} | Condition number of X^T X: {model['cond_num']:.2f}"
        )

        st.subheader("Predicted vs Observed Sales")
        po_fig = create_po_plot(Y, predictions, save_plot=False, return_fig=True)
        show_matplotlib_fig(po_fig)

    # 3. Root Finder (Bisection)
    with tab3:
        st.subheader("Find Required TV Budget for Target Sales (Bisection Method)")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            target_sales = st.number_input(
                "Target Sales ($)", min_value=0.0, max_value=100.0, value=20.0, step=0.5
            )
        with col_b:
            radio_in = st.number_input(
                "Radio Budget ($)", min_value=0.0, max_value=100.0, value=round(avg_radio, 2), step=1.0
            )
        with col_c:
            news_in = st.number_input(
                "Newspaper Budget ($)", min_value=0.0, max_value=150.0, value=round(avg_newspaper, 2), step=1.0
            )

        try:
            req_tv, iters = find_tv_budget_for_target(
                beta, target_sales, radio_in, news_in, lower=0, upper=500
            )
            r1, r2 = st.columns(2)
            r1.metric("Required TV Budget", f"${req_tv:.2f}")
            r2.metric("Bisection Iterations", f"{iters}")
        except ValueError:
            min_possible = beta[0] + beta[1] * 0 + beta[2] * radio_in + beta[3] * news_in
            max_possible = beta[0] + beta[1] * 500 + beta[2] * radio_in + beta[3] * news_in
            st.warning(
                f"Target sales ${target_sales:.2f} is outside the TV search range [0, 500]. "
                f"With these Radio/Newspaper budgets, achievable sales are between "
                f"${min_possible:.2f} and ${max_possible:.2f}."
            )

    # 4. Lagrange Interpolation
    with tab4:
        st.subheader("Lagrange Interpolation (TV Budget vs Sales)")
        l1, l2 = st.columns(2)
        with l1:
            num_points = st.slider("Number of sample points", min_value=2, max_value=7, value=4)
        with l2:
            test_tv = st.slider(
                "TV Budget to estimate ($)",
                min_value=round(min_tv, 1),
                max_value=round(max_tv, 1),
                value=150.0,
            )

        try:
            sample_tv, sample_sales = get_sample_points(data, num_points=num_points)
            interp_sales = lagrange_interpolation(sample_tv, sample_sales, test_tv)
            reg_sales = (
                beta[0]
                + beta[1] * test_tv
                + beta[2] * avg_radio
                + beta[3] * avg_newspaper
            )

            o1, o2 = st.columns(2)
            o1.metric("Lagrange Estimate", f"${interp_sales:.4f}")
            o2.metric("Regression Estimate (avg Radio/News)", f"${reg_sales:.4f}")

            interp_fig = plot_lagrange_interpolation(
                sample_tv,
                sample_sales,
                test_tv,
                interp_sales,
                all_x=data["TV Ad Budget ($)"],
                all_y=data["Sales ($)"],
                show_plot=False,
                save_plot=False,
                return_fig=True,
            )
            show_matplotlib_fig(interp_fig)
        except ValueError as exc:
            st.error(f"Interpolation error: {exc}")

    # 5. Error Propagation
    with tab5:
        st.subheader("Error Propagation Analysis")
        e1, e2 = st.columns(2)
        with e1:
            uncertainty_pct = st.slider(
                "Input budget uncertainty (%)", min_value=0, max_value=25, value=5
            )
        with e2:
            ep_tv = st.slider(
                "TV Budget for uncertainty check ($)",
                min_value=round(min_tv, 1),
                max_value=round(max_tv, 1),
                value=150.0,
            )

        frac = uncertainty_pct / 100.0
        d_tv = frac * ep_tv
        d_radio = frac * avg_radio
        d_news = frac * avg_newspaper

        try:
            reg_at_ep = (
                beta[0]
                + beta[1] * ep_tv
                + beta[2] * avg_radio
                + beta[3] * avg_newspaper
            )
            max_err, rms_err, ch_errs = propagate_regression_error(
                beta, [d_tv, d_radio, d_news]
            )

            try:
                rel_pct = relative_error_percent(reg_at_ep, rms_err)
                rel_text = f"{rel_pct:.2f}%"
            except ValueError:
                rel_text = "N/A"

            s_tv, s_sales = get_sample_points(data, num_points=4)
            lag_err, lag_slope = numerical_propagate_1d(
                lambda x: lagrange_interpolation(s_tv, s_sales, x),
                ep_tv,
                d_tv,
            )

            k1, k2, k3 = st.columns(3)
            k1.metric("Regression RMS Error", f"±${rms_err:.4f}", rel_text)
            k2.metric("Regression Worst-Case Bound", f"±${max_err:.4f}")
            k3.metric("Lagrange Propagated Error", f"±${lag_err:.4f}", f"slope: {lag_slope:.4f}")

            err_fig = plot_error_propagation(
                beta,
                avg_radio,
                avg_newspaper,
                ch_errs,
                rms_err,
                max_err,
                uncertainty_pct=frac,
                show_plot=False,
                save_plot=False,
                return_fig=True,
            )
            show_matplotlib_fig(err_fig)
        except ValueError as exc:
            st.error(f"Error propagation failed: {exc}")


if __name__ == "__main__":
    main()
