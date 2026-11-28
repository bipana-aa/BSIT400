"""
Root Finder Module

Bisection method for finding the advertising
budget required to reach a target sales value.
"""

import numpy as np


def bisection(f, lower, upper, tolerance=1e-6, max_iterations=100):

    f_lower = f(lower)
    f_upper = f(upper)

    if f_lower * f_upper > 0:
        raise ValueError(
            "Bisection interval does not contain a root."
        )

    for iteration in range(1, max_iterations + 1):

        midpoint = (lower + upper) / 2
        f_midpoint = f(midpoint)

        if abs(f_midpoint) < tolerance:
            return midpoint, iteration

        if (upper - lower) / 2 < tolerance:
            return midpoint, iteration

        if f_lower * f_midpoint < 0:

            upper = midpoint
            f_upper = f_midpoint

        else:

            lower = midpoint
            f_lower = f_midpoint

    return midpoint, max_iterations


def find_tv_budget_for_target(
    beta,
    target_sales,
    radio_budget,
    newspaper_budget,
    lower=0,
    upper=500
):

    beta = np.asarray(beta, dtype=float)

    def sales_function(tv):

        predicted_sales = (
            beta[0]
            + beta[1] * tv
            + beta[2] * radio_budget
            + beta[3] * newspaper_budget
        )

        return predicted_sales - target_sales

    tv_budget, iterations = bisection(
        sales_function,
        lower,
        upper
    )

    return tv_budget, iterations