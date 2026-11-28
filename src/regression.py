"""
Regression Engine
"""

import numpy as np


def predict_sales(X, beta):
    """
    Calculate predicted sales:
        Y_hat = X * beta
    """
    X = np.asarray(X, dtype=float)
    beta = np.asarray(beta, dtype=float)

    return X @ beta


def calculate_residuals(Y, predictions):
    """
    Calculate residuals:
        e = Y - Y_hat
    """
    Y = np.asarray(Y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    return Y - predictions


def calculate_sse(residuals):
    """
    Sum of Squared Errors:
        SSE = sum((Y - Y_hat)^2)
    """
    return np.sum(residuals ** 2)


def calculate_r_squared(Y, predictions):
    """
    Calculate coefficient of determination:
        R^2 = 1 - SSE / SST
    """

    Y = np.asarray(Y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    residuals = Y - predictions

    SSE = np.sum(residuals ** 2)
    SST = np.sum((Y - np.mean(Y)) ** 2)

    if np.isclose(SST, 0):
        raise ValueError("Total sum of squares is zero.")

    return 1 - (SSE / SST)


def regression_summary(Y, predictions):

    residuals = calculate_residuals(Y, predictions)

    SSE = calculate_sse(residuals)

    R2 = calculate_r_squared(Y, predictions)

    return residuals, SSE, R2