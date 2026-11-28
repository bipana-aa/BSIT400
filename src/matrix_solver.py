"""
Matrix Solver Module

Implements the Gauss-Jordan elimination method
to solve the normal equations:

    A * beta = B

where:
    A = X^T X (X - design matrix contatin the intercept and advertising budegt)
    B = X^T Y (X^T - transpose of X.. Y - sales data (actual one ehe))
    beta = regression coefficients (unkown)
"""


import numpy as np


def gauss_jordan_solve(A, B):
    """
    Solve A * x = B using Gauss-Jordan elimination.

    Parameters
    ----------
    A : numpy.ndarray
        Square coefficient matrix.
    B : numpy.ndarray
        Right-hand-side vector.

    Returns
    -------
    x : numpy.ndarray
        Solution vector.
    """

    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)

    if A.ndim != 2:
        raise ValueError("A must be a two-dimensional matrix.")

    if B.ndim != 1:
        raise ValueError("B must be a one-dimensional vector.")

    n = A.shape[0]

    if A.shape[1] != n:
        raise ValueError("A must be a square matrix.")

    if B.shape[0] != n:
        raise ValueError("A and B dimensions do not match.")

    # Create augmented matrix [A | B]
    augmented = np.column_stack((A, B))

    # Gauss-Jordan elimination
    for i in range(n):

        # Find row with largest pivot
        pivot_row = i + np.argmax(
            np.abs(augmented[i:, i])
        )

        pivot = augmented[pivot_row, i]

        # Check for singular matrix
        if np.isclose(pivot, 0.0):
            raise np.linalg.LinAlgError(
                "Matrix is singular or nearly singular."
            )

        # Swap rows
        if pivot_row != i:
            augmented[[i, pivot_row]] = \
                augmented[[pivot_row, i]]

        # Normalize pivot row
        augmented[i] = augmented[i] / augmented[i, i]

        # Eliminate this column from all other rows
        for j in range(n):

            if j != i:
                factor = augmented[j, i]
                augmented[j] -= factor * augmented[i]

    # Last column contains the solution
    solution = augmented[:, -1]

    return solution


def solve_normal_equations(A, B):
    """
    Solve the regression normal equations.

    A = X^T X
    B = X^T Y

    Returns regression coefficient vector beta.
    """

    beta = gauss_jordan_solve(A, B)

    return beta


if __name__ == "__main__":

    matrices = np.load(
        "outputs/regression_matrices.npz"
    )

    A = matrices["A"]
    B = matrices["B"]

    beta = solve_normal_equations(A, B)

    print("\nMATRIX SOLVER")
    print("------------------------")

    print("Regression coefficients:")

    for i, coefficient in enumerate(beta):
        print(f"Beta {i}: {coefficient:.6f}")