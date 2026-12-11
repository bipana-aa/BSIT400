
"""
BSIT 400 - Numerical Methods
Project: Advertising Sales Prediction

Person 1: Data Preparation and Regression Formulation

Responsibilities:
1. Load the advertising dataset.
2. Validate the dataset.
3. Calculate descriptive statistics.
4. Construct the design matrix X and sales vector Y.
5. Form the normal equations X^T X beta = X^T Y.

The matrix solver will be implemented separately.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


# --------------------------------------------------
# 1. LOAD THE DATASET
# --------------------------------------------------

def load_dataset():

    file_path = PROJECT_DIR / "data" / "Advertising Budget and Sales.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {file_path}")

    data = pd.read_csv(file_path)

    print("\nDATASET LOADED SUCCESSFULLY")
    print("--------------------------------")
    print("Number of observations:", len(data))
    print("Number of columns:", len(data.columns))

    return data


# --------------------------------------------------
# 2. VALIDATE THE DATASET
# --------------------------------------------------

def validate_dataset(data):

    print("\nDATA VALIDATION")
    print("--------------------------------")

    # Check missing values
    print("\nMissing values:")
    print(data.isnull().sum())

    # Check duplicate rows
    print("\nDuplicate rows:", data.duplicated().sum())

    # Check column names
    print("\nColumn names:")
    print(data.columns.tolist())

    # Check required columns
    required_columns = [
        "TV Ad Budget ($)",
        "Radio Ad Budget ($)",
        "Newspaper Ad Budget ($)",
        "Sales ($)"
    ]

    for column in required_columns:

        if column not in data.columns:
            raise ValueError(
                "Required column is missing: " + column
            )

    # Check missing values in model variables
    if data[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in model variables."
        )

    # Check numeric data
    if not data[required_columns].apply(
        lambda column: pd.api.types.is_numeric_dtype(column)
    ).all():
        raise ValueError(
            "All model variables must be numeric."
        )

    # Check infinite values
    if not np.isfinite(
        data[required_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Infinite values found in the dataset."
        )

    print("\nDataset validation completed.")


# --------------------------------------------------
# 3. DESCRIPTIVE STATISTICS
# --------------------------------------------------

def display_statistics(data):

    print("\nDESCRIPTIVE STATISTICS")
    print("--------------------------------")

    selected_columns = [
        "TV Ad Budget ($)",
        "Radio Ad Budget ($)",
        "Newspaper Ad Budget ($)",
        "Sales ($)"
    ]

    statistics = data[selected_columns].describe()

    print(statistics)


# --------------------------------------------------
# 4. CONSTRUCT DESIGN MATRIX X AND SALES VECTOR Y
# --------------------------------------------------

def prepare_regression_data(data):

    # Independent variables
    TV = data["TV Ad Budget ($)"].to_numpy(dtype=float)

    Radio = data["Radio Ad Budget ($)"].to_numpy(dtype=float)

    Newspaper = data["Newspaper Ad Budget ($)"].to_numpy(dtype=float)

    # Dependent variable
    Sales = data["Sales ($)"].to_numpy(dtype=float)

    # Construct design matrix
    # First column contains 1 for the intercept.

    X = np.column_stack((
        np.ones(len(data)),
        TV,
        Radio,
        Newspaper
    ))

    # Sales vector
    Y = Sales

    print("\nREGRESSION DATA PREPARATION")
    print("--------------------------------")

    print("Design matrix X shape:", X.shape)

    print("Sales vector Y shape:", Y.shape)

    print("\nFirst five rows of X:")
    print(X[:5])

    print("\nFirst five values of Y:")
    print(Y[:5])

    return X, Y


# --------------------------------------------------
# 5. FORM THE NORMAL EQUATIONS
# --------------------------------------------------

def calculate_normal_equations(X, Y):

    # Transpose of design matrix
    XT = X.T

    # Calculate X transpose multiplied by X
    A = XT @ X

    # Calculate X transpose multiplied by Y
    B = XT @ Y

    print("\nNORMAL EQUATIONS")
    print("--------------------------------")

    print("\nMatrix A = X^T X:")
    print(A)

    print("\nVector B = X^T Y:")
    print(B)

    print("\nCondition number of X^T X:")
    print(np.linalg.cond(A))

    return A, B


# --------------------------------------------------
# 6. SAVE MATRICES FOR THE MATRIX SOLVER MODULE
# --------------------------------------------------

def save_matrices(X, Y, A, B):

    output_dir = PROJECT_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the matrices in a NumPy file.
    # Person 2 can load these arrays directly.

    output_file = output_dir / "regression_matrices.npz"

    np.savez(
        output_file,
        X=X,
        Y=Y,
        A=A,
        B=B
    )

    print("\nMatrices saved successfully.")
    print(f"File: {output_file}")


# --------------------------------------------------
# 7. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("========================================")
    print(" ADVERTISING SALES PREDICTION PROJECT")
    print(" BSIT 400 - NUMERICAL METHODS")
    print(" PERSON 1: DATA PREPARATION")
    print("========================================")

    # Load dataset
    data = load_dataset()

    # Validate dataset
    validate_dataset(data)

    # Display statistics
    display_statistics(data)

    # Prepare regression data
    X, Y = prepare_regression_data(data)

    # Calculate normal equations
    A, B = calculate_normal_equations(X, Y)

    # Save matrices
    save_matrices(X, Y, A, B)

    print("\n========================================")
    print("DATA PREPARATION COMPLETED SUCCESSFULLY")
    print("========================================")


# Run the program
if __name__ == "__main__":
    main()
