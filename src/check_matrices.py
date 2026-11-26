import numpy as np
from pathlib import Path

# Find project folder
project_folder = Path(__file__).resolve().parent.parent

# Load saved matrices
file_path = project_folder / "outputs" / "regression_matrices.npz"

matrices = np.load(file_path)

X = matrices["X"]
Y = matrices["Y"]
A = matrices["A"]
B = matrices["B"]

print("SAVED MATRICES VERIFIED")
print("------------------------")

print("X shape:", X.shape)
print("Y shape:", Y.shape)
print("A shape:", A.shape)
print("B shape:", B.shape)

print("\nAll matrices loaded successfully.")