"""Regression analysis functions."""

from typing import List, Tuple, Union, Optional, Dict, Any
import math

Number = Union[int, float]


def linear_regression(x: List[Number], y: List[Number], include_stats: bool = False):
    """Fit a linear regression model."""
    if len(x) != len(y):
        raise ValueError("x and y must have same length")
    if len(x) < 2:
        raise ValueError("Need at least 2 data points")

    n = len(x)
    sum_x = sum(x)
    sum_y = sum(y)
    sum_xy = sum(xi * yi for xi, yi in zip(x, y))
    sum_x2 = sum(xi ** 2 for xi in x)

    denom = n * sum_x2 - sum_x ** 2
    if denom == 0:
        raise ValueError("Cannot compute regression: x values are constant")

    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n

    if not include_stats:
        return slope, intercept

    y_pred = [slope * xi + intercept for xi in x]
    y_mean = sum_y / n

    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    ss_res = sum((yi - yp) ** 2 for yi, yp in zip(y, y_pred))

    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    mse = ss_res / n
    rmse = math.sqrt(mse)

    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "mse": mse,
        "rmse": rmse,
        "predictions": y_pred
    }


def polynomial_regression(x, y, degree=2, regularization=None, alpha=0.01):
    if len(x) != len(y):
        raise ValueError("x and y must have same length")
    if len(x) < degree + 1:
        raise ValueError(f"Need at least {degree + 1} data points for degree {degree}")

    n = len(x)

    # Build Vandermonde matrix
    X = [[xi ** p for p in range(degree + 1)] for xi in x]

    # X^T * X
    XtX = [[sum(X[k][i] * X[k][j] for k in range(n)) for j in range(degree + 1)] for i in range(degree + 1)]

    # Apply regularization if specified
    if regularization == "ridge":
        for i in range(1, degree + 1):  # Don't regularize intercept
            XtX[i][i] += alpha
    elif regularization == "lasso":
        # Simplified L1 approximation
        for i in range(1, degree + 1):
            XtX[i][i] += alpha * 0.5

    # X^T * y
    Xty = [sum(X[k][i] * y[k] for k in range(n)) for i in range(degree + 1)]

    # Solve using Gaussian elimination
    coeffs = _solve_linear_system(XtX, Xty)

    # Calculate predictions and stats
    y_pred = [sum(c * (xi ** p) for p, c in enumerate(coeffs)) for xi in x]
    y_mean = sum(y) / n

    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    ss_res = sum((yi - yp) ** 2 for yi, yp in zip(y, y_pred))

    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    return {
        "coefficients": coeffs,
        "degree": degree,
        "r_squared": r_squared,
        "predictions": y_pred
    }


def _solve_linear_system(A, b):
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(A)
    # Create augmented matrix
    aug = [row[:] + [b[i]] for i, row in enumerate(A)]

    # Forward elimination
    for col in range(n):
        # Partial pivoting
        max_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[max_row] = aug[max_row], aug[col]

        if abs(aug[col][col]) < 1e-10:
            raise ValueError("Matrix is singular or nearly singular")

        for row in range(col + 1, n):
            factor = aug[row][col] / aug[col][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]

    # Back substitution
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = aug[i][n]
        for j in range(i + 1, n):
            x[i] -= aug[i][j] * x[j]
        x[i] /= aug[i][i]

    return x
