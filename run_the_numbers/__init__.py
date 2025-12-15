"""
RunTheNumbers - A numerical computation and statistical analysis library.
"""

from .statistics import mean, median, mode, std_dev, variance
from .regression import linear_regression, polynomial_regression
from .analysis import DataAnalyzer

__version__ = "0.1.0"
__all__ = [
    "mean",
    "median",
    "mode",
    "std_dev",
    "variance",
    "linear_regression",
    "polynomial_regression",
    "DataAnalyzer",
]
