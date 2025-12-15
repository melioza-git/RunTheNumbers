"""Basic statistical functions."""

from typing import List, Union
from collections import Counter
import math

Number = Union[int, float]


def mean(data: List[Number]) -> float:
    """Calculate the arithmetic mean of a list of numbers."""
    if not data:
        raise ValueError("Cannot calculate mean of empty list")
    return sum(data) / len(data)


def median(data: List[Number]) -> float:
    """Calculate the median of a list of numbers."""
    if not data:
        raise ValueError("Cannot calculate median of empty list")
    sorted_data = sorted(data)
    n = len(sorted_data)
    mid = n // 2
    if n % 2 == 0:
        return (sorted_data[mid - 1] + sorted_data[mid]) / 2
    return float(sorted_data[mid])


def mode(data: List[Number]) -> List[Number]:
    """Find the mode(s) of a list of numbers."""
    if not data:
        raise ValueError("Cannot calculate mode of empty list")
    counts = Counter(data)
    max_count = max(counts.values())
    return [val for val, count in counts.items() if count == max_count]


def variance(data: List[Number], population: bool = True) -> float:
    """Calculate variance."""
    if not data:
        raise ValueError("Cannot calculate variance of empty list")
    avg = mean(data)
    squared_diffs = [(x - avg) ** 2 for x in data]
    divisor = len(data) if population else len(data) - 1
    return sum(squared_diffs) / divisor


def std_dev(data: List[Number], population: bool = True) -> float:
    """Calculate standard deviation."""
    return math.sqrt(variance(data, population))
