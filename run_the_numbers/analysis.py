"""
Data analysis utilities.

This module provides the DataAnalyzer class for comprehensive statistical
analysis and data manipulation of numerical datasets.
"""

from typing import List, Dict, Any, Optional, Union, Callable, Tuple
import math
from .statistics import mean, median, mode, std_dev, variance


Number = Union[int, float]


class DataAnalyzer:
    """
    A comprehensive data analysis class for statistical exploration and transformation.

    DataAnalyzer provides a fluent interface for analyzing numerical datasets,
    computing statistics, detecting outliers, normalizing data, and performing
    various transformations. Many methods return new DataAnalyzer instances,
    enabling method chaining for complex analysis pipelines.

    Features:
        - Descriptive statistics (mean, median, mode, variance, std dev)
        - Percentile and quartile calculations
        - Outlier detection using IQR or Z-score methods
        - Data normalization (min-max and z-score)
        - Filtering and transformation with custom functions
        - Binning and histogram generation
        - Correlation analysis between datasets
        - Rolling window calculations
        - Differencing and cumulative sums
        - Result caching for performance optimization

    Attributes:
        data (List[Number]): A copy of the underlying dataset (read-only property).
        name (str): The name/identifier for this dataset (read-only property).

    Example:
        Basic usage::

            >>> from run_the_numbers import DataAnalyzer
            >>> data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            >>> analyzer = DataAnalyzer(data, name="sample")
            >>> print(analyzer.summary())
            {'name': 'sample', 'count': 10, 'mean': 5.5, ...}

        Method chaining::

            >>> result = (DataAnalyzer([1, 2, 100, 3, 4, 5])
            ...           .filter(lambda x: x < 50)
            ...           .normalize()
            ...           .summary())

    Note:
        The original data is copied on initialization, so modifications to
        the source list after creation will not affect the analyzer.

    See Also:
        - :func:`run_the_numbers.statistics.mean`: Arithmetic mean calculation
        - :func:`run_the_numbers.regression.linear_regression`: Linear regression
    """

    def __init__(self, data: List[Number], name: str = "dataset") -> None:
        """
        Initialize a DataAnalyzer with a dataset.

        Creates a new DataAnalyzer instance with a copy of the provided data.
        The data is stored internally and can be accessed via the `data` property.

        Args:
            data: A list of numerical values (int or float) to analyze.
                Must contain at least one element for most operations.
            name: An optional identifier for this dataset. Defaults to "dataset".
                Used in output formatting and when creating derived datasets.

        Raises:
            TypeError: If data is not iterable or contains non-numeric values.

        Example:
            >>> analyzer = DataAnalyzer([1.5, 2.0, 3.5, 4.0], name="measurements")
            >>> len(analyzer)
            4
            >>> analyzer.name
            'measurements'
        """
        self._data = list(data)
        self._name = name
        self._cache: Dict[str, Any] = {}

    @property
    def data(self) -> List[Number]:
        """
        Get a copy of the underlying dataset.

        Returns a defensive copy to prevent external modification of
        the internal data.

        Returns:
            A new list containing all data points.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3])
            >>> data_copy = analyzer.data
            >>> data_copy.append(4)  # Does not affect analyzer
            >>> len(analyzer)
            3
        """
        return self._data.copy()

    @property
    def name(self) -> str:
        """
        Get the name/identifier of this dataset.

        Returns:
            The dataset name as a string.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3], name="my_data")
            >>> analyzer.name
            'my_data'
        """
        return self._name

    def __len__(self) -> int:
        """
        Return the number of data points.

        Returns:
            The count of elements in the dataset.

        Example:
            >>> len(DataAnalyzer([1, 2, 3, 4, 5]))
            5
        """
        return len(self._data)

    def __repr__(self) -> str:
        """
        Return a string representation of the DataAnalyzer.

        Returns:
            A string in the format "DataAnalyzer(name='...', n=...)".

        Example:
            >>> DataAnalyzer([1, 2, 3], name="test")
            DataAnalyzer(name='test', n=3)
        """
        return f"DataAnalyzer(name='{self._name}', n={len(self._data)})"

    def summary(self) -> Dict[str, Any]:
        """
        Compute a comprehensive statistical summary of the dataset.

        Calculates and returns key descriptive statistics including measures
        of central tendency, dispersion, and range. Results are cached for
        performance on repeated calls.

        Returns:
            A dictionary containing:
                - name (str): Dataset identifier
                - count (int): Number of data points
                - mean (float): Arithmetic mean
                - median (float): Median value
                - mode (List[Number]): Most frequent value(s)
                - std_dev (float): Population standard deviation
                - variance (float): Population variance
                - min (Number): Minimum value
                - max (Number): Maximum value
                - range (Number): Difference between max and min

        Raises:
            ValueError: If the dataset is empty.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 2, 3, 4, 5])
            >>> summary = analyzer.summary()
            >>> summary['mean']
            2.8333333333333335
            >>> summary['mode']
            [2]

        Note:
            The summary is cached after first computation. Subsequent calls
            return the cached result without recalculation.
        """
        if "summary" in self._cache:
            return self._cache["summary"]

        result = {
            "name": self._name,
            "count": len(self._data),
            "mean": mean(self._data),
            "median": median(self._data),
            "mode": mode(self._data),
            "std_dev": std_dev(self._data),
            "variance": variance(self._data),
            "min": min(self._data),
            "max": max(self._data),
            "range": max(self._data) - min(self._data),
        }
        self._cache["summary"] = result
        return result

    def percentile(self, p: float) -> float:
        """
        Calculate the p-th percentile of the dataset.

        Uses linear interpolation between data points when the percentile
        falls between two values (similar to numpy's 'linear' interpolation).

        Args:
            p: The percentile to compute, must be between 0 and 100 (inclusive).
                Common values: 25 (Q1), 50 (median), 75 (Q3), 90, 95, 99.

        Returns:
            The interpolated value at the given percentile.

        Raises:
            ValueError: If p is not in the range [0, 100].
            ValueError: If the dataset is empty.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            >>> analyzer.percentile(50)  # Median
            5.5
            >>> analyzer.percentile(25)  # First quartile
            3.25
            >>> analyzer.percentile(0)   # Minimum
            1.0

        See Also:
            quartiles: Convenience method for Q1, Q2, Q3.
            iqr: Interquartile range calculation.
        """
        if not 0 <= p <= 100:
            raise ValueError("Percentile must be between 0 and 100")
        sorted_data = sorted(self._data)
        k = (len(sorted_data) - 1) * (p / 100)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_data[int(k)]
        return sorted_data[f] * (c - k) + sorted_data[c] * (k - f)

    def quartiles(self) -> Tuple[float, float, float]:
        """
        Calculate the three quartiles (Q1, Q2, Q3) of the dataset.

        Quartiles divide the dataset into four equal parts:
        - Q1 (25th percentile): 25% of data falls below this value
        - Q2 (50th percentile): The median, 50% of data falls below
        - Q3 (75th percentile): 75% of data falls below this value

        Returns:
            A tuple of (Q1, Q2, Q3) as floats.

        Raises:
            ValueError: If the dataset is empty.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5, 6, 7, 8])
            >>> q1, q2, q3 = analyzer.quartiles()
            >>> print(f"Q1={q1}, Q2={q2}, Q3={q3}")
            Q1=2.25, Q2=4.5, Q3=6.75

        See Also:
            percentile: Calculate any arbitrary percentile.
            iqr: Calculate the interquartile range.
        """
        return (self.percentile(25), self.percentile(50), self.percentile(75))

    def iqr(self) -> float:
        """
        Calculate the Interquartile Range (IQR).

        The IQR is the difference between the 75th and 25th percentiles
        (Q3 - Q1). It measures the statistical dispersion of the middle
        50% of the data and is robust to outliers.

        Returns:
            The interquartile range as a float.

        Raises:
            ValueError: If the dataset is empty.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            >>> analyzer.iqr()
            4.5

        Note:
            The IQR is commonly used in the "1.5 * IQR rule" for
            outlier detection. See the `outliers` method.
        """
        q1, _, q3 = self.quartiles()
        return q3 - q1

    def outliers(self, method: str = "iqr", threshold: float = 1.5) -> List[Number]:
        """
        Detect outliers in the dataset using statistical methods.

        Identifies data points that deviate significantly from the rest
        of the dataset using either the IQR method or Z-score method.

        Args:
            method: The outlier detection method to use.
                - "iqr": Uses the interquartile range. Points outside
                  [Q1 - threshold*IQR, Q3 + threshold*IQR] are outliers.
                - "zscore": Uses standard deviations from mean. Points with
                  |z-score| > threshold are outliers.
                Defaults to "iqr".
            threshold: The sensitivity threshold for outlier detection.
                - For "iqr": multiplier for IQR (default 1.5, use 3.0 for
                  extreme outliers only).
                - For "zscore": number of standard deviations (default 1.5,
                  commonly 2.0 or 3.0).

        Returns:
            A list of values identified as outliers, in their original order.

        Raises:
            ValueError: If method is not "iqr" or "zscore".
            ValueError: If the dataset is empty.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5, 100])
            >>> analyzer.outliers(method="iqr")
            [100]
            >>> analyzer.outliers(method="zscore", threshold=2.0)
            [100]

        Note:
            - The IQR method is more robust to extreme outliers.
            - Z-score assumes approximately normal distribution.
            - An empty list is returned if no outliers are detected.
            - For z-score method, returns empty list if std_dev is 0.
        """
        if method == "iqr":
            q1, _, q3 = self.quartiles()
            iqr_val = q3 - q1
            lower = q1 - threshold * iqr_val
            upper = q3 + threshold * iqr_val
            return [x for x in self._data if x < lower or x > upper]
        elif method == "zscore":
            m = mean(self._data)
            s = std_dev(self._data)
            if s == 0:
                return []
            return [x for x in self._data if abs((x - m) / s) > threshold]
        else:
            raise ValueError(f"Unknown method: {method}")

    def normalize(self, method: str = "minmax") -> "DataAnalyzer":
        """
        Normalize the data using the specified method.

        Creates a new DataAnalyzer with normalized values, useful for
        comparing datasets with different scales or preparing data
        for machine learning algorithms.

        Args:
            method: The normalization method to use.
                - "minmax": Scales values to [0, 1] range using
                  (x - min) / (max - min). Preserves zero for minimum,
                  one for maximum.
                - "zscore": Standardizes to zero mean and unit variance
                  using (x - mean) / std_dev. Also known as z-score
                  normalization or standardization.
                Defaults to "minmax".

        Returns:
            A new DataAnalyzer instance containing the normalized data.
            The new instance has "_normalized" appended to its name.

        Raises:
            ValueError: If method is not "minmax" or "zscore".
            ValueError: If the dataset is empty.

        Example:
            >>> analyzer = DataAnalyzer([10, 20, 30, 40, 50])
            >>> normalized = analyzer.normalize(method="minmax")
            >>> normalized.data
            [0.0, 0.25, 0.5, 0.75, 1.0]

            >>> standardized = analyzer.normalize(method="zscore")
            >>> round(mean(standardized.data), 10)  # Mean is ~0
            0.0

        Note:
            - For "minmax": If all values are equal, returns 0.5 for all.
            - For "zscore": If std_dev is 0, returns 0.0 for all values.
            - Original data is not modified; a new analyzer is returned.
        """
        if method == "minmax":
            min_val = min(self._data)
            max_val = max(self._data)
            rng = max_val - min_val
            if rng == 0:
                normalized = [0.5] * len(self._data)
            else:
                normalized = [(x - min_val) / rng for x in self._data]
        elif method == "zscore":
            m = mean(self._data)
            s = std_dev(self._data)
            if s == 0:
                normalized = [0.0] * len(self._data)
            else:
                normalized = [(x - m) / s for x in self._data]
        else:
            raise ValueError(f"Unknown method: {method}")
        return DataAnalyzer(normalized, f"{self._name}_normalized")

    def filter(self, predicate: Callable[[Number], bool]) -> "DataAnalyzer":
        """
        Filter data points using a predicate function.

        Creates a new DataAnalyzer containing only values for which
        the predicate returns True.

        Args:
            predicate: A function that takes a single numeric value and
                returns True if the value should be included, False otherwise.

        Returns:
            A new DataAnalyzer instance with filtered data.
            The new instance has "_filtered" appended to its name.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            >>> evens = analyzer.filter(lambda x: x % 2 == 0)
            >>> evens.data
            [2, 4, 6, 8, 10]

            >>> large = analyzer.filter(lambda x: x > 5)
            >>> large.data
            [6, 7, 8, 9, 10]

        Note:
            - The original data order is preserved in the result.
            - Returns an empty DataAnalyzer if no values match.
            - Can be chained with other transformation methods.
        """
        filtered = [x for x in self._data if predicate(x)]
        return DataAnalyzer(filtered, f"{self._name}_filtered")

    def transform(self, func: Callable[[Number], Number]) -> "DataAnalyzer":
        """
        Apply a transformation function to each data point.

        Creates a new DataAnalyzer with transformed values by applying
        the given function to each element.

        Args:
            func: A function that takes a single numeric value and returns
                a transformed numeric value.

        Returns:
            A new DataAnalyzer instance with transformed data.
            The new instance has "_transformed" appended to its name.

        Example:
            >>> analyzer = DataAnalyzer([1, 4, 9, 16, 25])
            >>> sqrt_data = analyzer.transform(lambda x: x ** 0.5)
            >>> sqrt_data.data
            [1.0, 2.0, 3.0, 4.0, 5.0]

            >>> log_data = analyzer.transform(math.log)
            >>> analyzer.transform(lambda x: x * 2).data
            [2, 8, 18, 32, 50]

        Note:
            - The transformation is applied element-wise.
            - Order and count of elements are preserved.
            - Use with math functions like log, exp, sqrt, etc.
            - Can be chained with filter and other methods.
        """
        transformed = [func(x) for x in self._data]
        return DataAnalyzer(transformed, f"{self._name}_transformed")

    def bin(self, n_bins: int = 10, labels: Optional[List[str]] = None) -> List[Union[int, str]]:
        """
        Assign each data point to a bin (discretization).

        Divides the data range into equal-width bins and assigns each
        value to its corresponding bin. Useful for converting continuous
        data to categorical representations.

        Args:
            n_bins: The number of bins to create. Defaults to 10.
                Must be at least 1.
            labels: Optional list of labels for each bin. If provided,
                must have exactly n_bins elements. If None, bins are
                labeled with integer indices 0 to n_bins-1.

        Returns:
            A list of bin assignments, one per data point. Elements are
            integers (0 to n_bins-1) if labels is None, otherwise strings.

        Raises:
            IndexError: If labels list length doesn't match n_bins.

        Example:
            >>> analyzer = DataAnalyzer([15, 25, 35, 45, 55, 65, 75, 85, 95])
            >>> analyzer.bin(n_bins=3)
            [0, 0, 0, 1, 1, 1, 2, 2, 2]

            >>> labels = ["low", "medium", "high"]
            >>> analyzer.bin(n_bins=3, labels=labels)
            ['low', 'low', 'low', 'medium', 'medium', 'medium', 'high', 'high', 'high']

        Note:
            - Bins have equal width: (max - min) / n_bins.
            - The maximum value is included in the last bin.
            - If all values are equal, all go to bin 0.

        See Also:
            histogram: Get bin counts and edges.
        """
        min_val = min(self._data)
        max_val = max(self._data)
        bin_width = (max_val - min_val) / n_bins

        result: List[Union[int, str]] = []
        for x in self._data:
            if bin_width == 0:
                bin_idx = 0
            else:
                bin_idx = min(int((x - min_val) / bin_width), n_bins - 1)
            if labels:
                result.append(labels[bin_idx])
            else:
                result.append(bin_idx)
        return result

    def histogram(self, n_bins: int = 10) -> Dict[str, Any]:
        """
        Compute histogram data for the dataset.

        Divides the data range into equal-width bins and counts the
        number of values falling into each bin.

        Args:
            n_bins: The number of bins to create. Defaults to 10.
                Must be at least 1.

        Returns:
            A dictionary containing:
                - counts (List[int]): Number of values in each bin.
                - edges (List[float]): Bin edge values (n_bins + 1 values).
                  edges[i] is the left edge of bin i.
                - bin_width (float): The width of each bin.

        Example:
            >>> analyzer = DataAnalyzer([1, 1, 2, 2, 2, 3, 3, 4, 5, 5])
            >>> hist = analyzer.histogram(n_bins=5)
            >>> hist['counts']
            [2, 3, 2, 1, 2]
            >>> hist['edges']
            [1.0, 1.8, 2.6, 3.4, 4.2, 5.0]

        Note:
            - Values equal to the maximum are placed in the last bin.
            - Useful for visualizing data distribution.
            - For labeled bins, use the `bin` method instead.
        """
        min_val = min(self._data)
        max_val = max(self._data)
        bin_width = (max_val - min_val) / n_bins

        bins = [0] * n_bins
        edges = [min_val + i * bin_width for i in range(n_bins + 1)]

        for x in self._data:
            if bin_width == 0:
                bin_idx = 0
            else:
                bin_idx = min(int((x - min_val) / bin_width), n_bins - 1)
            bins[bin_idx] += 1

        return {
            "counts": bins,
            "edges": edges,
            "bin_width": bin_width
        }

    def correlation(self, other: "DataAnalyzer") -> float:
        """
        Calculate the Pearson correlation coefficient with another dataset.

        Measures the linear relationship between this dataset and another.
        Values range from -1 (perfect negative correlation) to +1 (perfect
        positive correlation), with 0 indicating no linear relationship.

        Args:
            other: Another DataAnalyzer instance to correlate with.
                Must have the same number of data points.

        Returns:
            The Pearson correlation coefficient as a float in [-1, 1].

        Raises:
            ValueError: If the datasets have different lengths.

        Example:
            >>> x = DataAnalyzer([1, 2, 3, 4, 5])
            >>> y = DataAnalyzer([2, 4, 6, 8, 10])
            >>> x.correlation(y)  # Perfect positive correlation
            1.0

            >>> z = DataAnalyzer([5, 4, 3, 2, 1])
            >>> x.correlation(z)  # Perfect negative correlation
            -1.0

        Note:
            - Returns 0.0 if either dataset has zero standard deviation.
            - Only measures linear relationships; non-linear relationships
              may show weak correlation even when strongly related.
            - Both datasets must be paired (same index = same observation).
        """
        if len(self._data) != len(other._data):
            raise ValueError("Datasets must have same length")

        n = len(self._data)
        mean_x = mean(self._data)
        mean_y = mean(other._data)

        cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(self._data, other._data)) / n
        std_x = std_dev(self._data)
        std_y = std_dev(other._data)

        if std_x == 0 or std_y == 0:
            return 0.0

        return cov / (std_x * std_y)

    def rolling(self, window: int, func: Callable[[List[Number]], Number] = None) -> "DataAnalyzer":
        """
        Apply a rolling window calculation across the data.

        Computes a value for each window of consecutive data points by
        applying the specified aggregation function. Commonly used for
        smoothing time series data or computing moving averages.

        Args:
            window: The size of the rolling window. Must be at least 1
                and at most the length of the dataset.
            func: A function that takes a list of numbers and returns
                a single number. Examples: mean, max, min, sum.
                Defaults to mean (moving average) if not specified.

        Returns:
            A new DataAnalyzer with (n - window + 1) values, where n
            is the original data length. Each value is the result of
            applying func to a window of consecutive values.
            The new instance has "_rolling_{window}" appended to its name.

        Raises:
            ValueError: If window < 1.
            ValueError: If window > len(data).

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            >>> # 3-period moving average
            >>> ma = analyzer.rolling(window=3)
            >>> ma.data
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]

            >>> # Rolling maximum
            >>> rolling_max = analyzer.rolling(window=3, func=max)
            >>> rolling_max.data
            [3, 4, 5, 6, 7, 8, 9, 10]

        Note:
            - The output length is (input_length - window + 1).
            - First output value corresponds to window [0:window].
            - Useful for trend analysis and noise reduction.
        """
        if window < 1:
            raise ValueError("Window must be at least 1")
        if window > len(self._data):
            raise ValueError("Window cannot be larger than data")

        if func is None:
            func = mean

        result = []
        for i in range(len(self._data) - window + 1):
            window_data = self._data[i:i + window]
            result.append(func(window_data))

        return DataAnalyzer(result, f"{self._name}_rolling_{window}")

    def diff(self, periods: int = 1) -> "DataAnalyzer":
        """
        Calculate the difference between consecutive elements.

        Computes the difference between each element and the element
        `periods` positions before it. Useful for analyzing changes,
        growth rates, and making time series stationary.

        Args:
            periods: The number of periods to shift for calculating
                difference. Must be at least 1 and less than data length.
                Defaults to 1 (difference with previous element).

        Returns:
            A new DataAnalyzer with (n - periods) values, where each
            value is data[i] - data[i - periods].
            The new instance has "_diff_{periods}" appended to its name.

        Raises:
            ValueError: If periods < 1.
            ValueError: If periods >= len(data).

        Example:
            >>> analyzer = DataAnalyzer([10, 12, 15, 14, 18, 20])
            >>> diffs = analyzer.diff()
            >>> diffs.data  # [12-10, 15-12, 14-15, 18-14, 20-18]
            [2, 3, -1, 4, 2]

            >>> # Second-order differencing
            >>> second_diff = analyzer.diff().diff()
            >>> second_diff.data
            [1, -4, 5, -2]

        Note:
            - Output length is (input_length - periods).
            - For periods=1, this is the discrete derivative.
            - Chaining diff() computes higher-order differences.
        """
        if periods < 1:
            raise ValueError("Periods must be at least 1")
        if periods >= len(self._data):
            raise ValueError("Periods cannot be >= data length")

        result = [self._data[i] - self._data[i - periods] for i in range(periods, len(self._data))]
        return DataAnalyzer(result, f"{self._name}_diff_{periods}")

    def cumsum(self) -> "DataAnalyzer":
        """
        Calculate the cumulative sum of the data.

        Computes a running total where each element is the sum of all
        preceding elements including itself.

        Returns:
            A new DataAnalyzer with cumulative sums. The new instance
            has "_cumsum" appended to its name.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5])
            >>> cumulative = analyzer.cumsum()
            >>> cumulative.data
            [1, 3, 6, 10, 15]

            >>> # The last value equals the total sum
            >>> cumulative.data[-1] == sum([1, 2, 3, 4, 5])
            True

        Note:
            - Output length equals input length.
            - Useful for computing running totals and CDFs.
            - The inverse operation is diff() with periods=1
              (except for the first element).
        """
        result = []
        total = 0
        for x in self._data:
            total += x
            result.append(total)
        return DataAnalyzer(result, f"{self._name}_cumsum")

    def describe(self) -> str:
        """
        Generate a human-readable statistical description.

        Creates a formatted string containing key statistics similar
        to pandas DataFrame.describe(), suitable for printing to console.

        Returns:
            A multi-line string with formatted statistics including:
            dataset name, count, mean, std dev, min, quartiles, and max.

        Example:
            >>> analyzer = DataAnalyzer([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], name="sample")
            >>> print(analyzer.describe())
            Dataset: sample
            Count: 10
            Mean: 5.5000
            Std Dev: 2.8723
            Min: 1
            25%: 3.2500
            50%: 5.5000
            75%: 7.7500
            Max: 10

        Note:
            - Numeric values are formatted to 4 decimal places.
            - For programmatic access, use summary() instead.

        See Also:
            summary: Returns statistics as a dictionary.
        """
        s = self.summary()
        lines = [
            f"Dataset: {s['name']}",
            f"Count: {s['count']}",
            f"Mean: {s['mean']:.4f}",
            f"Std Dev: {s['std_dev']:.4f}",
            f"Min: {s['min']}",
            f"25%: {self.percentile(25):.4f}",
            f"50%: {s['median']:.4f}",
            f"75%: {self.percentile(75):.4f}",
            f"Max: {s['max']}",
        ]
        return "\n".join(lines)
