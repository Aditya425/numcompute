from typing import Self
import math


class SimpleImputerLoop:
    def __init__(
            self,
            fill_value: float = 0.0,
            replace_nan: bool = True,
            replace_none: bool = True
    ):
        if not replace_nan and not replace_none:
            raise ValueError("Must have at least one of replace_nan or "
                             "replace_none set to True.")
        self.fill_value = fill_value
        self.replace_nan = replace_nan
        self.replace_none = replace_none

    def fit(self, X: list, y=None) -> Self:
        return self

    def transform(self, X):
        new_X = []

        for val in X:
            # Replace None
            if self.replace_none and val is None:
                new_X.append(self.fill_value)
                continue

            # Replace NaN
            if self.replace_nan:
                if val is None:
                    raise ValueError(
                        "Can't process `nan`s while `None`s exist. "
                        "Retry with `replace_none=True`."
                    )
                if isinstance(val, float) and math.isnan(val):
                    new_X.append(self.fill_value)
                    continue

            # Keep original
            new_X.append(val)

        return new_X


class MinMaxScalerLoop:
    def __init__(self, min: float = 0.0, max: float = 1.0):

        if max <= min:
            raise ValueError(
                "max must be greater than min."
            )

        self.min = min
        self.max = max

        self._feature_mins = None
        self._feature_ranges = None

    def fit(self, X, y=None):
        if not isinstance(X, list) or not isinstance(X[0], list):
            raise ValueError("X must be a 2D list")

        n_cols = len(X[0])

        feature_mins = [float('inf')] * n_cols
        feature_maxs = [float('-inf')] * n_cols

        for row in X:
            if len(row) != n_cols:
                raise ValueError("Inconsistent row length")

            for j in range(n_cols):
                val = float(row[j])

                if val < feature_mins[j]:
                    feature_mins[j] = val

                if val > feature_maxs[j]:
                    feature_maxs[j] = val

        feature_ranges = []
        for j in range(n_cols):
            range_val = feature_maxs[j] - feature_mins[j]
            feature_ranges.append(range_val)

        self._feature_mins = feature_mins
        self._feature_ranges = feature_ranges

        return self

    def transform(self, X):
        NO_VARIANCE_VALUE = 0.5

        if self._feature_mins is None or self._feature_ranges is None:
            raise ValueError("You must call fit() before transform()")

        n_rows = len(X)
        n_cols = len(X[0])

        if n_cols != len(self._feature_mins):
            raise ValueError(
                "Input array has a different number of features "
                "than the fitted array."
            )

        scaled_X = []

        for i in range(n_rows):
            row = X[i]
            new_row = []

            for j in range(n_cols):
                val = float(row[j])
                min_val = self._feature_mins[j]
                range_val = self._feature_ranges[j]

                # Handle zero variance
                if range_val == 0:
                    scaled = NO_VARIANCE_VALUE
                else:
                    scaled = (val - min_val) / range_val

                # Scale to custom range
                scaled = scaled * (self.max - self.min) + self.min

                new_row.append(scaled)

            scaled_X.append(new_row)

        return scaled_X


class StandardScalerLoop:
    def __init__(self):
        self._mean = None
        self._std = None

    def fit(self, X, y=None):
        if not isinstance(X, list) or not isinstance(X[0], list):
            raise ValueError("X must be a 2D list")

        n_rows = len(X)
        n_cols = len(X[0])

        means = [0.0] * n_cols

        for row in X:
            if len(row) != n_cols:
                raise ValueError("Inconsistent row length")

            for j in range(n_cols):
                means[j] += float(row[j])

        for j in range(n_cols):
            means[j] /= n_rows

        stds = [0.0] * n_cols

        for row in X:
            for j in range(n_cols):
                diff = float(row[j]) - means[j]
                stds[j] += diff * diff

        for j in range(n_cols):
            stds[j] = math.sqrt(stds[j] / n_rows)

        self._mean = means
        self._std = stds

        return self

    def transform(self, X):
        if self._mean is None or self._std is None:
            raise ValueError(
                "The StandardScaler instance is not fitted yet. "
                "Call 'fit()' first."
            )

        n_rows = len(X)
        n_cols = len(X[0])

        if n_cols != len(self._mean):
            raise ValueError(
                "Input array has a different number of features "
                "than the fitted array."
            )

        scaled_X = []

        for i in range(n_rows):
            row = X[i]
            new_row = []

            for j in range(n_cols):
                val = float(row[j])
                mean = self._mean[j]
                std = self._std[j]

                # Avoid division by zero
                if std == 0:
                    scaled = 0.0
                else:
                    scaled = (val - mean) / std

                new_row.append(scaled)

            scaled_X.append(new_row)

        return scaled_X


class OneHotEncoderLoop:
    def __init__(self, handle_unknown="ignore"):
        if handle_unknown not in ["ignore", "error"]:
            raise ValueError(
                "handle_unknown must be either 'ignore' or 'error'")

        self.handle_unknown = handle_unknown
        self._categories = None

    def __bubble_sort(self, arr: list) -> list:
        arr_copy = arr.copy()
        for i in range(len(arr_copy)):
            for j in range(0, len(arr_copy) - i - 1):
                if arr_copy[j] > arr_copy[j + 1]:
                    arr_copy[j], arr_copy[j + 1] = arr_copy[j + 1], arr_copy[j]
        return arr_copy

    def fit(self, X, y=None):
        if not isinstance(X, list) or not isinstance(X[0], list):
            raise ValueError("X must be a 2D list")

        n_cols = len(X[0])
        categories = []

        for j in range(n_cols):
            unique_values = []

            for row in X:
                if len(row) != n_cols:
                    raise ValueError("Inconsistent row length")

                value = row[j]

                if value is None:
                    raise ValueError(
                        "X contains None values. Handle these then try again."
                    )

                if value not in unique_values:
                    unique_values.append(value)

            unique_values = self.__bubble_sort(unique_values)
            categories.append(unique_values)

        self._categories = categories
        return self

    def transform(self, X):
        if self._categories is None:
            raise ValueError(
                "The OneHotEncoder instance is not fitted yet. "
                "Call 'fit' with training data before using this method."
            )

        if not isinstance(X, list) or not isinstance(X[0], list):
            raise ValueError("X must be a 2D list")

        n_cols = len(X[0])

        if n_cols != len(self._categories):
            raise ValueError(
                "Input array has a different number of features "
                "than the training array."
            )

        encoded_data = []

        for row_index, row in enumerate(X):
            if len(row) != n_cols:
                raise ValueError("Inconsistent row length")

            encoded_row = []

            for j in range(n_cols):
                value = row[j]
                category_values = self._categories[j]

                if value is None:
                    raise ValueError(
                        "X contains None values. Handle these then try again."
                    )

                if value not in category_values:
                    if self.handle_unknown == "error":
                        raise ValueError(
                            f"Column {j} contains unseen value {value} "
                            f"at row index {row_index}"
                        )
                    else:
                        encoded_row.extend([0] * len(category_values))
                        continue

                for category in category_values:
                    if value == category:
                        encoded_row.append(1)
                    else:
                        encoded_row.append(0)

            encoded_data.append(encoded_row)

        return encoded_data
