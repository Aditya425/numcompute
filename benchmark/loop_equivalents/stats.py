# This file contains loop-based implementations of numcompute
# functions/algorithms for benchmarking against their vectorized counterparts.

def quantile_loop(data, q):
    sorted_data = bubble_sort(data)
    n = len(sorted_data)

    index = (n - 1) * q

    low_idx = int(index)
    high_idx = min(low_idx + 1, n - 1)

    fraction = index - low_idx
    low_val = sorted_data[low_idx]
    high_val = sorted_data[high_idx]

    return low_val + (high_val - low_val) * fraction


def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr


def median_loop(data):
    sorted_data = bubble_sort(data)
    n = len(sorted_data)

    if n == 0:
        return None

    mid = n // 2

    if n % 2 == 0:
        return (sorted_data[mid - 1] + sorted_data[mid]) / 2.0
    else:
        return float(sorted_data[mid])


def histogram_loop(data, bins=10):
    if not data:
        return [0] * bins

    mn, mx = (min(data), max(data))

    if mn == mx:
        mn -= 0.5
        mx += 0.5

    bin_width = (mx - mn) / bins
    edges = [mn + i * bin_width for i in range(bins + 1)]

    hist = [0] * bins

    for val in data:
        if mn <= val <= mx:

            if val == mx:
                index = bins - 1
            else:
                index = int((val - mn) / bin_width)

            if 0 <= index < bins:
                hist[index] += 1

    return hist, edges
