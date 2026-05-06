# This file contains loop-based implementations of numcompute
# functions/algorithms for benchmarking against their vectorized counterparts.


def topk_loop(
        data: list,
        k: int,
        largest: bool = True,
        return_indices: bool = True) -> list:

    topk_values = []
    topk_indices = []

    for idx, val in enumerate(data):
        if len(topk_values) < k:
            topk_values.append(val)
            topk_indices.append(idx)
        else:
            if largest:
                min_val = min(topk_values)
                if val > min_val:
                    min_idx = topk_values.index(min_val)
                    topk_values[min_idx] = val
                    topk_indices[min_idx] = idx
            else:
                max_val = max(topk_values)
                if val < max_val:
                    max_idx = topk_values.index(max_val)
                    topk_values[max_idx] = val
                    topk_indices[max_idx] = idx

    return topk_indices if return_indices else topk_values


def binary_search_loop(sorted_array: list, x: int) -> tuple[int, bool]:
    """Return insertion index and existence using pure Python binary search."""
    left = 0
    right = len(sorted_array)

    while left < right:
        mid = (left + right) // 2

        if sorted_array[mid] < x:
            left = mid + 1
        else:
            right = mid

    idx = left
    exists = idx < len(sorted_array) and sorted_array[idx] == x
    return idx, exists


def stable_sort_loop(data, axis=0, order=None):
    """Stable sort using pure Python mergesort (1D or 2D row sort)."""

    # 1D case
    if isinstance(data[0], (int, float, str)):
        return merge_sort(data)

    # 2D case: sort rows lexicographically (stable)
    return merge_sort(data)


def merge_sort(arr):
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])

    return merge(left, right)


def merge(left, right):
    i = j = 0
    out = []

    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1

    while i < len(left):
        out.append(left[i])
        i += 1

    while j < len(right):
        out.append(right[j])
        j += 1

    return out


def multi_key_sort_loop(data, keys, ascending=True):
    """
    Stable multi-key sort using repeated stable sorts (pure Python).
    Assumes data is 2D list: list of rows.
    """

    if not isinstance(keys, list):
        keys = [keys]

    if isinstance(ascending, bool):
        ascending = [ascending] * len(keys)

    # reverse key order for stability
    for key, asc in reversed(list(zip(keys, ascending))):

        def key_func(row):
            return row[key]

        # stable sort via Python's Timsort
        data = sorted(
            data,
            key=key_func,
            reverse=not asc
        )

    return data


def quickselect_loop(
    data: list,
    k: int,
    largest: bool = False
) -> int | float:
    """Select the k-th smallest (or largest) element using quickselect.
    """
    # Ensure we don't modify the original input array
    data = data.copy()

    if k < 0:
        raise ValueError
    if k >= len(data):
        raise IndexError(f"k={k} is out of bounds")

    left = 0
    right = len(data) - 1

    if largest:
        k = len(data) - 1 - k

    while left < right:
        pivot_idx = partition(data, left, right)
        if k == pivot_idx:
            return data[k]
        elif k < pivot_idx:
            right = pivot_idx - 1
        else:
            left = pivot_idx + 1

    return data[left]


def partition(data: list, left: int, right: int) -> int:
    """This is a Lomuto partition scheme used in Quickselect.
    It partitions the array around a
    pivot (chosen as the rightmost element) and
    returns the final index of the pivot after partitioning.

    It rearranges data[left..right] so that:
    - Everything to the left of the returned index is <= pivot
    - Everything to the right is > pivot
    - The pivot itself is in its final sorted position

    The algorithm works by:
    1. Choosing the rightmost element as the pivot
    2. Scanning through the range with index j
    3. Maintaining a boundary i where all elements <= pivot are placed
    4. Finally swapping the pivot into its correct position

    Args:
        data: Array to partition (modified in-place).
            Type: np.ndarray
        left: Left boundary index (inclusive).
            Type: int
        right: Right boundary index (inclusive) - pivot is data[right].
            Type: int

    Returns:
        Final pivot position index.
            Type: int

    Example:
        >>> arr = np.array([3, 8, 2, 5, 1, 6, 7, 4])
        >>> pivot_pos = partition(arr, 0, 7)  # pivot = arr[7] = 4
        >>> print(pivot_pos)  # e.g., 3 (final position of 4)
        >>> print(arr)        # [3, 2, 1, 4, 6, 7, 8, 5]
        # Note: Elements <= 4 are left of index 3, >4 are right
    """
    pivot = data[right]
    i = left - 1
    for j in range(left, right):
        if data[j] <= pivot:
            i += 1
            data[i], data[j] = data[j], data[i]
    data[i + 1], data[right] = data[right], data[i + 1]
    return i + 1
