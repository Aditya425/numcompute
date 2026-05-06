def __find_unique_values(arr: list) -> list:
    unique_vals = []
    for i in arr:
        if i not in unique_vals:
            unique_vals.append(i)
    return unique_vals


def __bubble_sort(arr: list) -> list:
    arr_copy = arr.copy()
    for i in range(len(arr_copy)):
        for j in range(0, len(arr_copy) - i - 1):
            if arr_copy[j] > arr_copy[j + 1]:
                arr_copy[j], arr_copy[j + 1] = arr_copy[j + 1], arr_copy[j]
    return arr_copy


def __extract_column_wise(data: list[list]) -> list[list]:
    out: list[list] = []
    # Define number of columns
    col_num = [len(sublist) for sublist in data]
    unique_col_num = __find_unique_values(col_num)

    if len(unique_col_num) > 1:
        raise ValueError("The inner lists do not have the same values")

    if unique_col_num[0] <= 0:
        raise ValueError("The inner lists do have any values")

    valid_col_num = unique_col_num[0]

    for col_idx in range(valid_col_num):
        out.append([row[col_idx] for row in data])

    return out


def rank_loop(data: list[list], method: str):
    """A loop-based version of the `numcompute.rank.rank`, created for
    the purpose of benchmarking.
    """

    def _dense_rank_loop(data: list):
        unique_vals = []
        arr = __bubble_sort(data)
        unique_vals = __find_unique_values(arr)

        rank_map = {val: i + 1 for i, val in enumerate(unique_vals)}
        out = [rank_map[el] for el in data]
        return out

    def _ordinal_rank_loop(data: list):
        ranks = [0.0] * len(data)

        for i in range(len(data)):
            rank = 1
            for j in range(len(data)):
                if data[j] < data[i]:
                    rank += 1
                elif data[j] == data[i] and j < i:
                    rank += 1
            ranks[i] = rank

        return ranks

    def _average_rank_loop(data: list):
        n = len(data)
        ranks = _ordinal_rank_loop(data)

        # Step 2: Handle ties (average ranks)
        visited = [False] * n

        for i in range(n):
            if visited[i]:
                continue

            same_indices = []
            for j in range(n):
                if data[j] == data[i]:
                    same_indices.append(j)

            for idx in same_indices:
                visited[idx] = True

            # If duplicates exist → average their ranks
            if len(same_indices) > 1:
                rank_sum = 0
                for idx in same_indices:
                    rank_sum += ranks[idx]

                avg_rank = rank_sum / len(same_indices)

                for idx in same_indices:
                    ranks[idx] = avg_rank

        return ranks

    # Main
    col_wise_arr = __extract_column_wise(data)
    out = []

    for arr in col_wise_arr:
        if method == 'average':
            r = _average_rank_loop(arr)
            out.append(r)
        elif method == 'dense':
            r = _dense_rank_loop(arr)
            out.append(r)
        elif method == 'ordinal':
            r = _ordinal_rank_loop(arr)
            out.append(r)
    return out


def percentile_loop(data: list[list], q: int, interpolation: str = 'linear'):
    """A loop-based version of the `numcompute.rank.percentile`, created for
    the purpose of benchmarking.
    """

    def __percentile_1d_loop(x, q, interpolation):
        data = __bubble_sort(x)
        n = len(x)
        pos = (q / 100) * (n - 1)
        lower_bound = int(pos // 1)
        upper_bound = int(-(-pos // 1))

        if interpolation == 'linear':
            if lower_bound == upper_bound:
                return data[lower_bound]
            weight = pos - lower_bound
            return data[lower_bound] * (1 - weight) \
                + data[upper_bound] * weight
        elif interpolation == 'lower':
            return data[lower_bound]
        elif interpolation == 'upper':
            return data[upper_bound]
        elif interpolation == 'midpoint':
            return (data[lower_bound] + data[upper_bound]) / 2

    col_wise_arr = __extract_column_wise(data)
    out = []

    for arr in col_wise_arr:
        out.append(__percentile_1d_loop(arr, q, interpolation))
    return out


print(rank_loop([[10, 30],
                 [40, 20],
                 [10, 20],
                 [50, 30],
                 [40, 20],], method='ordinal'))
