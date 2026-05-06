# This file contains loop-based implementations of numcompute
# functions/algorithms for benchmarking against their vectorized counterparts.


def insertion_sort(arr):
    """
    Simple insertion sort for benchmarking (replaces built-in sorted()).
    """
    result = list(arr)
    n = len(result)
    for i in range(1, n):
        key = result[i]
        j = i - 1
        while j >= 0 and result[j] > key:
            result[j + 1] = result[j]
            j -= 1
        result[j + 1] = key
    return result


def mse_loop(y_true, y_pred):
    """
    Computes the mean squared error (MSE) between two lists of
    true and predicted values using a loop.
    """
    total = 0.0
    n = len(y_true)
    for i in range(n):
        diff = y_true[i] - y_pred[i]
        total += diff * diff
    return total / n


def accuracy_loop(y_true, y_pred):
    """
    Calculate accuracy using pure Python loops.
    (TP + TN) / total
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Arrays must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Arrays cannot be empty.")

    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct += 1
    return correct / len(y_true)


def precision_loop(y_true, y_pred, average="binary"):
    """
    Calculate precision using pure Python loops.
    TP / (TP + FP)
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Arrays must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Arrays must not be empty.")

    # Get unique classes
    classes = insertion_sort(set(y_true) | set(y_pred))

    if average == "binary":
        pos_label = 1
        tp = 0
        fp = 0
        for i in range(len(y_true)):
            if y_true[i] == pos_label and y_pred[i] == pos_label:
                tp += 1
            elif y_true[i] != pos_label and y_pred[i] == pos_label:
                fp += 1
        if tp + fp == 0:
            return 0.0
        return tp / (tp + fp)

    # Multiclass
    precisions = []
    supports = []

    for c in classes:
        tp = 0
        fp = 0
        support = 0
        for i in range(len(y_true)):
            if y_true[i] == c:
                support += 1
                if y_pred[i] == c:
                    tp += 1
            elif y_pred[i] == c:
                fp += 1

        if tp + fp == 0:
            p = 0.0
        else:
            p = tp / (tp + fp)

        precisions.append(p)
        supports.append(support)

    if average == "macro":
        return sum(precisions) / len(precisions)

    if average == "weighted":
        total_support = sum(supports)
        if total_support == 0:
            return 0.0
        return sum(p * s for p, s in zip(precisions, supports)) / total_support

    if average == "micro":
        tp_total = sum(1 for i in range(len(y_true)) if y_true[i] == y_pred[i])
        fp_total = sum(1 for i in range(len(y_true)) if y_true[i] != y_pred[i])
        if tp_total + fp_total == 0:
            return 0.0
        return tp_total / (tp_total + fp_total)

    raise ValueError("Invalid average type")


def recall_loop(y_true, y_pred, average="binary"):
    """
    Calculate recall using pure Python loops.
    TP / (TP + FN)
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Arrays must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Arrays must not be empty.")

    classes = insertion_sort(set(y_true) | set(y_pred))

    if average == "binary":
        pos_label = 1
        tp = 0
        fn = 0
        for i in range(len(y_true)):
            if y_true[i] == pos_label and y_pred[i] == pos_label:
                tp += 1
            elif y_true[i] == pos_label and y_pred[i] != pos_label:
                fn += 1
        if tp + fn == 0:
            return 0.0
        return tp / (tp + fn)

    recalls = []
    supports = []

    for c in classes:
        tp = 0
        fn = 0
        support = 0
        for i in range(len(y_true)):
            if y_true[i] == c:
                support += 1
                if y_pred[i] == c:
                    tp += 1
                else:
                    fn += 1

        if tp + fn == 0:
            r = 0.0
        else:
            r = tp / (tp + fn)

        recalls.append(r)
        supports.append(support)

    if average == "macro":
        return sum(recalls) / len(recalls)

    if average == "weighted":
        total_support = sum(supports)
        if total_support == 0:
            return 0.0
        return sum(r * s for r, s in zip(recalls, supports)) / total_support

    if average == "micro":
        tp_total = sum(1 for i in range(len(y_true)) if y_true[i] == y_pred[i])
        fn_total = sum(1 for i in range(len(y_true)) if y_true[i] != y_pred[i])
        if tp_total + fn_total == 0:
            return 0.0
        return tp_total / (tp_total + fn_total)

    raise ValueError("Invalid average type")


def f1_loop(y_true, y_pred, average="binary"):
    """
    Calculate F1 score using pure Python loops.
    2 * (precision * recall) / (precision + recall)
    """
    p = precision_loop(y_true, y_pred, average)
    r = recall_loop(y_true, y_pred, average)

    if p + r == 0:
        return 0.0

    return 2 * p * r / (p + r)


def confusion_matrix_loop(y_true, y_pred):
    """
    Compute confusion matrix using pure Python loops.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Arrays must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Arrays must not be empty.")

    classes = insertion_sort(set(y_true) | set(y_pred))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    n = len(classes)
    cm = [[0 for _ in range(n)] for _ in range(n)]

    for i in range(len(y_true)):
        true_idx = class_to_idx[y_true[i]]
        pred_idx = class_to_idx[y_pred[i]]
        cm[true_idx][pred_idx] += 1

    return cm
